"""Streaming summaries of matched one-action forks. Never pool forks as learning seeds."""
from collections import defaultdict, Counter
import csv
from itertools import product

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .phase905 import ROOT, PUBLIC, NAMES, episodes, old, gap, plan, ready, prior
from .phase905_stats import (HORIZONS, METHODS, POOLS, Outcome, choices, equal_weight,
                             pairs, rate, strata)
from .training_report import style


def accumulate(trials, p):
    outcomes = defaultdict(Outcome)
    ranks = defaultdict(lambda: [0., 0., 0., 0])
    calibration = defaultdict(lambda: [0, 0., 0., 0.])
    distribution = Counter()
    events = []
    count = seen = 0
    with (ROOT/"actions.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("name seed step length previous fixed gap action q p10 p50 immediate collision y10 y50 survival food end three safe".split())
        for ep, past in zip(episodes(), old.normal(), strict=True):
            name, seed = ep["name"], ep["seed"]
            if (name, seed, ep["actions"]) != (past["name"], past["seed"], past["actions"]):
                raise ValueError("Source mismatch")
            prior = {pt["steps"]: pt for pt in past["points"]}
            t = trials[name]
            ready(p)
            local = defaultdict(Outcome)
            for pt in ep["points"]:
                i = pt["steps"]
                diff = gap(pt["q"])
                fixed = diff <= t["fixed"]
                if pt["previous"] != (i in prior):
                    raise ValueError("Wrong old/new split")
                if i in prior:
                    if pt["branches"] != prior[i]["branches"]:
                        raise ValueError("Old branch replay mismatch")
                    seen += 1
                count += 1
                groups = list(strata(t, pt, diff))
                rules = {pool: choices(pt, pool) for pool in POOLS}
                for j, b in enumerate(pt["branches"]):
                    picked = ["".join(m for m, a in (rules[k] or {}).items() if a == j) for k in POOLS]
                    writer.writerow([name, seed, i, pt["length"], pt["previous"], fixed, diff, j,
                                     pt["q"][j], pt["risk"][0][j], pt["risk"][1][j], b["immediate"],
                                     b["collision"], b["y10"], b["y50"], b["survival"], b["food"],
                                     b["end"], *picked])
                for pool, pick in rules.items():
                    if pick is None:
                        continue
                    base = pt["branches"][pick["A"]]
                    for h in HORIZONS:
                        for top in (False, True):
                            n, q, risk = pairs(pt, pool, h, top)
                            for group in groups:
                                r = ranks[group, pool, h, top]
                                r[0] += n
                                r[1] += q
                                r[2] += risk
                                r[3] += int(n > 0)
                        for method, action in pick.items():
                            b = pt["branches"][action]
                            change = pick["A"] != action
                            if fixed and not pt["previous"]:
                                local[pool, method, h].update(seed, base, b, h)
                                if change and h == 10:
                                    distribution[pool, method, b["survival"]-base["survival"],
                                                 b["food"]-base["food"]] += 1
                            for group in groups:
                                key = (group, pool, h, method)
                                outcomes[key, "all"].update((name, seed), base, b, h)
                                if change:
                                    outcomes[key, "changed"].update((name, seed), base, b, h)
                            y = b[f"y{h}"]
                            if fixed and y is not None:
                                prob = pt["risk"][HORIZONS.index(h)][action]
                                for source in ("combined", "previous" if pt["previous"] else "new"):
                                    for bucket in (-1, min(9, int(prob*10))):
                                        cal = calibration[source, pool, h, method, bucket]
                                        cal[0] += 1
                                        cal[1] += prob
                                        cal[2] += y
                                        cal[3] += (prob-y)**2
            for (pool, method, h), obj in local.items():
                events.append(dict(name=name, seed=seed, pool=pool, method=method, h=h, **obj.row()))
            p.update(detail=f"集計 {count:,} 盤面 · 旧分岐との一致 {seen:,} 盤面")
    if count != sum(t["boards"] for t in trials.values()):
        raise ValueError("Missing branches")
    print("Matched Phase 9.0.4:", seen, "total:", count, flush=True)
    return outcomes, ranks, calibration, distribution, events


def tables(outcomes, ranks, calibration, distribution):
    rows, pair_table = [], []
    for (group, pool, h, top), (n, q, risk, states) in sorted(ranks.items()):
        threshold, source, label = group
        meta = dict(threshold=threshold, source=source, label=label, pool=pool, horizon=h)
        pair_table.append(dict(**meta, top_two=top, pair_states=states, pairs=int(n),
                               q_accuracy=rate(q, n), risk_accuracy=rate(risk, n)))
        if not top:
            for method, subset in product(METHODS, ("all", "changed")):
                obj = outcomes[(group, pool, h, method), subset]
                rows.append(dict(**meta, method=method, subset=subset, **obj.row()))
    cal = [dict(source=s, pool=pool, horizon=h, method=m, bin=k, n=n, predicted=v/n,
                observed=y/n, brier=b/n) for (s, pool, h, m, k), (n, v, y, b) in sorted(calibration.items())]
    hist = [dict(pool=pool, method=m, survival_delta=ds, food_delta=df, count=n)
            for (pool, m, ds, df), n in sorted(distribution.items())]
    return rows, pair_table, cal, hist


def robustness(rows):
    grouped = defaultdict(list)
    keys = ("net_rate", "better_rate", "worse_rate", "survival_delta", "food_delta",
            "collision", "change_rate")
    for r in rows:
        if r["label"] in NAMES and r["subset"] == "all":
            grouped[r["threshold"], r["source"], r["pool"], r["horizon"], r["method"]].append(r)
    for (threshold, source, pool, h, method), trial_rows in sorted(grouped.items()):
        for drop in (("none", *NAMES) if threshold == "fixed" else ("none",)):
            keep = [r for r in trial_rows if r["label"] != drop]
            yield dict(threshold=threshold, source=source, pool=pool, horizon=h, method=method,
                       excluded=drop, wins=sum(r["net"] > 0 for r in keep),
                       losses=sum(r["net"] < 0 for r in keep), **equal_weight(keep, keys))


def selected(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def one(rows, **keys):
    row, = selected(rows, **keys)
    return row


def bootstrap(events, draws=10000):
    """Paired crossed bootstrap: resample models and whole environment-seed columns."""
    rng = np.random.default_rng(905)
    # Use identical resampling indices for every method, horizon and pool.
    trials = rng.multinomial(5, np.full(5, .2), size=draws)
    episodes = rng.multinomial(50, np.full(50, .02), size=draws)
    for pool, h, method in product(POOLS, HORIZONS, "BCDE"):
        block = np.zeros((5, 50, 2))
        for r in events:
            if (r["pool"], r["h"], r["method"]) == (pool, h, method):
                block[NAMES.index(r["name"]), r["seed"]-1000000] = r["net"], r["paired"]
        totals = block.sum(axis=1)
        baseline = float(np.mean(totals[:, 0]/totals[:, 1]))
        paired = np.einsum("de,sek->dsk", episodes, block)
        keep = (paired[:, :, 1] > 0).all(axis=1)
        samples = np.sum(trials[keep] * paired[keep, :, 0]/paired[keep, :, 1], axis=1)/5
        lo, hi = np.quantile(samples, [.025, .975])
        yield dict(pool=pool, horizon=h, method=method, effect=baseline, lower=float(lo),
                   upper=float(hi), draws=draws, valid=int(keep.sum()), seed=905)


def contrasts(actions):
    """Direct paired comparison of restrictions, plus descriptive A/D subgroups."""
    from itertools import groupby
    result = defaultdict(Outcome)
    with actions.open(encoding="utf-8", newline="") as f:
        for (trial, seed, _), rows in groupby(csv.DictReader(f), lambda r: (r["name"], r["seed"], r["step"])):
            options = list(rows)
            if options[0]["previous"] == "True" or options[0]["fixed"] != "True":
                continue
            for r in options:
                for field in ("y10", "y50", "food", "survival", "action", "length"):
                    r[field] = int(r[field]) if r[field] else None
                r["immediate"] = r["immediate"] == "True"
            pick = {m: next(r for r in options if m in r["three"]) for m in METHODS}
            for first, second in ("BD", "CE", "AD"):
                a, b = pick[first], pick[second]
                subsets = ["all"]
                if first == "A":
                    subsets.append("A_timeout" if a["end"] == "no_food_limit" else "A_other")
                    subsets.append("3-9" if a["length"] < 10 else "10+")
                    if trial != "Wide-A":
                        subsets.append("without-A")
                for subset, h in product(subsets, HORIZONS):
                    result[first, second, subset, h].update((trial, seed), a, b, h)
    return [dict(reference=a, alternative=b, subgroup=s, horizon=h, **obj.row())
            for (a, b, s, h), obj in result.items()]


def publish(p):
    p.stage("aggregation", detail="主評価・試行ごとの対応差・感度分析")
    trials = {t["name"]: t for t in plan()}
    if prior() != {name: t["fixed"] for name, t in trials.items()}:
        raise ValueError("Previous thresholds changed")
    outcomes, ranks, calibration, distribution, events = accumulate(trials, p)
    rows, pair_table, cal, hist = tables(outcomes, ranks, calibration, distribution)
    prev = dict(threshold="fixed", source="previous", pool="safe", label="all", horizon=10)
    pair = one(pair_table, **prev, top_two=False)
    check = one(rows, **prev, method="B", subset="all")
    if (check["boards"], check["better"], check["worse"], pair["pair_states"], pair["pairs"],
            pair["q_accuracy"], pair["risk_accuracy"]) != (1209, 7, 5, 46, 89, 50/89, 62/89):
        raise ValueError("Reference metrics changed")
    for name, table in (("choices", rows), ("pairs", pair_table), ("calibration", cal),
                        ("effects", hist), ("trials", list(robustness(rows)))):
        write_table(PUBLIC/name, table)
    write_table(ROOT/"episodes", events)
    write_table(PUBLIC/"bootstrap", list(bootstrap(events)))
    write_table(PUBLIC/"contrasts", contrasts(ROOT/"actions.csv"))
    figures(rows, pair_table, hist)
    p.wait("集計完了", "リプレイと検証へ")


def figures(rows, pair_table, hist):
    common = dict(source="new", label="all", pool="three")
    data = selected(rows, **common, subset="all")
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    levels = [5, 10, 20, 30, 50]
    colors = ("#275977", "#b75724", "#108174")
    for i, h in enumerate(HORIZONS):
        ax = axes[0, i]
        style(ax, f"{h} steps · unlike outcomes, top two Q actions")
        for col, key, label in zip(colors, ("q_accuracy", "risk_accuracy"), ("Q", "Risk")):
            values = [one(pair_table, **common, threshold=f"p{k}", horizon=h, top_two=True)[key]
                      for k in levels]
            ax.plot(levels, [100*v if v is not None else np.nan for v in values], ".-", color=col, label=label)
        ax.axhline(50, color="#888888", linestyle="--", linewidth=.8)
        ax.set(ylabel="Pair accuracy (%)", xticks=levels, xlabel="Cumulative gap percentile")
        ax.legend()
        ax = axes[1, i]
        style(ax, f"{h} steps · fewer collisions than A")
        ax.axhline(0, color="#888888", linewidth=.8)
        for m, col, ls in (("B", colors[1], "--"), ("C", colors[2], "--"),
                           ("D", colors[1], "-"), ("E", colors[2], "-")):
            series = [100*one(data, threshold=f"p{k}", method=m, horizon=h)["net_rate"] for k in levels]
            ax.plot(levels, series, marker=".", color=col, linestyle=ls, label=m)
        ax.set(ylabel="Net improvement (percentage points)", xticks=levels, xlabel="Cumulative gap percentile")
        ax.legend(ncol=4)
    fig.savefig(PUBLIC/"gaps.png", dpi=140)

    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    x = np.arange(5)
    for i, h in enumerate(HORIZONS):
        ax = axes[0, i]
        style(ax, f"D vs A · changes by trial at {h} steps")
        by_trial = [one(rows, threshold="fixed", pool="three", source="new", label=name,
                        horizon=h, subset="all", method="D") for name in NAMES]
        for j, key in enumerate(("better", "worse")):
            bars = ax.bar(x+(j-.5)*.37, [r[key] for r in by_trial], width=.36, label=key, color=colors[2-j])
            ax.bar_label(bars, fontsize=8)
        ax.set(xticks=x, xticklabels=list("ABCDE"), ylabel="Boards")
        ax.margins(y=.22)
        ax.legend()
    ax = axes[1, 0]
    style(ax, "D vs A · all changed first actions")
    sub = selected(hist, pool="three", method="D")
    pts = ax.scatter([r["survival_delta"] for r in sub], [r["food_delta"] for r in sub],
                     c=np.log10([r["count"] for r in sub]), s=16, cmap="viridis")
    ax.set(xlabel="Survival difference (steps)", ylabel="Food difference")
    fig.colorbar(pts, ax=ax, label="log10(count)")
    ax = axes[1, 1]
    style(ax, "D vs A · food distribution on changed boards")
    counts = Counter()
    for r in sub:
        counts[r["food_delta"]] += r["count"]
    ax.bar(sorted(counts), [counts[k] for k in sorted(counts)], color=colors[0])
    ax.set(xlabel="Food difference within 50 steps", ylabel="Boards (log scale)", yscale="log")
    fig.savefig(PUBLIC/"effects.png", dpi=140)

    fig = Figure(figsize=(12, 4.5), layout="constrained")
    for ax, h in zip(fig.subplots(1, 2), HORIZONS):
        style(ax, f"Fixed gaps · {h}-step collision rate")
        for j, pool in enumerate(POOLS):
            vals = [100*one(rows, threshold="fixed", pool=pool, source="new", label="all",
                            horizon=h, subset="all", method=m)["collision"] for m in METHODS]
            bars = ax.bar(x+(j-.5)*.38, vals, width=.37, color=colors[j], label=pool)
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.set(xticks=x, xticklabels=list(METHODS), ylabel="Observed collisions (%)")
        ax.margins(y=.3)
        ax.legend(ncol=2)
    fig.savefig(PUBLIC/"choices.png", dpi=140)
