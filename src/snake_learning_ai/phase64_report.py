"""Paired endpoint estimates and signed diagnostic panels for Phase 6.4."""
from statistics import mean, pstdev

import numpy as np
import torch
from matplotlib.figure import Figure

from .comparison import write_table
from .phase3 import load_state, model_steps, read
from .phase43 import MODES
from .phase52_analysis import validate_rows
from .phase62_report import by_length, outcomes
from .phase63_probe import bank_stats, responses
from .phase63_report import flags
from .phase64 import (ARCHIVE, DESIGN, LATE, LIMIT, PUBLIC, ROOT, RULE, SEEDS, TRIALS,
                      archive_rows, development, load_agent, prev, weights)
from .protocol import load_protocol
from .training_report import style, write_csv

GROUPS = {"A0": list(ARCHIVE.values()), "A1": TRIALS}
COLORS = {"A0": "#345d89", "A1": "#ba451e"}
METRICS = ("score_mean", "survival_mean", "no_food_rate", "zero_score_rate",
           "early_collision_rate", "reach_30", "reach_40", "reach_50", "reach_60")


def interval(differences):
    spec = DESIGN["bootstrap"]
    x = np.asarray(differences, dtype=float)
    if x.shape != (10,) or not np.isfinite(x).all():
        raise ValueError("Expected ten finite paired training differences")
    rng = np.random.Generator(np.random.PCG64(spec["seed"]))
    estimates = rng.choice(x, size=(spec["samples"], len(x))).mean(axis=1)
    lo, hi = np.percentile(estimates, spec["percentiles"], method=spec["method"])
    return dict(delta=float(x.mean()), sd=float(x.std()), lower=float(lo), upper=float(hi),
                wins=int((x > 0).sum()), ties=int((x == 0).sum()))


def estimates(rows, histories):
    summary, trials, pairs, bands = [], [], [], []
    for mode in MODES:
        paired = {}
        for group, names in GROUPS.items():
            cell = f"{group}-{mode}"
            data = [r for r in rows if r["activation"] == group and r["evaluation"] == mode]
            failures = 0
            for name in names:
                selected = [r for r in data if r["policy"] == name]
                if len(selected) != 100:
                    raise ValueError("Each model requires 100 episodes per mode")
                result = outcomes(name+"-"+mode, selected)
                paired[group, name[-1]] = result
                fail = result["score_mean"] < RULE["low_score_cutoff"]
                failures += int(fail)
                trials.append(dict(group=group, trial=name, key=name[-1], seed=SEEDS[name[-1]],
                                   mode=mode, failure=fail if mode == "M0" else None,
                                   samples=len(histories[name]), **flags(histories[name]), **result))
            summary.append(dict(group=group, mode=mode, **outcomes(cell, data),
                                failures=failures if mode == "M0" else None,
                                persistent_zero=sum(flags(histories[n])["zero_persistent"] for n in names)))
            bands.extend(by_length(cell, data))
        for metric in METRICS:
            diff = {k: paired["A1", k][metric]-paired["A0", k][metric] for k in SEEDS}
            pairs.append(dict(mode=mode, metric=metric, **diff, **interval(list(diff.values()))))
    return summary, trials, pairs, bands


def probes(name, bank):
    """Use only archived time points; never synthesize missing gradients or TD losses."""
    history = []
    previous = 0
    wide = name.startswith("Wide-")
    for step in model_steps() if wide else prev.EARLY+LATE:
        if wide:
            row = dict(step=step)
        else:
            folder = ROOT if name in TRIALS else prev.ROOT
            row = read(folder/name/f"probe-{step:07d}.json")
            if (row["step"] != step or row["start"] != previous or sum(row["executed"]) != step-previous
                    or sum(row["reward_counts"].values()) != min(step, 200000)):
                raise ValueError("Invalid diagnostic window")
        if name not in TRIALS:
            model = load_agent(name, "cuda", step).online
            acts, q, stats = responses(model, bank, details=True, signed=True)
            check = bank_stats(acts[-1], q)
            if wide:
                row.update(all=check, layers=stats)
            else:
                if check != row["all"]:
                    raise ValueError(f"Archived probe mismatch {name} / {step}")
                for layer, extra in zip(row["layers"], stats, strict=True):
                    layer.update(extra)
        history.append(row)
        previous = step
    return history


def diagnostics(histories):
    table, layers, units = [], [], []
    for group, names in GROUPS.items():
        for name in names:
            for r in histories[name]:
                step, values = r["step"], r["all"]
                info = dict(group=group, trial=name, step=step, common=step in model_steps(),
                            matched=step in model_steps() or name[-1] in prev.NEW)
                last = r["layers"][-2]
                table.append(dict(**info, **{k: values[k] for k in ("zero", "constant_q", "single_action",
                                  "zero_inputs", "q_variance", "q_range", "q_margin", "greedy")},
                                  positive=last["positive"], negative=last["negative"], zero_rate=last["zero_rate"],
                                  grad_norm=last.get("grad_norm"), start=r.get("start"),
                                  loss=r.get("loss"), executed=r.get("executed")))
                for layer in r["layers"]:
                    layers.append(dict(**info, **{k: layer.get(k) for k in ("layer", "pre", "post", "positive",
                                       "negative", "zero_rate", "grad_norm", "weight_delta", "bias_delta")}))
                units.append(dict(**info, **{f"u{i}": round(v, 4) for i, v in enumerate(values["unit_positive"])}))
    write_csv(PUBLIC/"probes.csv", table)
    write_csv(PUBLIC/"layers.csv", layers)
    write_csv(PUBLIC/"units.csv", units)
    return table


def resources():
    for name in TRIALS:
        final = read(ROOT/name/"finished.json")
        logs = [read(ROOT/name/f"step-{s:07d}.json") for s in range(10000, LIMIT+1, 10000)]
        if final["updates"] != 247501 or sum(r["batch_count"] for r in logs) != final["updates"]:
            raise ValueError("Incorrect optimizer count")
        yield dict(trial=name, seed=SEEDS[name[-1]], **final,
                   training_seconds=sum(r["train_seconds"] for r in logs),
                   min_commit_mib=min(r["min_commit_free_mib"] for r in logs),
                   rss_mib=max(r["rss_mib"] for r in logs), vram_mib=max(r["vram_used_mib"] for r in logs),
                   min_available_mib=min(r["available_mib"] for r in logs))


def confirm_archive(rows):
    saved = read(prev.ROOT/"pooled.json")
    original = [dict(r, activation="A0") for r in saved if r["reward"] == "R0"]
    for r in original:
        del r["reward"], r["cohort"]
    if original != [r for r in rows if r["activation"] == "A0"]:
        raise ValueError("Reference episodes differ from verified Phase 6.3 records")
    for name in ARCHIVE.values():
        endpoint = weights(name)
        state = load_state(endpoint.parents[1]/"checkpoints"/"step-1000000.pt")
        model = load_state(endpoint)
        if (state["steps"] != LIMIT or state["identity"][:3] != ("DDQN", SEEDS[name[-1]], model["config"])
                or state["identity"][3] != load_protocol().settings):
            raise ValueError("Reference recovery identity mismatch")
        torch.testing.assert_close(model["online"], state["online"], atol=0, rtol=0)


def publish(p, bank):
    p.stage("aggregation", detail="新旧モデルと保存済み診断の照合")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    if any(read(ROOT/f"{key}.json")["episodes"] != 3000 for key in ("evaluated", "verified")):
        raise ValueError("Verify all new episodes first")
    histories, fixed, dev, trends = {}, [], [], []
    protocol = load_protocol()
    for group, names in GROUPS.items():
        for name in names:
            histories[name] = probes(name, bank)
            rows = archive_rows(name) if group == "A0" else read(ROOT/"fixed"/name/"episodes.json")
            validate_rows(rows, name, protocol.seeds("comparison"))
            if any(r["train_seed"] != SEEDS[name[-1]] for r in rows):
                raise ValueError("Wrong training seed")
            fixed.extend(dict(r, activation=group) for r in rows)
            scores = {}
            for step in LATE:
                data = development(name, step)
                if [r["seed"] for r in data] != list(protocol.seeds("development")):
                    raise ValueError("Invalid development evaluation")
                scores[step] = mean(r["food_eaten"] for r in data)
                dev.append(dict(group=group, trial=name, step=step, score=scores[step]))
            late = [scores[t] for t in DESIGN["late"]]
            trends.append(dict(group=group, trial=name, early=mean(scores[t] for t in DESIGN["early"]),
                               late=mean(late), late_sd=pstdev(late), final=scores[LIMIT]))
    confirm_archive(fixed)
    summary, trials, pairs, bands = estimates(fixed, histories)
    write_table(ROOT/"fixed_all", fixed)
    write_table(PUBLIC/"comparison", summary)
    write_table(PUBLIC/"paired", pairs)
    for stem, rows in (("trials", trials), ("by_length", bands), ("development", dev),
                       ("trends", trends), ("resources", list(resources()))):
        write_csv(PUBLIC/f"{stem}.csv", rows)
    figures(histories, diagnostics(histories), dev, summary, pairs)
    p.wait("集計完了", "ビューア・テスト・Git 反映")


def figures(histories, probes, dev, summary, pairs):
    fig = Figure(figsize=(12, 5), layout="constrained")
    left, right = fig.subplots(1, 2)
    style(left, "Development M0 · mean ± training seed SD")
    style(right, "Fixed M0 · paired score differences (A1 − A0)")
    for group, color in COLORS.items():
        y = np.array([r["score"] for r in dev if r["group"] == group]).reshape(10, 10)
        x = np.array(LATE)/LIMIT
        left.plot(x, y.mean(0), "o-", color=color, label=group)
        left.fill_between(x, y.mean(0)-y.std(0), y.mean(0)+y.std(0), color=color, alpha=.13)
    left.set(xlabel="Transitions (millions)", ylabel="Food per game")
    left.legend(frameon=False)
    diff = pairs[0]
    values = [diff[k] for k in SEEDS]
    right.axhline(0, color="#536578", lw=.8)
    right.bar(list(SEEDS), values, color=[COLORS["A1" if v > 0 else "A0"] for v in values])
    right.axhline(diff["delta"], ls="--", lw=1.6, color="#212e40", label="Paired mean")
    right.axhspan(diff["lower"], diff["upper"], alpha=.1, color="#233246", label="95% bootstrap CI")
    right.legend(frameon=False)
    right.set_xlabel("Training seed")
    fig.savefig(PUBLIC/"learning.png", dpi=150)

    fig = Figure(figsize=(12, 9), layout="constrained")
    axes = fig.subplots(3, 2)
    for r, (key, title) in enumerate((("positive", "Positive fraction"), ("negative", "Negative fraction"),
                                      ("zero_rate", "Exact zero fraction"))):
        for i, ax in enumerate(axes[r]):
            style(ax, title + (" · F–J" if i == 0 else " · A–J"))
            for group, color in COLORS.items():
                steps = prev.EARLY if i == 0 else model_steps()
                data = [p for p in probes if p["group"] == group and
                        (p["trial"][-1] in prev.NEW if i == 0 else p["common"])]
                y = [mean(p[key] for p in data if p["step"] == t) for t in steps]
                ax.plot(np.array(steps)/1000, y, ".-", color=color, label=group)
            ax.set_ylim(-.04, 1.04)
            ax.set_xlabel("Transitions (thousands)")
    axes[0, 0].legend(frameon=False)
    fig.savefig(PUBLIC/"activation.png", dpi=150)

    fig = Figure(figsize=(12, 7.5), layout="constrained")
    for (ax, key, title) in zip(fig.subplots(2, 2).flat,
                                 ("grad_norm", "q_variance", "q_margin", "loss"),
                                 ("Last FC hidden gradient norm", "Q variance across inputs",
                                  "Top two Q gap", "Mean TD loss")):
        style(ax, title+" · F–J")
        for group, color in COLORS.items():
            data = [p for p in probes if p["group"] == group and p["trial"][-1] in prev.NEW]
            steps = sorted({p["step"] for p in data if p[key] is not None})
            y = [mean(p[key] for p in data if p["step"] == t) for t in steps]
            ax.plot(np.array(steps)/1000, y, ".-", color=color, label=group)
        ax.set_xscale("symlog", linthresh=50)
        ax.set_yscale("symlog", linthresh=1e-7)
        ax.set_xlabel("Transitions (thousands) · log after 50k")
        ax.legend(frameon=False)
    fig.savefig(PUBLIC/"gradients.png", dpi=150)

    fig = Figure(figsize=(12, 12), layout="constrained")
    axes = fig.subplots(10, 2, sharex=True)
    for col, (group, names) in enumerate(GROUPS.items()):
        axes[0, col].set_title(group+" · final hidden units")
        for name, ax in zip(names, axes[:, col]):
            data = [r["all"]["unit_positive"] for r in histories[name] if r["step"] in model_steps()]
            image = ax.imshow(np.array(data).T, aspect="auto", vmin=0, vmax=1, cmap="viridis",
                              interpolation="nearest", origin="lower")
            ax.set_ylabel(name)
        axes[-1, col].set(xticks=range(len(model_steps())), xticklabels=[s//1000 for s in model_steps()],
                          xlabel="Shared snapshots (thousands of transitions)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Positive fraction on 1,000 inputs", shrink=.8)
    fig.savefig(PUBLIC/"heatmap.png", dpi=150)

    fig = Figure(figsize=(12, 7), layout="constrained")
    for ax, (key, title) in zip(fig.subplots(2, 2).flat, (
            ("reach", "Fixed M0 · length reached (%)"), ("cycle_episodes", "Ordered cycles per 1,000 episodes"),
            ("o2_per_1000", "O2 revisits per 1,000 steps"), ("survival_mean", "Mean survival steps"))):
        style(ax, title)
        for j, (group, color) in enumerate(COLORS.items()):
            subset = [r for r in summary if r["group"] == group]
            if key == "reach":
                labels = (30, 40, 50, 60)
                y = [100*subset[0][f"reach_{n}"] for n in labels]
            else:
                labels = MODES
                y = [r[key] for r in subset]
            bars = ax.bar(np.arange(len(labels))+.36*(j-.5), y, width=.34, color=color, label=group)
            ax.set(xticks=range(len(labels)), xticklabels=labels)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.margins(y=.19)
        ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(PUBLIC/"survival.png", dpi=150)
