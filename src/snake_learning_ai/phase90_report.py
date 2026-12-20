"""Phase 9.0 accounting, paired training seeds and length-specific exposure."""
from statistics import mean, pstdev

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .phase3 import load_state, read
from .phase43 import MODES
from .phase62_report import outcomes
from .phase90 import DEFAULT, FIXED, INTERVAL, NAMES, PERIOD, PUBLIC, SEEDS
from .phase90_eval import BANDS
from .protocol import load_protocol
from .training_report import style, write_csv

LENGTHS = (30, 40, 50, 60, 70, 80, 100, 150, 200, 300, 400)
COLORS = ("#136085", "#b05514", "#00846b", "#88409c", "#b52f55")


def training(name, run=DEFAULT):
    ROOT, START, END = run.root, run.start, run.end
    folder = ROOT/name
    base = read(ROOT/"pilot"/"recovery.json")[name]
    index = base["completed"]
    cursor = START-base["actions"]
    logs, probes = [], []
    allowed = load_protocol().seeds("training")
    for step in range(START+INTERVAL, END+1, INTERVAL):
        record = read(folder/f"step-{step}.json")
        run.validate(step, record["updates"])
        if ((record["transition"], record["trial"], record["seed"], record["batch_count"]) !=
                (step, name, SEEDS[name[-1]], INTERVAL//4) or
                not np.isfinite([record[k] for k in ("loss", "mean_q", "norm")]).all()):
            raise ValueError("Training log mismatch")
        for row in read(folder/f"step-{step}.episodes"):
            if index == base["completed"] and row["seed"] != base["episode_seed"]:
                raise ValueError("Active episode lost")
            cursor += row["steps"]
            index += 1
            if (row["seed"] not in allowed or cursor != row["transition"] or index != row["episode"]
                    or not step-INTERVAL < cursor <= step):
                raise ValueError("Non-consecutive training episodes")
        if index != record["completed_episodes"]:
            raise ValueError("Episode counter mismatch")
        logs.append(record)
        if step % PERIOD:
            continue
        d = read(folder/f"probe-{step}.json")
        a = d["all"]
        if ((d["step"], d["updates"], d["start"]) != (step, record["updates"], step-PERIOD)
                or sum(d["executed"]) != PERIOD or sum(a["greedy"]) != 1000):
            raise ValueError("Probe interval mismatch")
        probes.append(dict(trial=name, step=step, updates=d["updates"], loss=d["loss"], norm=d["norm"],
                           q_mean=d["q_mean"], q_variance=a["q_variance"], q_range=a["q_range"],
                           positive=a["positive"], silent=a["zero_inputs"], zero=a["zero"],
                           constant_q=a["constant_q"], single_action=a["single_action"],
                           weight_change=d["weight_change"],
                           **{f"exec_{j}": v for j, v in enumerate(d["executed"])},
                           **{f"greedy_{j}": v for j, v in enumerate(a["greedy"])}))
    state = load_state(folder/"checkpoints"/f"step-{END}.pt")
    run.validate(state["steps"], state["updates"])
    if cursor+len(state["actions"]) != END or state["steps"] != END:
        raise ValueError("Unaccounted final episode")
    elapsed = sum(r["train_seconds"] for r in logs)
    return probes, dict(trial=name, transitions=END-START, updates=state["updates"], seconds=elapsed,
                        speed=(END-START)/elapsed, peak_rss=max(r["rss_mib"] for r in logs),
                        peak_vram=max(r["vram_used_mib"] for r in logs),
                        min_commit=min(r["min_commit_free_mib"] for r in logs))


def development(name, run=DEFAULT):
    START, END, weights = run.start, run.end, run.weights
    seeds = load_protocol().seeds("development")
    for step in range(PERIOD, END+1, PERIOD):
        path = weights(name, step)
        model = load_state(path)
        if (model["name"], model["seed"], model["transition"]) != (name, SEEDS[name[-1]], step):
            raise ValueError("Development model mismatch")
        data = read(path.parents[1]/f"development-{step}"/"episodes.json")
        if [(r["seed"], r["policy"], r["policy_seed"]) for r in data] != [
                (seed, name, SEEDS[name[-1]]) for seed in seeds]:
            raise ValueError("Unexpected development cohort")
        yield dict(trial=name, step=step, archived=step <= START, episodes=len(data),
                   score=mean(r["food_eaten"] for r in data), survival=mean(r["survival_steps"] for r in data))


def by_length(step, mode, rows):
    for i, low in enumerate(BANDS):
        stop = BANDS[i+1] if i < len(BANDS)-1 else 400
        exposure = sum(r[f"band_{low}"] for r in rows)
        hits = [r["end_reason"] for r in rows if low <= r["length"] < stop]
        wall = hits.count("wall_collision")
        body = hits.count("self_collision")
        yield dict(step=step, mode=mode, lower=low, upper=stop-1, steps=exposure, wall=wall, body=body,
                   body_per_1000=1000*body/exposure if exposure else None,
                   wall_per_1000=1000*wall/exposure if exposure else None,
                   all_per_1000=1000*(body+wall)/exposure if exposure else None)


def cell(step, mode, rows):
    result = outcomes(f"{step//1000000}M-{mode}", rows)
    return dict(result, mode=mode, transitions_per_trial=step,
                survival_max=max(r["survival_steps"] for r in rows), occupancy_max=max(r["occupancy"] for r in rows),
                cycle_rate=result["cycle_episodes"]/len(rows),
                **{f"reach_{k}": mean(r["length"] >= k for r in rows) for k in LENGTHS})


def change(a, b, trial):
    delta = b["score_mean"]-a["score_mean"]
    keys = ["survival_mean", "steps_per_food", "cycle_rate", "self_collision_rate", "no_food_rate",
            "self_per_1000", *[f"reach_{k}" for k in LENGTHS]]
    return dict(mode=a["mode"], trial=trial, start=a["transitions_per_trial"], end=b["transitions_per_trial"],
                before=a["score_mean"], after=b["score_mean"], score_delta=delta,
                gain_percent=100*delta/a["score_mean"] if a["score_mean"] else None,
                **{k+"_delta": b[k]-a[k] if None not in (a[k], b[k]) else None for k in keys})


def publish(p, run=DEFAULT, public=PUBLIC, fixed=FIXED):
    ROOT, PUBLIC, FIXED = run.root, public, fixed
    p.stage("aggregation", detail="遷移数・更新数・学習エピソードの連続性と評価母数を確認")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    probes, resources, dev = [], [], []
    for name in NAMES:
        data, usage = training(name, run)
        probes.extend(data)
        resources.append(usage)
        dev.extend(development(name, run))
    rows = read(ROOT/"episodes.json")
    cells, trials, reach, bands, pairs, intervals = [], [], [], [], [], []
    for mode in MODES:
        previous = {}
        for step in FIXED:
            group = [r for r in rows if r["evaluation"] == mode and r["transition"] == step]
            if len(group) != 500:
                raise ValueError("Unexpected fixed episode count")
            aggregate = cell(step, mode, group)
            cells.append(aggregate)
            bands.extend(by_length(step, mode, group))
            for length in LENGTHS:
                hits = sum(r["length"] >= length for r in group)
                reach.append(dict(step=step, mode=mode, length=length, count=hits, total=len(group), rate=hits/len(group)))
            current = {}
            for name in NAMES:
                subset = [r for r in group if r["policy"] == name]
                if [(r["train_seed"], r["seed"]) for r in subset] != [
                        (SEEDS[name[-1]], s) for s in load_protocol().seeds("comparison")]:
                    raise ValueError("Unpaired trial")
                current[name] = cell(step, mode, subset)
                trials.append(dict(trial=name, seed=SEEDS[name[-1]], **current[name]))
            if previous:
                diff = [change(previous[n], current[n], n) for n in NAMES]
                pairs.extend(diff)
                intervals.append(dict(**change(previous["all"], aggregate, "all"),
                                      paired_sd=pstdev(d["score_delta"] for d in diff),
                                      improved=sum(d["score_delta"] > 0 for d in diff)))
            previous = dict(current, all=aggregate)
    if [c["score_mean"] for c in cells[:2]] != [32.014, 36.714]:
        raise ValueError("Historical score mismatch")
    write_table(PUBLIC/"comparison", cells)
    for stem, data in (("development", dev), ("probes", probes), ("resources", resources), ("paired", pairs),
                       ("reach", reach), ("collisions", bands), ("trials", trials), ("intervals", intervals)):
        write_csv(PUBLIC/f"{stem}.csv", data)
    p.stage("aggregation", detail=f"{run.end//10000}万までの学習曲線と長さ別の到達・衝突、安定性を可視化")
    figures(dev, probes, cells, bands, pairs, run, PUBLIC, FIXED)
    p.wait(f"全{len(fixed)}時点の比較完了", "リプレイ生成・テスト・Git 反映")


def figures(dev, probes, cells, bands, pairs, run=DEFAULT, public=PUBLIC, fixed=FIXED):
    PUBLIC, FIXED = public, fixed
    ticks = [n/1e6 for n in fixed]
    fig = Figure(figsize=(12, 7), layout="constrained")
    left, right = fig.subplots(2, 1, sharex=True)
    style(left, "Development M0 · 50 boards per trial")
    style(right, "Development M0 · mean ± SD across five training seeds")
    y = np.array([r["score"] for r in dev]).reshape(len(NAMES), run.end//PERIOD)
    x = np.arange(1, y.shape[1]+1)/10
    for label, series, color in zip(NAMES, y, COLORS):
        left.plot(x, series, ".-", lw=1.3, label=label, color=color)
    left.legend(ncol=5, fontsize=8)
    right.plot(x, y.mean(0), "o-", ms=3, color=COLORS[0])
    right.fill_between(x, y.mean(0)-y.std(0), y.mean(0)+y.std(0), color=COLORS[0], alpha=.15)
    right.set_xlabel("Cumulative transitions (millions)")
    for ax in (left, right):
        ax.axvline(run.start/1e6, color="#677688", ls="--")
        ax.axhline(50, color="#b08235", ls=":")
        ax.set_ylabel("Mean score")
    fig.savefig(PUBLIC/"learning.png", dpi=150)

    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    for ax, label, key in zip(axes, ("Mean score", "Mean survival", "Steps per food · positive scores",
                                     "Cycles · fraction of episodes"),
                               ("score_mean", "survival_mean", "steps_per_food", "cycle_rate")):
        style(ax, label)
        for mode, color in zip(MODES, COLORS):
            values = [r[key] for r in cells if r["mode"] == mode]
            ax.plot(ticks, values, "o-", color=color, label=mode, lw=2)
        ax.set(xticks=ticks, xlabel="Transitions (millions)")
    axes[0].legend(ncol=3)
    fig.savefig(PUBLIC/"fixed.png", dpi=150)

    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    for ax, title, key in zip(axes[:2], ("M0 · reached length (episodes out of 500)",
                                          "M0 · self-collisions / 1,000 pre-action steps"),
                              ("reach", "collisions")):
        style(ax, title)
        for j, (step, color) in enumerate(zip(FIXED, COLORS)):
            if key == "reach":
                values = [round(cells[j][f"reach_{k}"]*500) for k in LENGTHS[:6]]
                ax.plot(LENGTHS[:6], values, "o-", color=color, label=f"{j+1}M")
                ax.set(xticks=LENGTHS[:6], xlabel="Length")
            else:
                subset = [r for r in bands if r["mode"] == "M0" and r["step"] == step and r["lower"] < 100]
                ax.plot([r["lower"] for r in subset], [r["body_per_1000"] for r in subset],
                        "o-", color=color, label=f"{j+1}M")
                ax.set(xlabel="Length band · lower bound (labels show exposures below 500 steps)")
                for r in subset:
                    if 0 < r["steps"] < 500:
                        ax.annotate(f"n={r['steps']}", (r["lower"], r["body_per_1000"]),
                                    xytext=(-16, 8), textcoords="offset points", fontsize=8, color=color)
                ax.margins(y=.12)
        ax.legend(ncol=4, fontsize=8)
    for ax, key, title in zip(axes[2:], ("score_delta", "survival_mean_delta"),
                               ("M0 · score change", "M0 · survival change")):
        style(ax, title)
        for j, (step, color) in enumerate(zip(FIXED[1:], COLORS)):
            values = [r[key] for r in pairs if r["mode"] == "M0" and r["end"] == step]
            width = .75/(len(fixed)-1)
            shift = (j-(len(fixed)-2)/2)*width
            ax.bar(np.arange(5)+shift, values, width=width*.96, color=color, label=f"{j+1}M → {j+2}M")
        ax.axhline(0, color="#345", lw=.8)
        ax.set(xticks=np.arange(5), xticklabels=list(SEEDS))
        ax.legend(ncol=3, fontsize=8)
    fig.savefig(PUBLIC/"length.png", dpi=150)

    fig = Figure(figsize=(12, 10), layout="constrained")
    for ax, k, title in zip(fig.subplots(3, 2).ravel(),
                             ("q_mean", "q_variance", "loss", "norm", "positive", "weight_change"),
                             ("Mean Q", "Q variance across inputs", "Mean Huber loss", "Mean gradient norm",
                              "Final ReLU · positive fraction", "Weight change · L2 per 100k")):
        style(ax, title)
        for name, color in zip(NAMES, COLORS):
            data = [r for r in probes if r["trial"] == name]
            ax.plot([r["step"]/1e6 for r in data], [r[k] for r in data], ".-", color=color, label=name)
        if k == "q_mean":
            ax.legend(ncol=3, fontsize=8)
        ax.set_xlabel("Transitions (millions)")
    fig.savefig(PUBLIC/"stability.png", dpi=150)
