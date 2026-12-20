"""P0/P1/P2 comparison with separate training, development and branch cohorts."""
from statistics import mean, pstdev

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .phase3 import read
from .phase90_report import training, development, cell, by_length
from .phase903 import (NAMES, MODES, SEEDS, ROOT, PUBLIC, END, START, RUN, METRICS, HORIZONS,
                       standard, prior)
from .phase903_metrics import branch_tables, development as forecasts
from .training import write_json
from .training_report import style, write_csv


GROUPS = ("P0", "P1", "P2")
COLORS = ("#476283", "#ba5a26", "#008475")


def fixed():
    rows = read(ROOT/"episodes.json")
    aggregate, trials, paired, bands = [], [], [], []
    for mode in MODES:
        for condition in GROUPS:
            step = START if condition == "P0" else END
            subset = [r for r in rows if r["condition"] == condition and r["evaluation"] == mode]
            if len(subset) != 500 or any(r["transition"] != step for r in subset):
                raise ValueError("Invalid fixed endpoint")
            result = cell(step, mode, subset)
            result.update(method=condition+"-"+mode, condition=condition,
                          collision_per_1000=1000*(result["wall_collision"]+result["self_collision"])/result["steps"])
            aggregate.append(result)
            bands.extend(dict(condition=condition, **r) for r in by_length(step, mode, subset))
            for name in NAMES:
                trial = [r for r in subset if r["policy"] == name]
                item = cell(step, mode, trial)
                item["method"] = result["method"]
                trials.append(dict(condition=condition, trial=name, seed=SEEDS[name[-1]], **item))
        for name in NAMES:
            a, b, c = [r for r in trials if r["mode"] == mode and r["trial"] == name]
            paired.append(dict(mode=mode, name=name, seed=SEEDS[name[-1]],
                               p0=a["score_mean"], p1=b["score_mean"], p2=c["score_mean"],
                               vs_p1=c["score_mean"]-b["score_mean"], vs_p0=c["score_mean"]-a["score_mean"],
                               survival_vs_p1=c["survival_mean"]-b["survival_mean"]))
    if [r["score_mean"] for r in aggregate[:2]] != [38.620, 36.054]:
        raise ValueError("Historical mismatch")
    write_table(PUBLIC/"comparison", aggregate)
    write_csv(PUBLIC/"trials.csv", trials)
    write_csv(PUBLIC/"paired.csv", paired)
    write_csv(PUBLIC/"collisions.csv", bands)
    for mode in MODES:
        delta = [r["vs_p1"] for r in paired if r["mode"] == mode]
        print(mode, "paired", delta, mean(delta), pstdev(delta), flush=True)
    return aggregate, bands, paired


def training_tables():
    probes, usage, losses, dev = [], [], [], []
    for name in NAMES:
        data, resource = training(name, RUN)
        probes.extend(data)
        usage.append(resource)
        for condition, run in (("P1", standard.RUN), ("P2", RUN)):
            for r in development(name, run):
                if r["step"] >= START:
                    dev.append(dict(condition=condition, **r))
        for step in range(START+prior.INTERVAL, END+1, prior.INTERVAL):
            log = read(ROOT/name/f"step-{step}.json")
            if not np.isfinite([log[k] for k in METRICS]).all():
                raise ValueError("Nonfinite diagnostic")
            losses.append(dict(trial=name, step=step, **{k: log[k] for k in METRICS},
                               **{f"rate{h}": log[f"hits{h}"]/log[f"valid{h}"] for h in HORIZONS}))
    for key, data in (("probes", probes), ("resources", usage), ("losses", losses), ("development", dev)):
        write_csv(PUBLIC/(key+".csv"), data)
    return losses, dev


def performance(aggregate, bands, pairs, losses, dev):
    fig = Figure(figsize=(12, 8), layout="constrained")
    a, b, c, d = fig.subplots(2, 2).ravel()
    style(a, "Development M0 · mean ± SD of five trial means")
    style(b, "Fixed score · 100 boards per trial")
    style(c, "M0 · collisions per 1,000 actions by length")
    style(d, "M0 · fraction reaching length")
    for i, (label, color) in enumerate(zip(GROUPS, COLORS)):
        if i:
            x = np.arange(40, 51)/10
            y = np.array([r["score"] for r in dev if r["condition"] == label]).reshape(5, 11)
            a.plot(x, y.mean(0), "o-", color=color, label=label)
            a.fill_between(x, y.mean(0)-y.std(0), y.mean(0)+y.std(0), color=color, alpha=.12)
        b.bar(np.arange(5)+(i-1)*.25, [r[label.lower()] for r in pairs[:5]],
              color=color, width=.24, label=label)
        subset = [r for r in bands if r["mode"] == "M0" and r["condition"] == label and r["lower"] < 70]
        c.plot([r["lower"] for r in subset], [r["all_per_1000"] for r in subset], "o-", color=color)
        d.plot(range(30, 71, 10), [aggregate[i][f"reach_{k}"] for k in range(30, 71, 10)], "o-", color=color)
    a.set_xlabel("Cumulative transitions (millions)")
    a.legend()
    b.set(xticks=range(5), xticklabels=list(SEEDS))
    b.legend(ncol=3, fontsize=8)
    c.set_xlabel("Length band lower bound · 70+ omitted due to small samples")
    fig.savefig(PUBLIC/"learning.png", dpi=150)

    fig = Figure(figsize=(12, 8), layout="constrained")
    for ax, key, title in zip(fig.subplots(2, 2).ravel(), ("rate", "bce", "grad", "loss"),
                              ("Positive fraction", "Auxiliary BCE", "Weighted head gradient norm", "DDQN loss")):
        style(ax, title)
        for j, h in enumerate(HORIZONS if key != "loss" else ("",)):
            y = np.array([r[key+str(h)] for r in losses]).reshape(5, 100)
            ax.plot(np.arange(401, 501)/100, y.mean(0), color=COLORS[j+1], label=f"{h} steps" if h else "TD")
        ax.legend()
        ax.set_xlabel("Cumulative transitions (millions)")
    fig.savefig(PUBLIC/"training.png", dpi=150)


def predictions(calibration, remaining, p2, ranked):
    fig = Figure(figsize=(12, 8), layout="constrained")
    a, b, c, d = fig.subplots(2, 2).ravel()
    style(a, "Calibration · development M0, executed actions")
    style(b, "Mean risk before collision · development M0")
    style(c, "Q and predicted risk · one dot per distance to collision")
    style(d, "Branch survival · 100-step cap, collision-conditioned")
    a.plot([0, 1], [0, 1], "--", color="#a7b4bf")
    a.set(xlabel="Predicted probability", ylabel="Observed frequency")
    b.set_xlabel("Remaining actions including impact")
    b.invert_xaxis()
    c.set(xlabel="Mean selected Q", ylabel="Mean predicted probability")
    for j, h in enumerate(HORIZONS):
        color = COLORS[j+1]
        rows = [r for r in calibration if r["horizon"] == h and r["n"]]
        a.plot([r["predicted"] for r in rows], [r["observed"] for r in rows], "o-", label=f"{h} steps", color=color)
        rows = [r for r in remaining if r["horizon"] == h and r["turns"] <= 100]
        b.plot([r["turns"] for r in rows], [r["risk"] for r in rows], color=color)
        c.scatter([r["q"] for r in rows], [r["risk"] for r in rows], color=color, s=12)
        d.bar(np.arange(3)+(j-.5)*.38, [r["survival_mean"] for r in ranked if r["horizon"] == h],
              width=.36, color=color)
    a.legend()
    d.set(xticks=range(3), xticklabels=["Lowest risk", "Middle", "Highest risk"], ylabel="Survival steps")
    fig.savefig(PUBLIC/"calibration.png", dpi=150)

    fig = Figure(figsize=(12, 5), layout="constrained")
    a, b = fig.subplots(1, 2)
    style(a, "Alternative survives +10 steps")
    style(b, "Static tail reachability")
    old = read(standard.PUBLIC/"decisions.json")
    for label, color, rows in zip(GROUPS, COLORS, ([r for r in old if r["step"] == START],
                                                  [r for r in old if r["step"] == END], p2["decisions"])):
        for ax, key in ((a, "plus10_mean"), (b, "tail_mean")):
            ax.plot(range(len(rows)), [r[key] for r in rows], "o-", color=color, label=label)
    for ax in (a, b):
        ax.set(xticks=range(len(standard.LAGS)), xticklabels=standard.LAGS, xlabel="Steps before fatal decision")
        ax.invert_xaxis()
        ax.legend()
    fig.savefig(PUBLIC/"branches.png", dpi=150)


def publish(p):
    PUBLIC.mkdir(exist_ok=True, parents=True)
    p.stage("aggregation", detail="学習ログ・対応差・予測校正・反実仮想を別集計")
    write_json(PUBLIC/"design.json", read(ROOT/"design.json"))
    performance(*fixed(), *training_tables())
    predictions(*forecasts(), *branch_tables())
    p.wait("比較集計完了", "リプレイ生成とテストへ")
