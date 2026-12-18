"""Summarize paired endpoint scores and training stability on matching windows."""
from itertools import combinations
from statistics import mean, pstdev

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .phase3 import read
from .phase4 import SEEDS, location
from .phase43 import MODES
from .phase52 import ROOT as PHASE52
from .phase52_analysis import FIXED_EPISODES, summarize_cell, validate_rows
from .phase61 import GAMMAS, GROUPS, PUBLIC, ROOT, STEPS, check_run
from .protocol import load_protocol
from .training_report import style, write_csv

COLORS = ("#436180", "#d36228", "#008672")
SIGNALS = ("mean_q", "loss", "gradient_norm")


def trial_logs(folder, name, method, *, gamma=None, interval=None):
    protocol = load_protocol()
    train_seeds = protocol.seeds("training")
    elapsed = episodes = 0
    logs, dev = [], []
    for step in range(10_000, STEPS+1, 10_000):
        file = folder / f"step-{step:07d}.json"
        log = read(file)
        if (log["trial"] != name or log["seed"] != SEEDS[name[-1]] or log["transition"] != step
                or log["updates"] != 1+(step-10_000)//4 or not np.isfinite([log[k] for k in SIGNALS]).all()):
            raise ValueError(f"Invalid learning log at {file}")
        completed = read(file.with_suffix(".episodes"))
        if interval:
            log.update(interval(completed))
        for episode in completed:
            episodes += 1
            elapsed += episode["steps"]
            if (episode["seed"] not in train_seeds or episode["episode"] != episodes
                    or episode["transition"] != elapsed):
                raise ValueError(f"Invalid training sequence at {file}")
        if episodes != log["completed_episodes"]:
            raise ValueError("Missing training episodes")
        logs.append(log)
        if step % 100_000 == 0:
            source = folder / f"development-{step}"
            rows = read(source / "episodes.json")
            summary = read(source / "summary.json")
            if (summary.get("mode", "M0") != "M0" or summary["transition"] != step or
                    [r["seed"] for r in rows] != list(protocol.seeds("development"))):
                raise ValueError(f"Wrong development evaluation: {source}")
            dev.append(dict(method=method, trial=name, gamma=GAMMAS[method] if gamma is None else gamma, step=step,
                            score=mean(r["food_eaten"] for r in rows)))
    return logs, dev


def stability(method, name, logs, *, gamma=None):
    """Only the 10k interval means are available in the archived G0 logs."""
    elapsed = sum(r["train_seconds"] for r in logs)
    final = logs[-20:]
    fields = {}
    for key in SIGNALS:
        values = [r[key] for r in final]
        fields["late_"+key] = mean(values)
        fields["late_sd_"+key] = pstdev(values)
        fields["peak_interval_"+key] = max(r[key] for r in logs)
    for key in ("max_abs_mean_q", "max_loss", "max_norm"):
        fields[key] = max(r[key] for r in logs) if method not in ("G0", "R0") else None
    fields["clipped"] = sum(r["clipped"] for r in logs) if method not in ("G0", "R0") else None
    return dict(method=method, trial=name, seed=SEEDS[name[-1]], gamma=GAMMAS[method] if gamma is None else gamma,
                seconds=elapsed, speed=STEPS/elapsed, updates=logs[-1]["updates"], **fields,
                max_rss_mib=max(r["rss_mib"] for r in logs), min_free_mib=min(r["available_mib"] for r in logs),
                max_vram_mib=max(r["vram_used_mib"] for r in logs),
                min_commit_free_mib=min(r["commit_free_mib"] for r in logs))


def paired(scores, groups=GROUPS):
    result = []
    for mode in MODES:
        for a, b in combinations(groups, 2):
            diff = np.array([scores[b, mode, k]-scores[a, mode, k] for k in SEEDS])
            means = diff.mean(axis=1)
            result.append(dict(mode=mode, difference=f"{b}-{a}", **dict(zip(SEEDS, means)),
                               delta=means.mean(), trial_sd=means.std(),
                               wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                               losses=int((diff < 0).sum())))
    return result


def summarize(label, data):
    return dict(summarize_cell(label, data), occupancy=mean(r["occupancy"] for r in data),
                zero_score=sum(r["food_eaten"] == 0 for r in data))


def publish(p):
    p.stage("aggregation", detail="M0 主評価・対応差・学習安定性")
    check_run()
    if read(ROOT / "evaluated.json")["episodes"] != FIXED_EPISODES:
        raise ValueError("Incomplete comparison")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    seeds = load_protocol().seeds("comparison")
    all_rows, by_trial, summary, dev, learning, training, scores = [], [], [], [], [], [], {}
    for method, names in GROUPS.items():
        for name in names:
            rows = read(ROOT / "fixed" / name / "episodes.json")
            validate_rows(rows, name, seeds)
            if method == "G0":
                original = read(PHASE52 / "fixed" / name / "episodes.json")
                if any(a["digest"] != b["digest"] for a, b in zip(rows, original, strict=True)):
                    raise ValueError("Archived baseline changed")
            all_rows.extend(rows)
            for mode in MODES:
                data = [r for r in rows if r["evaluation"] == mode]
                by_trial.append(summarize(name+"-"+mode, data))
                scores[method, mode, name[-1]] = np.array([r["food_eaten"] for r in data])
            folder = location(name) if method == "G0" else ROOT / name
            logs, history = trial_logs(folder, name, method)
            dev.extend(history)
            training.append(stability(method, name, logs))
            learning.extend(dict(method=method, trial=name, step=r["transition"],
                                 **{k: r[k] for k in SIGNALS}) for r in logs)
    for mode in MODES:
        for method in GROUPS:
            label = method+"-"+mode
            summary.append(summarize(label, [r for r in all_rows if r["method"] == label]))
    write_table(ROOT / "comparison", all_rows)
    for title, rows in (("comparison", summary), ("trials", by_trial), ("paired", paired(scores)),
                        ("development", dev), ("stability", training), ("intervals", learning)):
        write_csv(PUBLIC / (title + ".csv"), rows)
    figures(dev, scores, summary, learning)
    p.wait("比較と安定性分析完了", "再現性検証・リプレイ・Git 反映")


def series(axis, data, field, n):
    for (method, gamma), color in zip(GAMMAS.items(), COLORS):
        rows = [r for r in data if r["method"] == method]
        values = np.array([r[field] for r in rows]).reshape(5, n)
        steps = np.array([r["step"] for r in rows[:n]]) / STEPS
        if n == 100:  # first checkpoint has only one optimizer update
            steps, values = steps[1:], values[:, 1:]
        axis.fill_between(steps, values.min(0), values.max(0), color=color, alpha=.11)
        axis.plot(steps, values.mean(0), "o-" if n == 10 else "-", ms=4, color=color,
                  label=f"{method}  γ={gamma:.3f}")
    axis.set_xlabel("Transitions (millions)")


def figures(dev, scores, summary, learning):
    fig = Figure(figsize=(12, 4.7), layout="constrained")
    curve, pairs = fig.subplots(1, 2)
    style(curve, "Development · NN only (M0)")
    series(curve, dev, "score", 10)
    curve.set_ylabel("Mean food count")
    curve.set_ylim(bottom=0)
    curve.legend(frameon=False, fontsize=9)
    style(pairs, "Fixed M0 · paired training seeds")
    for key, seed in SEEDS.items():
        pairs.plot([f"{m} · {g:.3f}" for m, g in GAMMAS.items()],
                   [scores[m, "M0", key].mean() for m in GROUPS], "o-", label=str(seed))
    pairs.set_ylabel("Mean food count / 100 episodes")
    pairs.legend(frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.09))
    fig.savefig(PUBLIC / "learning.png", dpi=150)

    fig = Figure(figsize=(13, 4.2), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, field, title in zip(axes, SIGNALS, ("Mean selected Q", "TD loss · Huber", "Gradient norm · before clipping")):
        style(ax, title)
        series(ax, learning, field, 100)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(PUBLIC / "stability.png", dpi=150)

    fig = Figure(figsize=(12.5, 4.9), layout="constrained")
    bar, ends = fig.subplots(1, 2)
    style(bar, "Fixed scores · M1 and M2 use rules")
    for i, (method, color) in enumerate(zip(GROUPS, COLORS)):
        group = [r for r in summary if r["method"].startswith(method)]
        rects = bar.bar(np.arange(3)+(i-1)*.28, [r["score_mean"] for r in group], .26, color=color,
                        yerr=[r["trial_sd"] for r in group], capsize=3, label=method)
        bar.bar_label(rects, fmt="%.1f", fontsize=9, padding=4)
    bar.set(xticks=range(3), xticklabels=["M0 · NN only", "M1 · board", "M2 · tail"], ylabel="Mean food count")
    bar.set_ylim(0, bar.get_ylim()[1]*1.12)
    bar.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12))
    style(ends, "M0 outcomes · 500 episodes per method")
    bottom = np.zeros(3)
    for key, label, color in (("forced", "Trapped", "#436180"), ("avoidable", "Avoidable", "#e77b42"),
                              ("no_food", "Timeout", "#d5af3a"), ("clear_rate", "Clear", "#008672")):
        values = [r[key]*100 if key == "clear_rate" else r[key]/5 for r in summary[:3]]
        ends.bar(list(GROUPS), values, bottom=bottom, width=.62, color=color, label=label)
        bottom += values
    ends.set(ylabel="Episodes (%)", ylim=(0, 100))
    ends.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12))
    fig.savefig(PUBLIC / "comparison.png", dpi=150)
