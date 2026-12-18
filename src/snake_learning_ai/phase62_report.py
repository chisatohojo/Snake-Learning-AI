"""Paired Phase 6.2 results. Aggregate episodes within each fixed endpoint."""
from collections import Counter
from statistics import mean, median

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .diagnostics import COLLISIONS
from .phase3 import read
from .phase4 import SEEDS, location
from .phase43 import MODES
from .phase52_analysis import FIXED_EPISODES, validate_rows
from .phase61 import ROOT as PREVIOUS
from .phase61_report import COLORS, SIGNALS, paired, stability, summarize, trial_logs
from .phase62 import DESIGN, GROUPS, PUBLIC, ROOT, STEPS, check_run
from .protocol import load_protocol
from .training_report import style, write_csv

LABELS = ("R0 · Original", "R1 · Time", "R2 · Revisit")
REWARD_FIELDS = ("game_return", "training_return")


def reward_means(episodes, method):
    game, training = [], []
    for row in episodes:
        base = row["food_eaten"] - int(row["end_reason"] in COLLISIONS)
        moves = row["survival_steps"] - row["food_eaten"]
        visits = row["o2_revisits"] if method == "R2" else 0
        rule = DESIGN["rewards"][method]
        total = base + moves * rule["move"] + visits * rule["revisit"]
        if (row.get("game_return", base) != base or not 0 <= visits <= moves
                or abs(total - row["episode_reward"]) > 1e-7):
            raise ValueError("Inconsistent reward log")
        game.append(base)
        training.append(row["episode_reward"])
    return dict(game_return=mean(game) if game else None,
                training_return=mean(training) if training else None, finished=len(game))


def ratio(n, d):
    return n/d if d else None


def outcomes(label, data):
    result = summarize(label, data)
    for key in ("zero_score", "wall_collision", "self_collision", "no_food", "avoidable", "forced"):
        result[key+"_rate"] = result[key]/len(data)
    for key in ("o2_revisits", "o2_only", "ordered_revisits", "completed_laps", "away_steps",
                "required_away", "required_then_food", "foods_with_detour"):
        result[key] = sum(r[key] for r in data)
    periods = [r["cycle_period"] for r in data if r["cycle_period"]]
    eligible = [r for r in data if r["end_reason"] != "no_food_limit"]
    efficiency = [r["steps_per_food"] for r in data if r["food_eaten"]]
    result.update(cycle_episodes=len(periods), period_median=median(periods) if periods else None,
                  o2_episodes=sum(bool(r["o2_revisits"]) for r in data),
                  o2_per_1000=result["o2_revisits"]*1000/result["steps"],
                  early_collision_rate=mean(r["end_reason"] in COLLISIONS and r["steps"] <= 100 for r in data),
                  short_collision_rate=mean(r["end_reason"] in COLLISIONS and r["length"] < 10 for r in data),
                  median_steps_per_food=median(efficiency) if efficiency else None,
                  success_after_required=ratio(result["required_then_food"], result["required_away"]),
                  required_per_1000=result["required_away"]*1000/result["steps"],
                  detour_share=ratio(result["foods_with_detour"], sum(r["food_eaten"] for r in data)),
                  survival_ex_timeout=mean(r["survival_steps"] for r in eligible) if eligible else None,
                  pooled_steps_per_food=ratio(result["steps"], sum(r["food_eaten"] for r in data)))
    return result


def by_length(label, data):
    for i, band in enumerate(("3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60+")):
        steps = sum(r[f"steps_band_{i}"] for r in data)
        count = Counter(r["end_reason"] for r in data if min(r["length"]//10, 6) == i)
        hits, walls = count["self_collision"], count["wall_collision"]
        yield dict(method=label, length=band, steps=steps, self_hits=hits, walls=walls,
                   self_per_1000=ratio(1000*hits, steps), wall_per_1000=ratio(1000*walls, steps),
                   both_per_1000=ratio(1000*(hits+walls), steps))


def publish(p):
    p.stage("aggregation", detail="報酬・対応差・循環・迂回・体長別の診断")
    check_run()
    if read(ROOT / "evaluated.json")["episodes"] != FIXED_EPISODES:
        raise ValueError("Incomplete comparison")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    seeds = load_protocol().seeds("comparison")
    fixed, trials, summary, dev, logs, training, scores = [], [], [], [], [], [], {}
    lengths, cycles, periods = [], [], []
    for method, names in GROUPS.items():
        for name in names:
            rows = read(ROOT / "fixed" / name / "episodes.json")
            validate_rows(rows, name, seeds)
            if method == "R0":
                original = read(PREVIOUS / "fixed" / name / "episodes.json")
                if any(a["digest"] != b["digest"] for a, b in zip(rows, original, strict=True)):
                    raise ValueError("Archived baseline changed")
            fixed.extend(rows)
            for mode in MODES:
                data = [r for r in rows if r["evaluation"] == mode]
                trials.append(outcomes(name+"-"+mode, data))
                scores[method, mode, name[-1]] = np.array([r["food_eaten"] for r in data])
            folder = location(name) if method == "R0" else ROOT/name
            records, history = trial_logs(folder, name, method, gamma=DESIGN["gamma"],
                                          interval=lambda rows: reward_means(rows, method))
            dev.extend(history)
            entry = stability(method, name, records, gamma=DESIGN["gamma"])
            entry["min_commit_free_mib"] = min(r.get("min_commit_free_mib", r["commit_free_mib"]) for r in records)
            training.append(entry)
            logs.extend(dict(method=method, trial=name, step=r["transition"],
                             **{k: r[k] for k in (*SIGNALS, *REWARD_FIELDS, "finished")}) for r in records)
    for mode in MODES:
        for method in GROUPS:
            label = method+"-"+mode
            data = [r for r in fixed if r["method"] == label]
            summary.append(outcomes(label, data))
            lengths.extend(by_length(label, data))
            counts = Counter(r["cycle_period"] for r in data if r["cycle_period"])
            periods.extend(dict(method=label, period=k, episodes=v) for k, v in sorted(counts.items()))
            for subset, selected in (("cycle", lambda r: r["cycle_period"]),
                                     ("no_cycle", lambda r: not r["cycle_period"]),
                                     ("o2_only", lambda r: r["o2_only"] and not r["cycle_period"])):
                sample = [r for r in data if selected(r)]
                if sample:
                    cycles.append(dict(subset=subset, **outcomes(label, sample)))
    write_table(ROOT / "comparison", fixed)
    write_table(PUBLIC / "comparison", summary)
    for title, rows in (("trials", trials), ("paired", paired(scores, GROUPS)), ("by_length", lengths),
                        ("cycles", cycles), ("periods", periods), ("development", dev),
                        ("stability", training), ("intervals", logs)):
        write_csv(PUBLIC / (title+".csv"), rows)
    figures(dev, scores, summary, logs)
    from .phase62_probe import probe
    probe()
    p.wait("集計完了", "再現性検証・リプレイと Git 反映")


def curve(ax, data, field, n):
    for method, color, label in zip(GROUPS, COLORS, LABELS):
        rows = [r for r in data if r["method"] == method]
        values = np.array([r[field] for r in rows], dtype=float).reshape(5, n)
        steps = np.array([r["step"] for r in rows[:n]])/STEPS
        if field in SIGNALS:
            steps, values = steps[1:], values[:, 1:]
        ax.fill_between(steps, np.nanmin(values, 0), np.nanmax(values, 0), color=color, alpha=.11)
        ax.plot(steps, np.nanmean(values, 0), "o-" if n == 10 else "-", ms=4, color=color, label=label)
    ax.set_xlabel("Transitions (millions)")


def figures(dev, scores, summary, logs):
    fig = Figure(figsize=(12, 4.8), layout="constrained")
    left, right = fig.subplots(1, 2)
    style(left, "Development · NN only (M0)")
    curve(left, dev, "score", 10)
    left.set_ylabel("Mean food count")
    left.legend(frameon=False, fontsize=9)
    style(right, "Fixed M0 · paired training seeds")
    for key, seed in SEEDS.items():
        right.plot(LABELS, [scores[m, "M0", key].mean() for m in GROUPS], "o-", label=str(seed))
    right.set_ylabel("Mean food count / 100 episodes")
    right.legend(frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.09))
    fig.savefig(PUBLIC / "learning.png", dpi=150)

    for name, fields, titles in [
        ("stability", SIGNALS, ("Mean selected Q", "TD loss · Huber", "Gradient norm · before clipping")),
        ("rewards", REWARD_FIELDS, ("Original game return", "Training return including penalties"))]:
        fig = Figure(figsize=(13, 4.5), layout="constrained")
        axes = fig.subplots(1, len(fields))
        for ax, field, title in zip(axes, fields, titles):
            style(ax, title)
            curve(ax, logs, field, 100)
            if name == "rewards":
                ax.set_ylabel("Mean return per completed episode")
        axes[0].legend(frameon=False, fontsize=8)
        fig.savefig(PUBLIC / (name+".png"), dpi=150)

    fig = Figure(figsize=(12.5, 4.8), layout="constrained")
    bar, reach = fig.subplots(1, 2)
    style(bar, "Fixed scores · 500 episodes per condition")
    style(reach, "M0 · fraction reaching each length")
    for i, (method, color, label) in enumerate(zip(GROUPS, COLORS, LABELS)):
        group = summary[i::3]
        rects = bar.bar(np.arange(3)+(i-1)*.28, [r["score_mean"] for r in group], .26, color=color,
                        yerr=[r["trial_sd"] for r in group], capsize=3, label=label)
        bar.bar_label(rects, fmt="%.1f", fontsize=9, padding=4)
        lengths = [30, 40, 50, 60]
        reach.plot(lengths, [group[0][f"reach_{n}"]*100 for n in lengths], "o-", color=color, label=label)
    bar.set(xticks=range(3), xticklabels=["M0 · NN only", "M1 · board", "M2 · tail"], ylabel="Mean food count")
    bar.set_ylim(0, bar.get_ylim()[1]*1.12)
    reach.set(xticks=lengths, ylabel="Episodes (%)", xlabel="Length")
    reach.legend(frameon=False)
    fig.savefig(PUBLIC / "comparison.png", dpi=150)

    fig = Figure(figsize=(13, 4.4), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, key, title in zip(axes, ("cycle_episodes", "o2_per_1000", "steps_per_food"),
                              ("Spatial cycles / 500 episodes", "O2 revisits / 1,000 steps", "Mean steps per food")):
        style(ax, title)
        for i, (label, color) in enumerate(zip(LABELS, COLORS)):
            bars = ax.bar(np.arange(3)+(i-1)*.28, [r[key] for r in summary[i::3]], .26, color=color, label=label)
            ax.bar_label(bars, fmt="%d" if key == "cycle_episodes" else "%.1f", fontsize=8, padding=3)
        ax.set(xticks=range(3), xticklabels=MODES, ylim=(0, ax.get_ylim()[1]*1.12))
    axes[1].legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.1))
    fig.savefig(PUBLIC / "cycles.png", dpi=150)
