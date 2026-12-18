"""Development-only assisted inference results, paired by trial and environment seed."""
from statistics import mean, median

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .failure_report import cycle_period
from .phase42_report import PUBLIC
from .phase43 import ASSIST, GROUPS, MODES, rows
from .protocol import load_protocol
from .training_report import style, write_csv

CHANGES = [f"from_{a}_to_{b}" for a in range(3) for b in range(3) if a != b]
COUNTS = ["changed", "raw_unsafe", "prevented", "safe_redirect", "forced", "avoidable", "fallback",
          "tail_excluded", "tail_top", "tail_only", *CHANGES]


def compact(row, group):
    return dict(group=group, trial=row["policy"], mode=row["mode"], seed=row["seed"],
                score=row["food_eaten"], survival=row["survival_steps"], steps=row["steps"],
                ending=row["end_reason"], period=cycle_period(row),
                **{key: row["counts"].get(key, 0) for key in COUNTS})


def summarize(data, group, mode, name):
    steps = sum(r["steps"] for r in data)
    counts = {key: sum(r[key] for r in data) for key in COUNTS}
    if (sum(counts[k] for k in CHANGES) != counts["changed"]
            or counts["changed"] != counts["prevented"] + counts["safe_redirect"]):
        raise ValueError("Intervention accounting mismatch")
    periods = [r["period"] for r in data if r["period"] is not None]
    return dict(group=group, mode=mode, trial=name, episodes=len(data), steps=steps,
                mean_score=mean(r["score"] for r in data), median_score=median(r["score"] for r in data),
                max_score=max(r["score"] for r in data), mean_survival=mean(r["survival"] for r in data),
                delta=mean(r["delta"] for r in data), better=sum(r["delta"] > 0 for r in data),
                same=sum(r["delta"] == 0 for r in data), worse=sum(r["delta"] < 0 for r in data),
                self_hits=sum(r["ending"] == "self_collision" for r in data),
                wall_hits=sum(r["ending"] == "wall_collision" for r in data),
                timeout=sum(r["ending"] == "no_food_limit" for r in data),
                repeats=len(periods), median_period=median(periods) if periods else None,
                intervention_episodes=sum(r["changed"] > 0 for r in data),
                changed_per_1000=1000 * counts["changed"]/steps,
                forced_per_1000=1000 * counts["forced"]/steps,
                avoidable_per_1000=1000 * counts["avoidable"]/steps, **counts)


def plot(summaries):
    fig = Figure(figsize=(11.6, 7.4), layout="constrained")
    specs = [("mean_score", "Mean score · 250 episodes per group"),
             ("changed_per_1000", "Action changes per 1,000 moves"),
             ("avoidable", "Collisions with an immediate alternative"),
             ("timeout", "Episodes reaching the 400-move timeout")]
    for ax, (metric, title) in zip(fig.subplots(2, 2).flat, specs):
        style(ax, title)
        for i, (mode, color) in enumerate(zip(MODES, ("#536d81", "#158578", "#b45325"))):
            values = [r[metric] for r in summaries if r["trial"] == "all" and r["mode"] == mode]
            bars = ax.bar(np.arange(3) + (i-1)*0.27, values, 0.255, color=color, label=mode)
            ax.bar_label(bars, fmt="%.2f" if metric in ("mean_score", "changed_per_1000") else "%d",
                         fontsize=8, padding=2)
        ax.set_xticks(range(3), list(GROUPS))
        ax.set_ylim(0, ax.get_ylim()[1]*1.24)
        ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.savefig(PUBLIC / "assistance.png", dpi=145)


def publish():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    summaries, results = [], []
    seeds = list(load_protocol().seeds("development"))
    for group, (names, _) in GROUPS.items():
        pooled = {mode: [] for mode in MODES}
        for name in names:
            baseline = {}
            for mode in MODES:
                data = [compact(r, group) for r in rows(group, name, mode)]
                if [r["seed"] for r in data] != seeds:
                    raise ValueError("Incorrect assistance split")
                for r in data:
                    if r["mode"] != mode or r["trial"] != name:
                        raise ValueError("Wrong trace")
                    if mode == "M0":
                        baseline[r["seed"]] = r
                    ref = baseline[r["seed"]]
                    r["delta"] = r["score"] - ref["score"]
                    r["survival_delta"] = r["survival"] - ref["survival"]
                    if not r["changed"] and (r["delta"] or r["survival_delta"] or r["ending"] != ref["ending"]):
                        raise ValueError("Trajectory changed without intervention")
                summaries.append(summarize(data, group, mode, name))
                pooled[mode].extend(data)
                results.extend(data)
        for mode in MODES:
            summaries.append(summarize(pooled[mode], group, mode, "all"))
    write_table(ASSIST / "episodes", results)
    write_csv(PUBLIC / "assistance.csv", summaries)
    plot(summaries)


if __name__ == "__main__":
    publish()
