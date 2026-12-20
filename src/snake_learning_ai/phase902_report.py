"""Streaming summaries of one forced move followed by the unchanged greedy policy."""
from collections import Counter, defaultdict

from matplotlib.figure import Figure
import numpy as np

from .comparison import write_table
from .diagnostics import COLLISIONS
from .phase3 import read
from .phase901 import START, END, LAGS, HORIZONS, PUBLIC
from .phase902 import BRANCH, stream, survived
from .training_report import style, write_csv

TIMES = START, END
LENGTHS = (3, 30, 40, 50, 60, 70)
COLORS = ("#19698e", "#bc491f")


def longer(branch, lag, extra):
    return survived(branch["steps"], branch["end"], lag+extra)


def point_metrics(point):
    lag = point["lag"]
    branches = point["branches"]
    actual = branches[point["raw"]]
    alt = [r for r in branches if not r["actual"]]
    best_gain = max(r["gain"] for r in alt)
    spatial = point["spatial"]
    if not actual["actual"] or actual["rank"] != 1 or actual["survival"] != lag:
        raise ValueError("Branch baseline mismatch")
    return dict(n=1, no_safe=point["safe"] == 0, safe=point["safe"], free=spatial["free"],
                tail=spatial["tail"], food=spatial["food"], split=spatial["split"],
                escape=any(r["beyond"] for r in alt),
                plus10=any(longer(r, lag, 10) for r in alt),
                plus50=any(longer(r, lag, 50) for r in alt),
                extra_food=best_gain > 0, best_gain=best_gain,
                avg_gain=sum(r["gain"] for r in alt)/2,
                avoid_hit=actual["immediate"] and point["safe"] > 0,
                high_q=actual["q"] >= 5,
                high_q_avoidable=actual["q"] >= 5 and actual["immediate"] and point["safe"] > 0,
                high_q_danger10=actual["q"] >= 5 and lag < 10 and any(r["alive_10"] for r in alt),
                danger10=lag < 10 and any(r["alive_10"] for r in alt),
                win=any(r["won"] for r in alt))


def branch_metrics(r):
    return dict(n=1, immediate=r["immediate"], won=r["won"], timeout=r["end"] == "no_food_limit",
                collision=r["end"] in COLLISIONS, cap=r["censored"], food=r["food"], delta=r["delta"],
                loop=r["repeat"] is not None, q=r["q"], survival=r["survival"],
                **{f"alive_{h}": r[f"alive_{h}"] for h in HORIZONS})


def nearest(points, key):
    return min((k for k, row in points.items() if row[key]), default=None)


def tabulate(data, fields):
    for key, counts in sorted(data.items()):
        n = counts["n"]
        # Counter copies booleans unchanged for the first member of a group.
        totals = {k: int(v) if isinstance(v, bool) else v for k, v in counts.items()}
        yield dict(**dict(zip(fields, key, strict=True)), **totals,
                   **{f"{k}_mean": v/n for k, v in counts.items() if k != "n"})


def summarize(episodes):
    by_lag, length, trial, rank, qbin, outcome = (defaultdict(Counter) for _ in range(6))
    successors = defaultdict(Counter)
    events = []
    for episode in episodes:
        step, name = episode["step"], episode["name"]
        metrics = {}
        for point in episode["points"]:
            k = point["lag"]
            row = metrics[k] = point_metrics(point)
            low = max(n for n in LENGTHS if n <= point["length"])
            by_lag[step, k].update(row)
            length[step, k, low].update(row)
            trial[step, name, k].update(row)
            for r in point["branches"]:
                values = branch_metrics(r)
                rank[step, r["rank"]].update(values)
                qbin[step, int(np.floor(r["q"]*2))/2].update(values)
                outcome[step, k, r["rank"]].update(values)
                if r["after"] is not None:
                    s = r["after"]
                    successors[step, k, r["rank"]].update(dict(
                        n=1, free=s["free"], split=s["split"], tail=s["tail"],
                        food_known=s["food"] is not None, food=bool(s["food"]),
                        trapped=r["trapped"], beyond=r["beyond"], plus10=longer(r, k, 10)))
        hit = episode["end"] in COLLISIONS
        if hit != (0 in metrics):
            raise ValueError("Missing collision decision")
        events.append(dict(step=step, name=name, seed=episode["seed"], end=episode["end"],
                           length=episode["length"], points=len(metrics), hit=hit,
                           forced=metrics[0]["no_safe"] if hit else None,
                           **{key: nearest(metrics, key)
                              for key in ("escape", "plus10", "plus50", "extra_food", "win")}))
    groups = []
    for step in TIMES:
        all_rows = [r for r in events if r["step"] == step]
        collisions = [r for r in all_rows if r["hit"]]
        for group, rows in (("all", collisions), ("forced", [r for r in collisions if r["forced"]]),
                            ("avoidable", [r for r in collisions if not r["forced"]])):
            groups.append(dict(step=step, group=group, episodes=len(all_rows), collisions=len(rows),
                               inspected=sum(r["points"] for r in rows),
                               **{key: sum(r[key] is not None for r in rows)
                                  for key in ("escape", "plus10", "plus50", "extra_food", "win")},
                               **{f"nearest_{k}": sum(r["escape"] == k for r in rows) for k in LAGS}))
    return dict(decisions=list(tabulate(by_lag, ("step", "lag"))),
                decision_length=list(tabulate(length, ("step", "lag", "lower"))),
                decision_trial=list(tabulate(trial, ("step", "name", "lag"))),
                successors=list(tabulate(successors, ("step", "lag", "rank"))),
                ranks=list(tabulate(rank, ("step", "rank"))),
                rank_lag=list(tabulate(outcome, ("step", "lag", "rank"))),
                q_bins=list(tabulate(qbin, ("step", "q_lower"))), nearest=events, alternatives=groups)


def plots(data):
    fig = Figure(figsize=(13, 10), layout="constrained")
    axes = fig.subplots(3, 2).ravel()
    for ax, key, title in zip(axes, ("escape", "plus10", "plus50", "free", "tail", "best_gain"),
                              ("Outlive original impact", "Survive +10 steps", "Survive +50 steps",
                               "Reachable cells · before action", "Static path to tail",
                               "Extra food · best of two alternatives minus actual")):
        style(ax, title)
        for step, color in zip(TIMES, COLORS):
            rows = [r for r in data["decisions"] if r["step"] == step]
            ax.plot(range(len(rows)), [r[key+"_mean"] for r in rows], "o-", label=f"{step//10**6}M", color=color)
        ax.set(xticks=range(len(LAGS)), xticklabels=LAGS, xlabel="Steps before fatal decision")
        ax.invert_xaxis()
        if key not in ("free", "best_gain"):
            ax.set_ylim(-.02, 1.02)
    axes[0].legend()
    fig.savefig(PUBLIC/"branches.png", dpi=150)

    fig = Figure(figsize=(13, 8), layout="constrained")
    a, b, c, d = fig.subplots(2, 2).ravel()
    style(a, "Active after 100 steps · all branches by Q bin")
    style(b, "Active by Q rank · collision-conditioned sample")
    style(c, "Length at impact · at least one safe alternative")
    style(d, "Length 5 decisions earlier · survive +10")
    for i, (step, color) in enumerate(zip(TIMES, COLORS)):
        label = f"{step//10**6}M"
        bins = [r for r in data["q_bins"] if r["step"] == step]
        a.scatter([r["q_lower"]+.25 for r in bins], [r["alive_100_mean"] for r in bins],
                  s=[8+r["n"]*.08 for r in bins], color=color, alpha=.6, label=label)
        for r in data["ranks"]:
            if r["step"] == step:
                b.plot(HORIZONS, [r[f"alive_{h}_mean"] for h in HORIZONS], color=color,
                       ls=("-", "--", ":")[r["rank"]-1], marker=".", label=f"{label} #{r['rank']}")
        for ax, k, key in ((c, 0, "avoid_hit"), (d, 5, "plus10")):
            for r in data["decision_length"]:
                if r["step"] == step and r["lag"] == k:
                    x = LENGTHS.index(r["lower"])+.4*(i-.5)
                    y = r[key+"_mean"]
                    ax.bar(x, y, color=color, width=.38)
                    ax.text(x, y+.015, str(r["n"]), ha="center", fontsize=8, color=color)
            ax.set(xticks=range(len(LENGTHS)), xticklabels=("3–29", "30–39", "40–49", "50–59", "60–69", "70+"),
                   ylim=(0, 1.12), xlabel="Length at decision · labels show sample size")
    a.set_xlabel("Q bin midpoint · width 0.5 · dot area increases with count")
    b.set_xlabel("Steps since forced action")
    a.legend()
    b.legend(ncol=2)
    fig.savefig(PUBLIC/"decisions.png", dpi=150)


def publish(p):
    p.stage("aggregation", detail="9.0.2 衝突直前から30手前までの分岐と延命・得点差を集計")
    data = summarize(stream())
    counts = read(BRANCH/"summary.json")
    if (counts["episodes"] != len(data["nearest"]) or counts["episodes"] != 1000
            or counts["points"] != sum(r["n"] for r in data["decisions"])
            or counts["branches"] != sum(r["n"] for r in data["ranks"])
            or counts["collisions"] != sum(r["hit"] for r in data["nearest"])):
        raise ValueError("Missing decisions")
    for key, rows in data.items():
        if key in ("alternatives", "decisions"):
            write_table(PUBLIC/key, rows)
        else:
            write_csv(PUBLIC/f"{key}.csv", rows)
    plots(data)
    p.wait("分岐の集計完了", "リプレイ生成・テストへ")
