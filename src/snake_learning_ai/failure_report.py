"""Per-move exposure, collision opportunities and static path diagnostics."""
import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np

from .diagnostics import BANDS, COLLISIONS, LOOKBACKS, records
from .phase4 import trials
from .protocol import load_protocol

PUBLIC = Path("docs/phase4-results")
LABELS = {"O1": "O1 · DDQN", "A": "A · CNN", "B": "B · MLP", "C": "C · Wide"}
COLORS = {"O1": "#657488", "A": "#197698", "B": "#c0562b", "C": "#208267"}


def average(values):
    data = list(values)
    return mean(data) if data else None


def cycle_period(row):
    """Repeat detector restricted to the 400 non-growing moves at the end."""
    if row["end_reason"] != "no_food_limit":
        return None
    protocol = load_protocol()
    with protocol.make_env() as env:
        env.reset(seed=row["seed"])
        game = env.unwrapped._game
        seen = {}
        start = len(row["actions"]) - protocol.config.max_steps_without_food
        for i, action in enumerate(row["actions"]):
            if i >= start:
                key = (tuple(game.snake), game.direction, game.board.tobytes())
                if key in seen:
                    return i - seen[key]
                seen[key] = i
            env.step(action)
    return None


def metrics(rows, method, label):
    failures = [r for r in rows if r["end_reason"] in COLLISIONS]
    alternatives = sum(bool(r["windows"][0]["safe"]) for r in failures)
    hits = len(failures)
    periods = [r["period"] for r in rows if r.get("period")]
    summary = dict(method=method, trial=label, episodes=len(rows), collisions=hits,
                   timeouts=sum(r["end_reason"] == "no_food_limit" for r in rows),
                   repeats=len(periods), median_period=median(periods) if periods else None,
                   safe_available=alternatives, forced=hits-alternatives,
                   safe_rate=alternatives / hits if hits else None,
                   forced_rate=(hits-alternatives) / hits if hits else None,
                   self_hits=sum(r["end_reason"] == "self_collision" for r in rows),
                   wall_hits=sum(r["end_reason"] == "wall_collision" for r in rows),
                   **{f"reach_{n}": mean(r["length"] >= n for r in rows) for n in range(10, 61, 10)})
    bands = []
    for index, band in enumerate(BANDS):
        moves = sum(r["moves"][index] for r in rows)
        item = dict(method=method, trial=label, length=band, moves=moves)
        for reason in COLLISIONS:
            count = sum(r["end_reason"] == reason and min(r["length"] // 10, 4) == index for r in failures)
            item[reason] = count
            item[reason + "_per_1000"] = count * 1000 / moves if moves else None
        bands.append(item)
    if sum(b["moves"] for b in bands) != sum(r["steps"] for r in rows):
        raise ValueError("Move count mismatch")
    windows = []
    for lag in LOOKBACKS:
        group = [s for r in failures for s in r["windows"] if s["lag"] == lag]
        paths = [s for s in group if s["food_steps"] is not None]
        pursuing = [s for s in paths if s["food_first"] == s["action"]]
        windows.append(dict(method=method, trial=label, lag=lag, n=len(group),
                            mean_free=average(s["free"] for s in group),
                            median_free=median(s["free"] for s in group) if group else None,
                            mean_safe_actions=average(len(s["safe"]) for s in group),
                            tail_rate=average(s["tail"] for s in group),
                            food_routes=len(paths), routes_with_exit=sum(s["post_food_tail"] for s in paths),
                            follows_first=len(pursuing),
                            follows_without_exit=sum(not s["post_food_tail"] for s in pursuing),
                            chosen_q=average(max(s["q"]) for s in group),
                            q_margin=average(max(s["q"]) - sorted(s["q"])[1] for s in group)))
    return summary, bands, windows


def failure_plot(path, summaries, bands, windows, methods):
    from matplotlib.figure import Figure

    from .training_report import style

    fig = Figure(figsize=(11, 7), layout="constrained")
    (risk, reach), (region, constraint) = fig.subplots(2, 2)
    style(risk, "Self-collisions per 1,000 moves")
    style(reach, "Episodes reaching each length (%)")
    style(region, "Static tail path before collision (%)")
    style(constraint, "Final decision · share of collisions (%)")
    width = 0.8 / len(methods)
    for i, key in enumerate(methods):
        color = COLORS[key]
        group = [b for b in bands if b["method"] == key and b["trial"] == "all"]
        values = [b["self_collision_per_1000"] for b in group]
        x = np.arange(len(BANDS)) + (i - (len(methods) - 1) / 2) * width
        risk.bar(x, [v if v is not None else np.nan for v in values], width=width, color=color, label=LABELS[key])
        row = next(s for s in summaries if s["method"] == key and s["trial"] == "all")
        lengths = range(10, 61, 10)
        reach.plot(lengths, [100 * row[f"reach_{n}"] for n in lengths], marker="o", color=color)
        series = [r for r in windows if r["method"] == key and r["trial"] == "all"]
        region.plot([-r["lag"] for r in series], [100 * r["tail_rate"] if r["n"] else np.nan for r in series],
                    color=color, marker="o")
        if row["collisions"]:
            percent = 100 * row["safe_rate"]
            constraint.bar(i, percent, color="#da7549", width=0.55, label="Alternative" if i == 0 else None)
            constraint.bar(i, 100-percent, bottom=percent, color="#344f68", width=0.55, label="Forced" if i == 0 else None)
            constraint.text(i, 103, f"{percent:.1f}%", ha="center", fontsize=9)
        else:
            constraint.text(i, 50, "No collision", ha="center", fontsize=9)
    constraint.set_xlim(-0.6, len(methods) - 0.4)
    constraint.set_xticks(range(len(methods)), [LABELS[k] for k in methods])
    constraint.set_ylim(0, 128)
    constraint.legend(ncol=2, loc="upper center", frameon=False)
    risk.set_xticks(range(len(BANDS)), BANDS)
    risk.set_xlabel("Length before move")
    risk.legend(frameon=False, fontsize=9)
    reach.set_xlabel("Length")
    region.set_xticks([-lag for lag in LOOKBACKS])
    region.set_xlabel("Moves before impact")
    for ax in (region, reach):
        ax.set_ylim(-3, 104)
    fig.savefig(path, dpi=150)


def publish_failures(split, methods, tag):
    from .training_report import write_csv

    PUBLIC.mkdir(parents=True, exist_ok=True)
    summaries, bands, windows = [], [], []
    for method in methods:
        merged = []
        for name in trials(method) + ["all"]:
            group = merged if name == "all" else list(records(name, split))
            if name != "all":
                for row in group:
                    row["period"] = cycle_period(row)
            summary, bins, moments = metrics(group, method, name)
            summaries.append(summary)
            bands.extend(bins)
            windows.extend(moments)
            if name != "all":
                for row in group:
                    for field in ("actions", "q", "scores"):
                        del row[field]
                merged.extend(group)
    for field, data in (("failures", summaries), ("length", bands), ("windows", windows)):
        write_csv(PUBLIC / f"{tag}-{field}.csv", data)
    failure_plot(PUBLIC / f"{tag}-failures.png", summaries, bands, windows, methods)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["initial", "all"])
    if parser.parse_args().mode == "initial":
        publish_failures("development", ["O1", "A"], "initial")
    else:
        publish_failures("development", list(LABELS), "dev")
        publish_failures("comparison", ["A", "B", "C"], "fixed")
