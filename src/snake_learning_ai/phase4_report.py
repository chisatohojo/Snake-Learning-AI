"""Cross-check the experiment archives and produce Phase 4.1 tables and figures."""
from itertools import combinations
from statistics import mean, median, pstdev

import numpy as np
from matplotlib.figure import Figure

from .cnn import cnn_network
from .comparison import write_table
from .diagnostics import records, source_for
from .failure_report import COLORS, LABELS, PUBLIC, average
from .phase3 import read
from .phase4 import ARCHIVE, METHODS, ROOT, SEEDS, config_for, location, select_candidate, trials
from .protocol import load_protocol
from .training_report import style, write_csv


def performance(key, name):
    folder = location(name)
    config = config_for(key)
    logs = []
    episodes = 0
    total = 0
    allowed = load_protocol().seeds("training")
    for step in range(10_000, 1_000_001, 10_000):
        path = folder / f"step-{step:07d}.json"
        row = read(path)
        if (row["trial"] != name or row["seed"] != SEEDS[name[-1]] or row["transition"] != step
                or row["updates"] != (step - 10_000) // 4 + 1):
            raise ValueError(f"Invalid progress: {path}")
        if not np.isfinite([row["loss"], row["mean_q"], row["gradient_norm"]]).all():
            raise ValueError(f"Nonfinite training log: {path}")
        for item in read(path.with_suffix(".episodes")):
            episodes += 1
            total += item["steps"]
            if item["seed"] not in allowed or item["episode"] != episodes or item["transition"] != total:
                raise ValueError(f"Unexpected episode sequence: {path}")
        if total > step or row["completed_episodes"] != episodes:
            raise ValueError(f"Inconsistent episode count: {path}")
        logs.append(row)
    elapsed = sum(r["train_seconds"] for r in logs)
    return dict(method=key, trial=name, reused=key == "A", seed=SEEDS[name[-1]],
                parameters=sum(p.numel() for p in cnn_network(config).parameters()),
                transitions=step, updates=row["updates"], seconds=elapsed, speed=step / elapsed,
                max_rss_mib=max(r["rss_mib"] for r in logs), min_ram_free_mib=min(r["available_mib"] for r in logs),
                max_vram_mib=max(r["vram_used_mib"] for r in logs),
                torch_reserved_mib=max(r["peak_reserved_mib"] for r in logs),
                max_commit_mib=max(r["commit_mib"] for r in logs),
                min_commit_free_mib=min(r["commit_free_mib"] for r in logs))


def scores(method, trial, rows):
    values = [r["food_eaten"] for r in rows]
    return dict(method=method, trial=trial, episodes=len(rows), mean=mean(values), median=median(values),
                maximum=max(values), stddev=pstdev(values), zeroes=values.count(0),
                survival=mean(r["survival_steps"] for r in rows),
                steps_per_food=average(r["steps_per_food"] for r in rows if r["food_eaten"]),
                occupancy=mean(r["occupancy"] for r in rows), clear=mean(r["won"] for r in rows),
                self_rate=mean(r["end_reason"] == "self_collision" for r in rows),
                wall_rate=mean(r["end_reason"] == "wall_collision" for r in rows),
                timeout_rate=mean(r["end_reason"] == "no_food_limit" for r in rows),
                reach30=mean(r["length"] >= 30 for r in rows), reach40=mean(r["length"] >= 40 for r in rows))


def paired(trial_scores):
    data = []
    for a, b in combinations(METHODS, 2):
        delta = [v - u for u, v in zip(trial_scores[a], trial_scores[b], strict=True)]
        data.append(dict(difference=f"{b} - {a}", mean=mean(delta), stddev=pstdev(delta),
                         **dict(zip(SEEDS, delta, strict=True))))
    return data


def plot(development, points, speed, fixed):
    fig = Figure(figsize=(12, 8), layout="constrained")
    (curve, pairs), (dist, time) = fig.subplots(2, 2)
    style(curve, "Development score · mean and range over five trials")
    style(pairs, "Fixed mean score by paired training seed")
    style(dist, "Fixed score distribution · 500 episodes per method")
    style(time, "Training time per million transitions (minutes)")
    curve.axvspan(800, 1000, color="#cdd7da", alpha=0.4)
    curve.set_xlabel("Training transitions (thousands)")
    for i, method in enumerate(METHODS):
        color, label = COLORS[method], LABELS[method]
        y = np.array([[r["score"] for r in development if r["trial"] == n] for n in trials(method)])
        x = np.arange(100, 1001, 100)
        curve.plot(x, y.mean(axis=0), color=color, label=label, marker="o")
        curve.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=0.15)
        pairs.bar(np.arange(5) + (i-1)*0.26, points[method], width=0.25, color=color)
        values = [r["food_eaten"] for r in fixed if r["policy"] in trials(method)]
        dist.boxplot(values, positions=[i], widths=0.55, manage_ticks=False, patch_artist=True,
                     boxprops={"facecolor": color, "alpha": 0.7}, medianprops={"color": "#132b41"},
                     flierprops={"markersize": 3})
        times = [r["seconds"] / 60 for r in speed if r["method"] == method]
        bar = time.bar(i, mean(times), color=color, width=0.6)
        time.bar_label(bar, fmt="%.2f", padding=5)
    curve.legend(frameon=False, loc="best")
    pairs.set_xticks(range(5), list(SEEDS))
    for axis in (dist, time):
        axis.set_xticks(range(3), [LABELS[k] for k in METHODS])
    time.set_ylim(0, time.get_ylim()[1]*1.12)
    fig.savefig(PUBLIC / "comparison.png", dpi=150)


def publish():
    protocol = load_protocol()
    if read(ROOT / "selection.json") != select_candidate():
        raise ValueError("The frozen development choice changed")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    fixed, development, speed, summary, points = [], [], [], [], {}
    baseline = read(ARCHIVE / "fixed.json")
    for key in [f"B{i}" for i in range(6)] + list(LABELS):
        names = trials(key) if key in LABELS else [key]
        group, means = [], []
        for name in names:
            if key in METHODS:
                speed.append(performance(key, name))
                for step in range(100000, 1000001, 100000):
                    directory = location(name) / f"development-{step}"
                    records_dev = read(directory / "episodes.json")
                    if [r["seed"] for r in records_dev] != list(protocol.seeds("development")):
                        raise ValueError(f"Development split error at {directory}")
                    value = mean(r["food_eaten"] for r in records_dev)
                    if value != read(directory / "summary.json")["score_mean"]:
                        raise ValueError(f"Summary mismatch at {directory}")
                    development.append(dict(method=key, trial=name, step=step, score=value))
                rows = read(source_for(name, "comparison"))
                for row, check in zip(rows, records(name, "comparison"), strict=True):
                    if any(row[k] != check[k] for k in row.keys() & check.keys()):
                        raise ValueError(f"Fixed diagnostic mismatch: {name}")
            else:
                rows = [row for row in baseline if row["policy"] == name]
            if [r["seed"] for r in rows] != list(protocol.seeds("comparison")):
                raise ValueError(f"Fixed split error at {name}")
            result = scores(key, name, rows)
            summary.append(result)
            means.append(result["mean"])
            group.extend(rows)
        if key in LABELS:
            summary.append(scores(key, "all", group))
            points[key] = means
        fixed.extend(group)
    write_table(ROOT / "fixed", fixed)
    write_table(ROOT / "summary", summary)
    write_csv(PUBLIC / "summary.csv", summary)
    write_csv(PUBLIC / "paired.csv", paired(points))
    write_csv(PUBLIC / "development.csv", development)
    write_csv(PUBLIC / "performance.csv", speed)
    plot(development, points, speed, fixed)


if __name__ == "__main__":
    publish()
