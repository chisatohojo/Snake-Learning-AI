"""Validate the six completed trials and publish compact Phase 2 results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .dqn import settings
from .protocol import load_protocol
from .replay import Replay

COLORS = {"DQN": "#156787", "DDQN": "#c35122"}
INK = "#172f42"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def checked_replay(output, name, source, rows, protocol):
    replay = Replay.load(source / "replay.json")
    row = next(row for row in rows if row["seed"] == replay.seed)
    with protocol.make_env() as env:
        (_, info), steps = replay.play(env)
        for _, _, _, _, info in steps:
            pass
    fields = ("food_eaten", "length", "steps", "survival_steps", "end_reason", "won")
    if not info["end_reason"] or any(info[key] != row[key] for key in fields):
        raise ValueError(f"Replay mismatch for {source}")
    path = output / "replays" / f"{name}-{source.name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(read(source / "replay.json"), separators=(",", ":")) + "\n", encoding="utf-8")
    return dict(trial=name, stage=source.name, seed=replay.seed, score=info["food_eaten"],
                steps=info["steps"], file=path.relative_to(output).as_posix())


def collect_trial(root, output, name, config, protocol):
    folder = root / name
    logs = []
    completed = []
    elapsed = 0
    interval = config["checkpoint_interval"]
    for step in range(interval, config["steps"] + 1, interval):
        path = folder / f"step-{step:07d}.json"
        log = read(path)
        if log["transition"] != step or not path.with_suffix(".pt").is_file():
            raise ValueError(f"Missing training state at {path}")
        elapsed += log["train_seconds"]
        completed.extend(read(path.with_suffix(".episodes")))
        if log["completed_episodes"] != len(completed):
            raise ValueError(f"Episode count mismatch at {path}")
        logs.append(dict(log, elapsed_training_seconds=elapsed))
    total = 0
    for i, item in enumerate(completed, 1):
        total += item["steps"]
        if item["transition"] != total or item["episode"] != i or item["seed"] not in protocol.seeds("training"):
            raise ValueError(f"Invalid training episode {i} for {name}")
    write_table(folder / "training", logs)
    write_table(folder / "episodes", completed)

    development = []
    replays = []
    for step in range(config["development_interval"], config["steps"] + 1, config["development_interval"]):
        source = folder / f"development-{step}"
        summary = read(source / "summary.json")
        rows = read(source / "episodes.json")
        if [item["seed"] for item in rows] != list(protocol.seeds("development")):
            raise ValueError(f"Incorrect development seeds at {source}")
        development.append(summary)
        if step in (config["development_interval"], config["steps"] // 2, config["steps"]):
            replays.append(checked_replay(output, name, source, rows, protocol))

    source = folder / f'comparison-{config["steps"]}'
    rows = read(source / "episodes.json")
    if [item["seed"] for item in rows] != list(protocol.seeds("comparison")):
        raise ValueError(f"Incorrect comparison seeds at {source}")
    replays.append(checked_replay(output, name, source, rows, protocol))
    summary = read(source / "summary.json")
    performance = dict(trial=name, train_seconds=elapsed, transitions_per_second=config["steps"] / elapsed,
                       evaluation_seconds=sum(row["evaluation_seconds"] for row in development + [summary]),
                       completed_episodes=len(completed), updates=logs[-1]["updates"],
                       peak_rss_mib=max(row["rss_mib"] for row in logs))
    return logs, development, summary, rows, replays, performance


def style(axis, title):
    axis.set_title(title, loc="left", color=INK, fontweight="bold", pad=10)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#bbced4")
    axis.tick_params(length=0, labelcolor=INK, pad=6)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e1eaed")


def learning_figure(output, development, logs, config):
    fig = Figure(figsize=(11, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
    score = fig.add_subplot(grid[0, :])
    loss = fig.add_subplot(grid[1, 0])
    values = fig.add_subplot(grid[1, 1])
    style(score, "Mean score on 50 development seeds  /  line = three-trial mean, band = range")
    style(loss, "Huber loss per update")
    style(values, "Mean Q for sampled actions")
    for algorithm, color in COLORS.items():
        for axis, data, key in ((score, development, "score_mean"), (loss, logs, "loss"), (values, logs, "mean_q")):
            trials = [[row for row in data if row.get("trial", row.get("policy")) == f"{algorithm}-{label}"]
                      for label in config["seeds"]]
            x = [row["transition"] / 1000 for row in trials[0]]
            y = np.array([[row[key] for row in trial] for trial in trials])
            axis.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=0.13)
            axis.plot(x, y.mean(axis=0), label=algorithm, color=color, linewidth=2,
                      marker="o" if axis is score else None, markersize=4)
            axis.set_xlabel("Training transitions (thousands)", color=INK)
    score.legend(frameon=False, ncol=2)
    score.set_ylim(bottom=0)
    fig.savefig(output / "learning.png", dpi=155)


def comparison_figure(output, summaries, config):
    fig = Figure(figsize=(11, 5.4), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1.3, 1])
    style(left, "Mean food collected  /  100 fixed seeds")
    style(right, "Paired training seeds  /  mean score")
    names = [row["policy"] for row in summaries]
    scores = [float(row["score_mean"]) for row in summaries]
    labels = [f'{row["policy"]}  {row["name"]}' if row["policy"].startswith("B") else row["policy"]
              for row in summaries]
    bars = left.barh(labels, scores, color=[COLORS.get(name.split("-")[0], "#849ca9") for name in names])
    left.bar_label(bars, fmt="%.2f", padding=4, color=INK, fontsize=9)
    left.set_xlim(0, max(scores) * 1.2)
    left.invert_yaxis()
    left.grid(False)
    paired_scores = []
    for label, seed in config["seeds"].items():
        pair = [scores[names.index(f"{algorithm}-{label}")] for algorithm in COLORS]
        paired_scores.extend(pair)
        right.plot(list(COLORS), pair, marker="o", label=f"{label}  ·  {seed}", linewidth=2)
        for index, value in enumerate(pair):
            right.annotate(f"{value:.2f}", (index, value), xytext=(-9 if index == 0 else 9, 0),
                           textcoords="offset points", ha="right" if index == 0 else "left", va="center", color=INK)
    right.set_xlim(-0.3, 1.3)
    right.legend(frameon=False, ncol=3, loc="lower center", fontsize=9)
    right.set_ylim(min(paired_scores) - 1.5, max(paired_scores) + 0.8)
    fig.savefig(output / "comparison.png", dpi=155)


def aggregate(summaries, config):
    rows = []
    for metric in ("score_mean", "length_mean", "occupancy_mean", "clear_rate", "survival_steps_mean",
                   "steps_per_food_mean", "reward_mean", "end_to_end_steps_per_second"):
        scores = {row["policy"]: row[metric] for row in summaries}
        pairs = [(scores[f"DQN-{label}"], scores[f"DDQN-{label}"]) for label in config["seeds"]]
        if any(a is None or b is None for a, b in pairs):
            continue
        for label, values in (("DQN", [a for a, _ in pairs]), ("DDQN", [b for _, b in pairs]),
                              ("DDQN-DQN", [b - a for a, b in pairs])):
            rows.append(dict(metric=metric, method=label, mean=mean(values), stddev=pstdev(values),
                             **dict(zip(config["seeds"], values))))
    return rows


def publish(root, output, baseline):
    config = settings()
    protocol = load_protocol()
    if read(root / "training.json")["config"] != config:
        raise ValueError("Run configuration differs from training-v1.json")
    output.mkdir(parents=True, exist_ok=True)
    baseline_run = read(baseline / "run.json")
    if baseline_run["protocol"] != protocol.settings or baseline_run["seeds"] != list(protocol.seeds("comparison")):
        raise ValueError("Baseline protocol or evaluation seeds differ")
    baselines = read(baseline / "summary.json")
    if [row["policy"] for row in baselines] != protocol.settings["baseline_ids"]:
        raise ValueError("Expected the Phase 1 baseline summary")
    logs, development, summaries, replays, performance = [], [], [], [], []
    episodes = read(baseline / "episodes.json")
    for row in baselines:
        if [item["seed"] for item in episodes if item["policy"] == row["policy"]] != baseline_run["seeds"]:
            raise ValueError("Missing baseline seeds")
    for algorithm in COLORS:
        for label in config["seeds"]:
            name = f"{algorithm}-{label}"
            blocks, dev, summary, rows, recordings, speed = collect_trial(root, output, name, config, protocol)
            logs.extend(blocks)
            development.extend(dev)
            summary["reward_mean"] = mean(item["reward_total"] for item in rows)
            summaries.append(summary)
            episodes.extend(rows)
            replays.extend(recordings)
            performance.append(speed)
    write_table(root / "fixed", episodes)
    combined = baselines + [{k: row[k] for k in baselines[0]} for row in summaries]
    write_table(root / "summary", combined)
    write_csv(output / "fixed.csv", episodes)
    write_csv(output / "summary.csv", combined)
    write_csv(output / "paired.csv", aggregate(summaries, config))
    write_csv(output / "performance.csv", performance)
    write_csv(output / "development.csv", development)
    write_csv(output / "replays.csv", replays)
    learning_figure(output, development, logs, config)
    comparison_figure(output, baselines + summaries, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--output", type=Path, default=Path("docs/phase2-results"))
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    publish(args.root, args.output, args.baseline or args.root / "baselines")
