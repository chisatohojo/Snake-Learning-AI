"""Validate and summarize the paired O1 and O2 trials."""

import argparse
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
from matplotlib.figure import Figure

from .cnn import experiment
from .comparison import write_table
from .dqn import settings
from .phase3 import Agent, configure, model_steps, new_trials, read
from .protocol import load_protocol
from .training_report import checked_replay, style, write_csv

METHODS = {"DDQN": ("O1 · MLP", "#21678c"), "CNN": ("O2 · CNN", "#b84e24")}
REASONS = {
    "self_collision": ("Self", "#bd4d3a"),
    "wall_collision": ("Wall", "#476b8b"),
    "no_food_limit": ("Timeout", "#d79e36"),
    "board_filled": ("Clear", "#168065"),
}


def collect_speed(source, name):
    config = settings()
    logs = []
    episodes = []
    for step in range(config["checkpoint_interval"], config["steps"] + 1, config["checkpoint_interval"]):
        path = source / f"step-{step:07d}.json"
        row = read(path)
        if row["trial"] != name or row["transition"] != step or row["seed"] != experiment()["seeds"][name[-1]]:
            raise ValueError(f"Unexpected learning record at {path}")
        logs.append(row)
        episodes.extend(read(path.with_suffix(".episodes")))
        if row["completed_episodes"] != len(episodes):
            raise ValueError(f"Episode count mismatch at {step}")
    training = load_protocol().seeds("training")
    total = 0
    for index, episode in enumerate(episodes, 1):
        total += episode["steps"]
        if episode["episode"] != index or episode["transition"] != total or episode["seed"] not in training:
            raise ValueError(f"Missing or invalid episode in {source}")
    if name in new_trials():
        write_table(source / "training", logs)
        write_table(source / "episodes", episodes)
    elapsed = sum(row["train_seconds"] for row in logs)
    return dict(trial=name, reused=name in experiment()["reuse"], transitions=logs[-1]["transition"],
                updates=logs[-1]["updates"], episodes=len(episodes), seconds=elapsed,
                transitions_per_second=logs[-1]["transition"] / elapsed,
                max_rss_mib=max(row["rss_mib"] for row in logs),
                min_available_mib=min(row["available_mib"] for row in logs),
                min_commit_free_mib=min(row["commit_free_mib"] for row in logs),
                max_reserved_vram_mib=max(row.get("peak_reserved_mib", 0) for row in logs))


def group_metrics(summaries):
    by_name = {item["policy"]: item for item in summaries}
    rows = []
    labels = experiment()["seeds"]
    metrics = ["score_mean", "score_median", "score_max", "survival_steps_mean", "steps_per_food_mean",
               "occupancy_mean", "clear_rate", *[f"{reason}_rate" for reason in REASONS]]
    for field in metrics:
        pairs = {}
        for method in METHODS:
            pairs[method] = [by_name[f"{method}-{label}"][field] for label in labels]
        if any(None in values for values in pairs.values()):
            continue
        pairs["CNN-DDQN minus O1-DDQN"] = [b - a for a, b in zip(pairs["DDQN"], pairs["CNN"], strict=True)]
        for name, values in pairs.items():
            rows.append(dict(metric=field, method=name, mean=mean(values), stddev=pstdev(values),
                             **dict(zip(labels, values))))
    return rows


def plot_results(output, episodes, summaries, dev, speed):
    fig = Figure(figsize=(12, 8), layout="constrained")
    (distribution, paired), (reasons, learning) = fig.subplots(2, 2)
    style(distribution, "Score distribution · 100 fixed episodes per trial")
    style(paired, "Mean scores by paired training seed")
    style(reasons, "Episode endings (%)")
    style(learning, "Development score · mean and range of five trials")
    labels = list(experiment()["seeds"])
    names = [f"{method}-{label}" for method in METHODS for label in labels]
    indexed = {row["policy"]: row for row in summaries}
    colors = [METHODS[name.split("-")[0]][1] for name in names]
    positions = np.arange(len(names))
    for pos, name, color in zip(positions, names, colors, strict=True):
        scores = [row["food_eaten"] for row in episodes if row["policy"] == name]
        distribution.boxplot(scores, positions=[pos], widths=0.62, manage_ticks=False, patch_artist=True,
                             boxprops={"facecolor": color, "alpha": 0.6}, medianprops={"color": "#142733"},
                             flierprops={"markersize": 3})
    ends = np.zeros(len(names))
    for key, (label, color) in REASONS.items():
        counts = [indexed[name][key] for name in names]
        reasons.bar(positions, counts, bottom=ends, label=label, color=color, width=0.7)
        ends += counts
    reasons.set_ylim(0, 118)
    reasons.legend(frameon=False, loc="upper center", ncol=4, fontsize=9)
    for axis in (distribution, reasons):
        axis.set_xticks(positions, [f"{name[-1]}\n{'O1' if name.startswith('DDQN') else 'O2'}" for name in names])
    for index, (method, (label, color)) in enumerate(METHODS.items()):
        scores = [indexed[f"{method}-{letter}"]["score_mean"] for letter in labels]
        bars = paired.bar(np.arange(5) + (index - 0.5) * 0.4, scores, width=0.39, label=label, color=color)
        paired.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        series = [[item for item in dev if item["policy"] == f"{method}-{letter}"] for letter in labels]
        x = [item["transition"] / 1000 for item in series[0]]
        y = np.array([[item["score_mean"] for item in trial] for trial in series])
        learning.plot(x, y.mean(axis=0), marker="o", markersize=4, color=color, label=label)
        learning.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=0.13)
    paired.set_xticks(range(5), labels)
    paired.set_ylim(0, paired.get_ylim()[1] * 1.18)
    paired.legend(frameon=False, loc="upper center", ncol=2)
    learning.set_xlabel("Training transitions (thousands)")
    learning.set_ylim(bottom=0)
    learning.legend(frameon=False)
    fig.savefig(output / "comparison.png", dpi=150)

    fig = Figure(figsize=(11, 4.6), layout="constrained")
    for axis, field, title in zip(fig.subplots(1, 2), ("transitions_per_second", "max_rss_mib"),
                                  ("Training transitions per second", "Peak sampled process RSS (MiB)")):
        style(axis, title)
        values = [row[field] for row in speed]
        bars = axis.bar(positions, values, color=colors)
        axis.set_xticks(positions, [f"{name[-1]}\n{'O1' if name.startswith('DDQN') else 'O2'}" for name in names])
        axis.bar_label(bars, fmt="%.0f", fontsize=8, padding=3)
        axis.set_ylim(0, max(values) * 1.16)
    fig.savefig(output / "resources.png", dpi=150)


@torch.inference_mode()
def verify_by_length(root, output, rows):
    """Repeat fixed trajectories, counting moves at the length before each action."""
    device = read(root / "training.json")["cnn_device"]
    results = []
    with configure(device, 1):
        for method in METHODS:
            target = device if method == "CNN" else "cpu"
            torch.use_deterministic_algorithms(target == "cuda")
            counts = np.zeros((5, 2), dtype=np.int64)
            for label in experiment()["seeds"]:
                name = f"{method}-{label}"
                path = root / name / "models" / f"model-{settings()['steps']:07d}.pt"
                agent = Agent(path, target)
                with agent.wrapper(agent.protocol.make_env()) as env:
                    for row in rows:
                        if row["policy"] != name:
                            continue
                        obs, info = env.reset(seed=row["seed"])
                        reward_sum = 0
                        while True:
                            index = min(info["length"] // 10, 4)
                            obs, reward, done, truncated, info = env.step(agent.greedy(obs))
                            reward_sum += reward
                            counts[index, 0] += 1
                            if done or truncated:
                                counts[index, 1] += int(info["end_reason"] == "self_collision")
                                break
                        keys = ("food_eaten", "steps", "survival_steps", "end_reason", "won")
                        if reward_sum != row["reward_total"] or any(info[k] != row[k] for k in keys):
                            raise ValueError(f"Fixed result mismatch for {name}, seed {row['seed']}")
                print(name, "verified", flush=True)
            for band, (moves, hits) in zip(("3-9", "10-19", "20-29", "30-39", "40+"), counts.tolist()):
                results.append(dict(method=method, length=band, moves=moves, self_collisions=hits,
                                    per_1000_moves=1000 * hits / moves if moves else None))
    write_csv(output / "by-length.csv", results)


def publish(root, phase2, output):
    protocol = load_protocol()
    output.mkdir(exist_ok=True, parents=True)
    base = root / "baselines"
    if read(base / "run.json")["protocol"] != protocol.settings:
        raise ValueError("Incompatible baseline run")
    summaries = read(base / "summary.json")
    rows = read(base / "episodes.json")
    speed, dev, recordings = [], [], []
    final = settings()["steps"]
    for method in METHODS:
        for label in experiment()["seeds"]:
            name = f"{method}-{label}"
            folder = root / name
            source = phase2 / name if name in experiment()["reuse"] else folder
            speed.append(collect_speed(source, name))
            for step in model_steps():
                single = step in experiment()["extra_models"]
                directory = (folder if single else source) / f"development-{step}"
                group = read(directory / "episodes.json")
                seeds = protocol.seeds("development")
                if [row["seed"] for row in group] != list(seeds[:1] if single else seeds):
                    raise ValueError(f"Unexpected seeds in {directory}")
                recordings.append(checked_replay(output, name, directory, group, protocol))
                if not single:
                    summary = read(directory / "summary.json")
                    dev.append(dict(policy=name, transition=step, score_mean=summary["score_mean"],
                                    self_collision=summary["self_collision"],
                                    survival_steps_mean=summary["survival_steps_mean"]))
            directory = folder / f"comparison-{final}"
            group = read(directory / "episodes.json")
            summary = read(directory / "summary.json")
            if summary["transition"] != final or summary["policy"] != name:
                raise ValueError(f"Wrong final model in {directory}")
            recordings.append(checked_replay(output, name, directory, group, protocol))
            rows.extend(group)
            summaries.append({key: summary[key] for key in summaries[0]})
    for row in summaries:
        if [item["seed"] for item in rows if item["policy"] == row["policy"]] != list(protocol.seeds("comparison")):
            raise ValueError(f'Fixed seed mismatch for {row["policy"]}')
        for reason in REASONS:
            row[f"{reason}_rate"] = row[reason] / row["episodes"]
    write_table(root / "summary", summaries)
    write_table(root / "fixed", rows)
    write_csv(output / "fixed.csv", rows)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired.csv", group_metrics(summaries))
    write_csv(output / "performance.csv", speed)
    write_csv(output / "development.csv", dev)
    write_csv(output / "replays.csv", recordings)
    plot_results(output, rows, summaries, dev, speed)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3"))
    parser.add_argument("--phase2", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--output", type=Path, default=Path("docs/phase3-results"))
    parser.add_argument("--verify-models", action="store_true", help="Repeat fixed runs for length statistics")
    args = parser.parse_args()
    rows = publish(args.root, args.phase2, args.output)
    if args.verify_models:
        verify_by_length(args.root, args.output, rows)
