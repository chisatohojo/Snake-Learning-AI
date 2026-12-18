"""Paired ordinary-inference comparison. No assisted action selector is used."""
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .diagnostics import BANDS, records, trace
from .failure_report import cycle_period, metrics
from .phase3 import Agent, configure, load_state, read
from .phase4 import SEEDS, location, trials
from .phase4_report import scores
from .phase42 import END, NAMES, ROOT, START, weights
from .protocol import load_protocol
from .training_report import style, write_csv

PUBLIC = Path("docs/phase4_2-results")
BLUE, GREEN = "#22618b", "#087c69"


def check_training(name):
    base = read(ROOT / "manifest.json")["sources"][name]
    episodes = base["completed"]
    position = START - base["moves"]
    logs = []
    folder = ROOT / name
    allowed = load_protocol().seeds("training")
    for step in range(START + 10000, END + 1, 10000):
        path = folder / f"step-{step}.json"
        log = read(path)
        if (log["epsilon"] != 0.05 or log["updates"] != base["updates"] + (step - START) // 4
                or log["transition"] != step or log["trial"] != name or log["seed"] != SEEDS[name[-1]]
                or not np.isfinite([log["loss"], log["gradient_norm"], log["mean_q"]]).all()):
            raise ValueError(f"Training log mismatch at {path}")
        for row in read(path.with_suffix(".episodes")):
            if episodes == base["completed"] and row["seed"] != base["episode"]:
                raise ValueError("Lost active episode")
            position += row["steps"]
            episodes += 1
            if (row["seed"] not in allowed or position != row["transition"] or episodes != row["episode"]
                    or not step - 10000 < position <= step):
                raise ValueError(f"Missing or repeated episode near {step}")
        if episodes != log["completed_episodes"]:
            raise ValueError("Inconsistent episode counter")
        logs.append(log)
    final = load_state(folder / "checkpoints" / f"step-{END}.pt")
    if position + len(final["actions"]) != END or final["updates"] != 497501:
        raise ValueError("Final episode or update mismatch")
    elapsed = sum(r["train_seconds"] for r in logs)
    return dict(trial=name, seed=SEEDS[name[-1]], new_transitions=END-START,
                total_transitions=END, updates=final["updates"], seconds=elapsed, speed=(END-START)/elapsed,
                peak_rss_mib=max(r["rss_mib"] for r in logs), peak_vram_mib=max(r["vram_used_mib"] for r in logs),
                reserved_mib=max(r["peak_reserved_mib"] for r in logs),
                min_ram_free_mib=min(r["available_mib"] for r in logs),
                min_commit_free_mib=min(r["commit_free_mib"] for r in logs))


def fixed_rows(name, step):
    if step not in (START, END):
        raise ValueError("Comparison endpoints only")
    folder = location(name) if step == START else ROOT / name
    expected = read(folder / f"comparison-{step}" / "episodes.json")
    seeds = list(load_protocol().seeds("comparison"))
    if step == START:
        actual = list(records(name, "comparison"))
    else:
        agent = Agent(weights(name, step), "cuda")
        if agent.name != name or agent.steps != END:
            raise ValueError("Not the final model")
        with agent.wrapper(agent.protocol.make_env()) as env:
            actual = [trace(agent, env, seed) for seed in seeds]
        with gzip.open(folder / "fixed-traces.jsonl.gz", "wt", encoding="utf-8", compresslevel=2) as stream:
            for item in actual:
                stream.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
    result = []
    for ref, item, seed in zip(expected, actual, seeds, strict=True):
        if ref["seed"] != seed or any(ref[k] != item[k] for k in ref.keys() & item.keys()):
            raise ValueError(f"Changed fixed trajectory at {name} {seed}")
        result.append(dict(ref, transition=step, moves=item["moves"], windows=item["windows"],
                           period=cycle_period(item)))
    return result


def learning_rows(name):
    result = []
    for step in range(100000, END+1, 100000):
        folder = location(name) if step <= START else ROOT / name
        source = folder / f"development-{step}"
        rows = read(source / "episodes.json")
        if [r["seed"] for r in rows] != list(load_protocol().seeds("development")):
            raise ValueError("Unexpected development seeds")
        value = mean(r["food_eaten"] for r in rows)
        if value != read(source / "summary.json")["score_mean"]:
            raise ValueError("Score mismatch")
        result.append(dict(trial=name, step=step, score=value, survival=mean(r["survival_steps"] for r in rows)))
    return result


def plot(dev, paired, summary, bands):
    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    style(ax, "Wide CNN · development score across five training seeds")
    curves = np.array([[r["score"] for r in dev if r["trial"] == name] for name in NAMES])
    x = np.arange(1, 21) / 10
    ax.axvspan(1, 2, color=GREEN, alpha=0.06)
    ax.axvline(1, color="#5b7281", linestyle="--", linewidth=1)
    for name, y in zip(NAMES, curves):
        ax.plot(x, y, alpha=0.6, linewidth=1.1, label=name)
    ax.plot(x, curves.mean(axis=0), color="#142f40", marker="o", linewidth=2.5, label="Mean")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.set_xlabel("Training transitions (millions)")
    ax.set_xticks(np.arange(0.2, 2.1, 0.2))
    fig.savefig(PUBLIC / "learning.png", dpi=145)

    fig = Figure(figsize=(11, 7), layout="constrained")
    (values, reach), (hits, rates) = fig.subplots(2, 2)
    style(values, "Paired mean score · 100 fixed episodes per trial")
    style(reach, "Reaching body length (%)")
    style(hits, "Self-collisions per 1,000 moves")
    style(rates, "Endings per 100 episodes")
    for i, (label, color) in enumerate((("1M", BLUE), ("2M", GREEN))):
        delta = (i - 0.5) * 0.39
        group = next(r for r in summary if r["trial"] == "all" and r["method"] == label)
        b = values.bar(np.arange(5)+delta, [r[label] for r in paired], 0.37, color=color, label=label)
        values.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
        reach.plot([30, 40, 50, 60], [group[f"reach_{n}"]*100 for n in (30, 40, 50, 60)], color=color, marker="o")
        hits.bar(np.arange(5)+delta, [r["self_collision_per_1000"] for r in bands
                                    if r["trial"] == "all" and r["method"] == label], 0.37, color=color)
        counts = [group["safe_available"], group["forced"], group["timeouts"]]
        rates.bar(np.arange(3)+delta, np.array(counts)/5, 0.37, color=color)
    values.set_xticks(range(5), list(SEEDS))
    values.set_ylim(0, values.get_ylim()[1] * 1.2)
    values.legend(loc="upper center", ncol=2, frameon=False)
    reach.set_xticks([30, 40, 50, 60])
    hits.set_xticks(range(5), BANDS)
    rates.set_xticks(range(3), ["Avoidable hit", "Forced hit", "Timeout"])
    fig.savefig(PUBLIC / "endpoints.png", dpi=145)


def publish():
    PUBLIC.mkdir(exist_ok=True, parents=True)
    dev, speed, summary, bands, episodes, paired, differences = [], [], [], [], [], [], []
    pooled = {"1M": [], "2M": []}
    for name in NAMES:
        speed.append(check_training(name))
        dev.extend(learning_rows(name))
        groups = [fixed_rows(name, step) for step in (START, END)]
        for label, rows in zip(pooled, groups, strict=True):
            pooled[label].extend(rows)
        for before, after in zip(*groups, strict=True):
            differences.append(dict(trial=name, seed=before["seed"], before=before["food_eaten"],
                                    after=after["food_eaten"], delta=after["food_eaten"] - before["food_eaten"],
                                    survival_delta=after["survival_steps"] - before["survival_steps"]))
        a, b = [mean(r["food_eaten"] for r in group) for group in groups]
        paired.append({"trial": name, "training_seed": SEEDS[name[-1]], "1M": a, "2M": b, "delta": b-a})
        print(name, a, b, flush=True)
    for label, group in pooled.items():
        for name in NAMES + ["all"]:
            rows = group if name == "all" else [r for r in group if r["policy"] == name]
            stat, bins, _ = metrics(rows, label, name)
            summary.append({**scores(label, name, rows), **stat})
            bands.extend(bins)
        for row in group:
            windows = row.pop("windows")
            row.pop("moves")
            row["avoidable"] = bool(windows[0]["safe"]) if windows else None
            episodes.append(row)
    for row in bands:
        hits = row["self_collision"] + row["wall_collision"]
        row["all_hits_per_1000"] = 1000 * hits / row["moves"] if row["moves"] else None
    write_table(ROOT / "ordinary_fixed", episodes)
    for filename, data in (("development", dev), ("performance", speed), ("summary", summary),
                           ("by_length", bands), ("paired", paired), ("paired_episodes", differences)):
        write_csv(PUBLIC / f"{filename}.csv", data)
    plot(dev, paired, summary, bands)


if __name__ == "__main__":
    with configure("cuda", 1):
        publish()
