"""Budget-aligned NEAT, GA and historical method summaries."""
import json
from itertools import groupby
from statistics import mean

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .evolution import ranking_key
from .phase3 import load_state, read
from .phase52_analysis import validate_rows
from .phase62_report import outcomes, by_length
from .phase70_report import references, overview, dev_control
from .phase71 import ga, ROOT, PUBLIC, TRIALS
from .training_report import style, write_csv


def validate(history, final):
    if sum(g["cost"] for g in history)+final["incomplete_steps"] != ga.BUDGET:
        raise ValueError("Missing transitions")
    steps = 0
    for i, g in enumerate(history, 1):
        steps += g["cost"]
        rows = g["rows"]
        if (len(rows) != 32 or i != g["generation"] or steps != g["steps"]
                or len(set(g["seeds"])) != 4 or not all(0 <= s < 1000000 for s in g["seeds"])
                or any(len(r["scores"]) != 4 or mean(r["scores"]) != r["fitness"] for r in rows)
                or min(rows, key=ranking_key)["id"] != g["id"]):
            raise ValueError("Invalid completed generation")
    for step, item in zip(ga.DEV, final["development"], strict=True):
        last = next(g for g in reversed(history) if g["steps"] <= step)
        if (item["budget"], item["steps"], item["generation"], item["id"], item["episodes"]) != (
                step, last["steps"], last["generation"], last["id"], 50):
            raise ValueError("Wrong comparison generation")


def runs(name, history, final, usage):
    zero = sum(g["fitness"] == 0 for g in history)
    low = [list(seq) for low, seq in groupby(history, lambda g: g["fitness"] < ga.GA["low_fitness"]) if low]
    return dict(trial=name, generations=len(history), first_food=final["first_food"],
                zero=zero, zero_fraction=zero/len(history), unranked=final["incomplete_steps"],
                fitness_max=max(g["fitness"] for g in history), longest_low=max(map(len, low), default=0),
                longest_low_steps=max((sum(g["cost"] for g in seq) for seq in low), default=0),
                disagreement=mean(g["disagreement"] for g in history), total_steps=final["steps"],
                seconds=usage[-1]["seconds"], speed=usage[-1]["speed"],
                min_commit=min(r["min_commit_mib"] for r in usage), max_rss=max(r["rss_mib"] for r in usage))


def publish(p):
    p.stage("aggregation", detail="世代別・種別の検証と GA・DDQN 対応比較")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    summary, controls = references()
    fixed, dev, gens, lineage, trials, pairs = [], [], [], [], [], []
    species, profiles, archive, selected = [], [], [], []
    if read(ga.ROOT/"verified.json")["episodes"] != 3000:
        raise ValueError("GA verification missing")
    for name in TRIALS:
        key = name[-1]
        old = "GA-"+key
        history = read(ROOT/name/"history.json")
        past = read(ga.ROOT/old/"history.json")
        for g, a in zip(history, past):
            if g["seeds"] != a["seeds"]:
                raise ValueError("Unpaired environmental seeds")
        for a, diag in zip(past, read(ROOT/f"{old}-diagnostic.json"), strict=True):
            if any(a[k] != diag[k] for k in ("generation", "steps")):
                raise ValueError("Control diagnostic mismatch")
            a.update(diag)
            archive.append(dict(trial=old, **diag, mean_distance=a["mean_distance"], gene_sd=a["gene_sd"]))
        for g in history:
            gens.append(dict(trial=name, **{k: v for k, v in g.items() if k not in ("rows", "origin", "species_stats")},
                             parents=g["origin"]["parents"], champion_species=g["origin"]["species"]))
            for s in g["species_stats"]:
                species.append(dict(trial=name, generation=g["generation"], steps=g["steps"], **s))
            for r in g["rows"]:
                lineage.append(dict(trial=name, generation=g["generation"], **r["origin"],
                                    fitness=r["fitness"], shared=r["shared"], scores=r["scores"]))
        state = load_state(sorted((ROOT/name/"checkpoints").glob("step-*.pt"))[-1])
        profiles.extend(dict(trial=name, **r) for r in json.loads(state["profile"]))
        for root, trial, hist in ((ga.ROOT, old, past), (ROOT, name, history)):
            folder = root/trial
            final = read(folder/"finished.json")
            validate(hist, final)
            trials.append(runs(trial, hist, final, read(folder/"resources.json")))
            for step, item in zip(ga.DEV, final["development"], strict=True):
                g = hist[item["generation"]-1]
                control = mean(r["food_eaten"] for r in dev_control(key, step)) if step <= 1000000 else None
                dev.append(dict(trial=trial, **item, disagreement=g["disagreement"], ddqn=control))
                if step in ga.GA["fixed"]:
                    rows = read(folder/f"fixed-{step}.json")
                    validate_rows(rows, trial, ga.PROTOCOL.seeds("comparison"))
                    if any((r["budget"], r["generation"], r["individual"], r["selection_steps"]) !=
                           (step, g["generation"], g["id"], g["steps"]) for r in rows):
                        raise ValueError("Endpoint mismatch")
                    fixed.extend(rows)
                    selected.append(dict(trial=trial, **item, hidden=g.get("hidden"), enabled=g.get("enabled"),
                                         species=g["origin"].get("species")))
    cells, bands = [], []
    for step in ga.GA["fixed"]:
        for mode in ga.MODES:
            data = [r for r in fixed if r["budget"] == step and r["evaluation"] == mode]
            for method in ("GA", "NEAT"):
                rows = [r for r in data if r["policy"].startswith(method+"-")]
                label = f"{method}-{step//1000000}M-{mode}"
                if len(rows) != 500:
                    raise ValueError("Incorrect endpoint count")
                summary.append(overview(label, rows))
                bands.extend(by_length(label, rows))
                cells.append(dict(outcomes(label, rows), transitions_per_trial=step))
            for key, seed in ga.SEEDS.items():
                a, b = [overview(n, [r for r in data if r["policy"] == n+"-"+key]) for n in ("GA", "NEAT")]
                pairs.append(dict(budget=step, mode=mode, trial=key, seed=seed, ga=a["mean"], neat=b["mean"],
                                  delta=b["mean"]-a["mean"], ga_survival=a["survival"], neat_survival=b["survival"],
                                  ddqn=controls[key]["mean"] if step == 1000000 and mode == "M0" else None))
    write_table(ROOT/"fixed", [r for r in fixed if r["policy"] in TRIALS])
    write_table(PUBLIC/"fixed", cells)
    write_table(PUBLIC/"comparison", summary)
    write_csv(ROOT/"lineage.csv", lineage)
    write_csv(ROOT/"latency.csv", profiles)
    timing = []
    for k, seq in groupby(sorted(profiles, key=lambda r: r["hidden"]), lambda r: r["hidden"]):
        records = list(seq)
        timing.append(dict(hidden=k, models=len(records), enabled=mean(r["enabled"] for r in records),
                           us=sum(r["seconds"] for r in records)*1e6/sum(r["inputs"] for r in records)))
    for stem, data in (("development", dev), ("generations", gens), ("species", species),
                       ("runs", trials), ("paired", pairs), ("selected", selected),
                       ("latency", timing), ("ga_diversity", archive)):
        write_csv(PUBLIC/f"{stem}.csv", data)
    write_csv(PUBLIC/"by_length.csv", bands)
    figures(dev, gens, species, pairs, archive)
    p.wait("集計・グラフ完了", "リプレイ生成と検証")


def figures(dev, gens, species, pairs, archive):
    colors = ("#16527e", "#c35421", "#008265", "#784697", "#9d3557")
    fig = Figure(figsize=(12, 10), layout="constrained")
    axes = fig.subplots(5, 1, sharex=True)
    composition = Figure(figsize=(12, 10), layout="constrained")
    stack = composition.subplots(5, 1, sharex=True)
    complexity = Figure(figsize=(12, 8), layout="constrained")
    metrics = complexity.subplots(2, 2, sharex=True).ravel()
    for name, ax, panel, color in zip(TRIALS, axes, stack, colors):
        data = [r for r in gens if r["trial"] == name]
        x = np.array([r["steps"] for r in data])/1e6
        style(ax, name+" · fitness on 4 fresh seeds vs champion on 50 development seeds")
        for field, label, c in zip(("fitness", "mean", "median"), ("Best", "Mean", "Median"), colors):
            ax.plot(x, [r[field] for r in data], label=label, color=c, lw=1, alpha=.85)
        ax.plot(np.array(ga.DEV)/1e6, [r["score"] for r in dev if r["trial"] == name],
                "o-", ms=3, color="#371850", label="Development", lw=2)
        style(panel, name+" · species sizes (32 genomes)")
        sizes = {(s["species"], s["generation"]): s["size"] for s in species if s["trial"] == name}
        ids = sorted({k[0] for k in sizes})
        panel.stackplot(x, [[sizes.get((sid, r["generation"]), 0) for r in data] for sid in ids],
                        step="post", labels=[f"#{i}" for i in ids], colors=colors, alpha=.85)
        panel.legend(ncol=6, fontsize=8, loc="upper right")
        for axis, k in zip(metrics, ("species", "mean_hidden", "mean_enabled", "mean_depth")):
            axis.step(x, [r[k] for r in data], where="post", label=name, lw=1.2, color=color)
    for axis, label in zip(metrics, ("Species", "Mean hidden nodes", "Mean enabled connections", "Mean depth")):
        style(axis, label)
        axis.set_xlabel("Fitness transitions (millions)")
    metrics[0].legend(fontsize=8, ncol=3)
    axes[0].legend(frameon=False, ncol=4, fontsize=8)
    for axis in (axes[-1], stack[-1]):
        axis.set_xlabel("Fitness transitions (millions)")
    for f, stem in ((fig, "fitness"), (composition, "species"), (complexity, "complexity")):
        f.savefig(PUBLIC/f"{stem}.png", dpi=140)
    fig = Figure(figsize=(12, 8), layout="constrained")
    (left, right), (curve, bars) = fig.subplots(2, 2)
    style(left, "Development · NEAT by trial")
    style(right, "Development · across five training seeds")
    style(curve, "Action disagreement · 496 pairs on 500 O1 inputs")
    style(bars, "Fixed M0 · paired training seeds")
    x = np.array(ga.DEV)/1e6
    for j, method in enumerate(("NEAT", "GA")):
        subset = [r for r in dev if r["trial"].startswith(method)]
        y = np.array([r["score"] for r in subset]).reshape(5, 20)
        d = np.array([r["disagreement"] for r in subset]).reshape(5, 20)
        if not j:
            for name, values, color in zip(TRIALS, y, colors):
                left.plot(x, values, ".-", label=name, color=color)
            ddqn = np.array([r["ddqn"] for r in subset if r["ddqn"] is not None]).reshape(5, 10)
            right.plot(x[:10], ddqn.mean(0), ".-", label="O1-DDQN", color=colors[2])
        right.plot(x, y.mean(0), ".-", label=method, color=colors[j])
        curve.plot(x, d.mean(0), ".-", label=method, color=colors[j])
        curve.fill_between(x, np.maximum(0, d.mean(0)-d.std(0)), d.mean(0)+d.std(0), color=colors[j], alpha=.14)
        values = [r[method.lower()] for r in pairs if r["mode"] == "M0"]
        bars.bar(np.arange(10)+.36*(j-.5), values, width=.35, label=method, color=colors[j])
    bars.set(xticks=range(10), xticklabels=[k+str(i)+"M" for i in (1, 2) for k in ga.SEEDS])
    for ax in (left, right, curve, bars):
        ax.legend(frameon=False, ncol=3, fontsize=8)
        if ax is not bars:
            ax.set_xlabel("Fitness transitions (millions)")
    fig.savefig(PUBLIC/"learning.png", dpi=145)

    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True).ravel()
    for ax, records, key, title in zip(
        axes, (gens, gens, gens, archive), ("within", "between", "disagreement", "mean_distance"),
        ("NEAT · within-species compatibility distance", "NEAT · between-species distance (gaps if one species)",
         "NEAT · action disagreement", "GA · Euclidean gene distance (separate scale)")
    ):
        style(ax, title)
        for trial, c in zip(ga.SEEDS, colors):
            values = [r for r in records if r["trial"].endswith(trial)]
            ax.plot([r["steps"]/1e6 for r in values], [r[key] for r in values], color=c, label=trial, lw=1)
        ax.set_xlabel("Fitness transitions (millions)")
    axes[0].legend(ncol=5, fontsize=8)
    fig.savefig(PUBLIC/"diversity.png", dpi=145)
