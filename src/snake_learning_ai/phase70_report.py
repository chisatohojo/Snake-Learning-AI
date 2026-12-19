"""Historical controls and paired, budget-matched GA estimates."""
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .dqn import settings
from .evolution import ranking_key
from .phase3 import load_state, read
from .phase4 import config_for, location, model_path
from .phase52_analysis import validate_rows
from .phase62_report import outcomes
from .phase70 import BUDGET, DEV, GA, MODES, N, PROTOCOL, PUBLIC, ROOT, SEEDS, TRIALS
from .training_report import style, write_csv


def overview(label, rows):
    scores = [r["food_eaten"] for r in rows]
    means = [mean(r["food_eaten"] for r in rows if r["policy"] == n) for n in sorted({r["policy"] for r in rows})]
    efficiency = [r["steps"]/r["food_eaten"] for r in rows if r["food_eaten"]]
    return dict(method=label, episodes=len(rows), models=len(means), mean=mean(scores),
                median=median(scores), maximum=max(scores), training_sd=pstdev(means) if len(means)>1 else None,
                survival=mean(r["survival_steps"] for r in rows), steps_per_food=mean(efficiency) if efficiency else None,
                zero=scores.count(0)/len(scores), occupancy=mean(r["occupancy"] for r in rows),
                clear=mean(r["won"] for r in rows),
                **{f"reach_{k}": mean(r["length"] >= k for r in rows) for k in (30, 40, 50, 60)},
                **{k: mean(r["end_reason"] == k for r in rows)
                   for k in ("self_collision", "wall_collision", "no_food_limit")})


def validate(rows, name, split):
    if [r["seed"] for r in rows] != list(PROTOCOL.seeds(split)) or any(
            r["policy"] != name or (len(name)>2 and r["policy_seed"] != SEEDS[name[-1]]) for r in rows):
        raise ValueError(f"Unmatched evaluation for {name}")


def dev_control(key, step):
    name = "DDQN-"+key
    folder = Path("outputs/phase2")/name if key in "ABC" else location(name)
    rows = read(folder/f"development-{step}"/"episodes.json")
    validate(rows, name, "development")
    return rows


def references():
    folder = Path("outputs")
    for manifest in ("phase1/comparison/run", "phase3/training", "phase4/training"):
        record = read(folder/(manifest+".json"))
        if record.get("settings", record)["protocol"] != PROTOCOL.settings:
            raise ValueError("Changed historical protocol")
    if (read(folder/"phase2/training.json")["config"] != settings()
            or read(folder/"phase3/training.json")["base"] != settings()):
        raise ValueError("Changed O1 settings")
    old = read(folder/"phase1/comparison/episodes.json")
    summary, controls = [], {}
    for j, label in enumerate(("Random", "Safe Random", "Greedy", "BFS", "Safe BFS", "Hamiltonian Cycle")):
        name = f"B{j}"
        rows = [r for r in old if r["policy"] == name]
        validate(rows, name, "comparison")
        summary.append(overview(name+" "+label, rows))
    for prefix, label in (("DQN", "O1-DQN"), ("DDQN", "O1-DDQN"), ("CNN", "O2-CNN"), ("Wide", "O2-Wide")):
        data = []
        for key in ("ABC" if prefix == "DQN" else SEEDS):
            name = f"{prefix}-{key}"
            directory = folder/"phase2"/name if prefix == "DQN" else location(name)
            if prefix == "DQN":
                state = load_state(directory/"step-1000000.pt")
                if state["identity"][:4] != ("DQN", SEEDS[key], settings(), PROTOCOL.settings):
                    raise ValueError("DQN identity mismatch")
            else:
                model = load_state(model_path(name))
                cfg = settings() if prefix == "DDQN" else config_for("A" if prefix == "CNN" else "C")
                if (model["name"], model["transition"], model["seed"], model["config"]) != (
                        name, 1000000, SEEDS[key], cfg):
                    raise ValueError("Archived model identity mismatch")
            rows = read(directory/"comparison-1000000"/"episodes.json")
            validate(rows, name, "comparison")
            data.extend(rows)
            if prefix == "DDQN":
                controls[key] = overview(label, rows)
        summary.append(overview(label, data))
    return summary, controls


def lineage(name, history):
    for g in history:
        by_id = {r["id"]: r["fitness"] for r in g["rows"]}
        for r in g["rows"]:
            o = r["origin"]
            kind = ("elite" if o["age"] else "initial" if not o["parents"]
                    else "crossed" if o["crossed"] else "copy")
            parent = mean(o["parent_fitness"]) if o["parents"] and not o["age"] else None
            matched = parent is not None and all(k in by_id for k in o["parents"])
            yield dict(trial=name, generation=g["generation"], steps=g["steps"], seeds=g["seeds"],
                       **o, kind=kind, fitness=r["fitness"], scores=r["scores"], endings=r["endings"],
                       positive=r["positive"], timeouts=r["timeouts"],
                       vs_previous=r["fitness"]-parent if parent is not None else None,
                       vs_retained=r["fitness"]-mean(by_id[k] for k in o["parents"]) if matched else None)


def operators(rows):
    for kind in ("initial", "elite", "copy", "crossed"):
        group = [r for r in rows if r["kind"] == kind]
        matched = [r["vs_retained"] for r in group if r["vs_retained"] is not None]
        prior = [r["vs_previous"] for r in group if r["vs_previous"] is not None]
        yield dict(kind=kind, count=len(group), fitness=mean(r["fitness"] for r in group),
                   changes=mean(r["mutations"] for r in group) if prior else None,
                   delta_previous=mean(prior) if prior else None,
                   matched=len(matched), delta_retained=mean(matched) if matched else None,
                   better=mean(x > 0 for x in matched) if matched else None)


def check_history(history):
    previous = {}
    steps = 0
    for i, g in enumerate(history, 1):
        rows = g["rows"]
        steps += g["cost"]
        if (g["generation"] != i or g["steps"] != steps or len(rows) != N
                or len({r["id"] for r in rows}) != N or len(set(g["seeds"])) != GA["episodes"]
                or any(seed not in PROTOCOL.seeds("training") for seed in g["seeds"])):
            raise ValueError("Invalid population, cost or seed split")
        best = min(rows, key=ranking_key)
        if (best["id"], best["fitness"]) != (g["id"], g["fitness"]):
            raise ValueError("Wrong generation winner")
        if previous:
            top = sorted(previous.values(), key=ranking_key)[:GA["elites"]]
            for current, old in zip(rows[:GA["elites"]], top, strict=True):
                if current["origin"] != dict(old["origin"], age=old["origin"]["age"]+1):
                    raise ValueError("Invalid elite ancestry")
        for r in rows:
            o = r["origin"]
            if (len(r["scores"]) != GA["episodes"] or len(r["endings"]) != GA["episodes"]
                    or mean(r["scores"]) != r["fitness"] or o["id"] != r["id"]
                    or r["positive"] != sum(v > 0 for v in r["scores"])
                    or r["timeouts"] != r["endings"].count("no_food_limit")):
                raise ValueError("Incorrect ranking inputs")
            if previous and not o["age"]:
                if (len(o["parents"]) != 1+o["crossed"] or r["id"] in previous
                        or o["parent_fitness"] != [previous[k]["fitness"] for k in o["parents"]]):
                    raise ValueError("Invalid parental records")
        previous = {r["id"]: r for r in rows}


def publish(p):
    p.stage("aggregation", detail="評価条件・予算境界・親子と対照群の照合")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    summary, controls = references()
    fixed, dev, gens, links, runs, paired, selected = [], [], [], [], [], [], []
    for name in TRIALS:
        key = name[-1]
        history = read(ROOT/name/"history.json")
        final = read(ROOT/name/"finished.json")
        if sum(g["cost"] for g in history)+final["incomplete_steps"] != BUDGET:
            raise ValueError("Missing transitions")
        check_history(history)
        genes = list(lineage(name, history))
        links.extend(genes)
        ages = Counter(r["id"] for r in genes if r["age"])
        lengths = [len(list(seq)) for low, seq in groupby(history, lambda g: g["fitness"] < GA["low_fitness"]) if low]
        gens.extend(dict(trial=name, **{k: v for k, v in g.items() if k not in ("rows", "origin")}) for g in history)
        usage = read(ROOT/name/"resources.json")
        runs.append(dict(trial=name, generations=len(history), first_food=final["first_food"],
                         unranked=final["incomplete_steps"], fitness_max=max(g["fitness"] for g in history),
                         longest_low=max(lengths, default=0), longest_elite=max(ages.values(), default=0),
                         elite_mean=mean(ages.values()), total_steps=final["steps"], seconds=usage[-1]["seconds"],
                         speed=usage[-1]["speed"], min_commit=min(r["min_commit_mib"] for r in usage),
                         max_rss=max(r["rss_mib"] for r in usage)))
        for step, item in zip(DEV, final["development"], strict=True):
            complete = max(g["steps"] for g in history if g["steps"] <= step)
            if (item["budget"], item["steps"], item["episodes"]) != (step, complete, 50):
                raise ValueError("Wrong comparison generation")
            control = mean(r["food_eaten"] for r in dev_control(key, step)) if step <= 1000000 else None
            dev.append(dict(trial=name, **item, ddqn=control))
        for step in GA["fixed"]:
            records = read(ROOT/name/f"fixed-{step}.json")
            validate_rows(records, name, PROTOCOL.seeds("comparison"))
            fixed.extend(records)
            result = overview(name, [r for r in records if r["evaluation"] == "M0"])
            selected.append(dict(trial=name, **next(r for r in final["development"] if r["budget"] == step),
                                 fixed=result["mean"], survival=result["survival"]))
            if step == 1000000:
                control = controls[key]
                paired.append(dict(trial=name, seed=SEEDS[key], ddqn=control["mean"], ga=result["mean"],
                                   delta=result["mean"]-control["mean"], survival_delta=result["survival"]-control["survival"]))
    cells = []
    for step in GA["fixed"]:
        for mode in MODES:
            rows = [r for r in fixed if r["budget"] == step and r["evaluation"] == mode]
            label = f"GA-{step//1000000}M-{mode}"
            if len(rows) != 500:
                raise ValueError("Incorrect endpoint count")
            summary.append(overview(label, rows))
            cell = outcomes(label, rows)
            cell["transitions_per_trial"] = step
            cells.append(cell)
    write_table(ROOT/"fixed", fixed)
    write_table(PUBLIC/"fixed", cells)
    write_table(PUBLIC/"comparison", summary)
    write_csv(ROOT/"lineage.csv", links)
    write_csv(PUBLIC/"by_trial.csv", [
        overview(f"{n}-{step}-{mode}", [r for r in fixed if r["budget"] == step
                 and r["evaluation"] == mode and r["policy"] == n])
        for n in TRIALS for step in GA["fixed"] for mode in MODES])
    for stem, data in (("development", dev), ("generations", gens), ("operators", list(operators(links))),
                       ("runs", runs), ("paired", paired), ("selected", selected)):
        write_csv(PUBLIC/f"{stem}.csv", data)
    figures(dev, gens, paired)
    p.wait("統計とグラフ作成完了", "進化リプレイ作成・テスト・Git 反映")


def figures(dev, gens, paired):
    colors = ("#16527e", "#c35421", "#008265", "#784697", "#9d3557")
    fig = Figure(figsize=(12, 10), layout="constrained")
    axes = fig.subplots(5, 1, sharex=True)
    for name, ax in zip(TRIALS, axes):
        data = [r for r in gens if r["trial"] == name]
        x = np.array([r["steps"] for r in data])/1e6
        style(ax, name+" · population on 4 fresh seeds vs champion on 50 development seeds")
        for field, label, color in zip(("fitness", "mean", "median"), ("Best", "Mean", "Median"), colors):
            ax.plot(x, [r[field] for r in data], label=label, color=color, lw=1, alpha=.85)
        ax.plot(np.array(DEV)/1e6, [r["score"] for r in dev if r["trial"] == name],
                "o-", ms=3, color="#371850", label="Development", lw=2)
    axes[0].legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("Fitness transitions (millions)")
    fig.savefig(PUBLIC/"fitness.png", dpi=145)

    fig = Figure(figsize=(12, 5), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax, title, key in ((left, "Pairwise Euclidean distance · 496 pairs", "mean_distance"),
                           (right, "Mean per-parameter population SD", "gene_sd")):
        style(ax, title)
        for name, color in zip(TRIALS, colors):
            data = [r for r in gens if r["trial"] == name]
            ax.plot([r["steps"]/1e6 for r in data], [r[key] for r in data], color=color, label=name)
        ax.legend(frameon=False, ncol=3, fontsize=8)
        ax.set_xlabel("Fitness transitions (millions)")
    fig.savefig(PUBLIC/"diversity.png", dpi=145)

    fig = Figure(figsize=(12, 7.6), layout="constrained")
    (left, right), (curve, bars) = fig.subplots(2, 2)
    style(left, "Development · GA by trial")
    style(right, "Development · same 1M budget")
    style(curve, "Development · GA average ± training seed SD")
    style(bars, "Fixed M0 · paired training seeds at 1M")
    y = np.array([r["score"] for r in dev]).reshape(5, 20)
    ddqn = np.array([r["ddqn"] for r in dev if r["ddqn"] is not None]).reshape(5, 10)
    x = np.array(DEV)/1e6
    for name, values, color in zip(TRIALS, y, colors):
        left.plot(x, values, ".-", label=name, color=color)
    left.legend(frameon=False, ncol=3, fontsize=8)
    curve.plot(x, y.mean(0), "o-", color=colors[0], ms=4)
    curve.fill_between(x, np.maximum(0, y.mean(0)-y.std(0)), y.mean(0)+y.std(0), color=colors[0], alpha=.15)
    for j, (series, key, label) in enumerate(((y[:, :10], "ga", "GA"), (ddqn, "ddqn", "DDQN"))):
        right.plot(x[:10], series.mean(0), "o-", label=label, color=colors[j])
        values = [r[key] for r in paired]
        artist = bars.bar(np.arange(5)+.38*(j-.5), values, width=.36, label=label, color=colors[j])
        bars.bar_label(artist, fmt="%.2f", fontsize=8, padding=1)
    bars.set(xticks=range(5), xticklabels=list(SEEDS))
    bars.margins(y=.2)
    for ax in (right, bars):
        ax.legend(frameon=False, ncol=2, fontsize=8)
    for ax in (left, right, curve):
        ax.set(xlabel="Training transitions (millions)", ylabel="Mean score")
    fig.savefig(PUBLIC/"learning.png", dpi=145)
