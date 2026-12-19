"""Endpoint-only evaluation, failure diagnostics and paired summaries for Phase 5.1."""
import gzip
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median, pstdev
from time import time

import numpy as np
from matplotlib.figure import Figure

from .comparison import representative_episode, run_baseline, write_table
from .phase43 import exact_mask
from .diagnostics import COLLISIONS, records, trace
from .failure_report import cycle_period
from .hybrid import HybridAgent, HybridNetwork, hybrid_config
from .phase3 import Agent, model_steps, read
from .phase4 import SEEDS, location, model_path, trials
from .phase42 import ROOT as EXTENSION
from .phase51 import ROOT, STEPS, TRIALS, manifest, weights
from .protocol import load_protocol
from .replay import Replay
from .training import write_json
from .training_report import style, write_csv

PUBLIC = Path("docs/phase5_1-results")
GROUPS = {"H0": trials("C"), **{key: [n for n in TRIALS if n.startswith(key)] for key in ("H1", "H2")}}
COLORS = {"H0": "#476782", "H1": "#ce601c", "H2": "#087b68"}


def endpoint(name, device):
    agent = (Agent(model_path(name), device) if name in GROUPS["H0"]
             else HybridAgent(weights(name), device))
    if agent.name != name or agent.steps != STEPS or agent.seed != SEEDS[name[-1]]:
        raise ValueError(f"Unexpected comparison model: {name}")
    return agent


def outcomes(row, method, *, seeds=SEEDS):
    collision = row["end_reason"] in COLLISIONS
    if collision != bool(row["windows"]):
        raise ValueError("Missing or unexpected collision diagnosis")
    avoidable = collision and bool(row["windows"][0]["safe"])
    return dict(method=method, **{k: row[k] for k in (
        "policy", "seed", "food_eaten", "length", "occupancy", "steps", "survival_steps", "end_reason", "won")},
        train_seed=seeds[row["policy"][-1]], avoidable=avoidable, forced=collision and not avoidable,
        period=cycle_period(row), steps_per_food=row["steps"]/row["food_eaten"] if row["food_eaten"] else None)


def same_trace(row, saved):
    for key in ("policy", "seed", "actions", "q", "scores", "end_reason", "steps", "food_eaten"):
        if row[key] != saved[key]:
            raise ValueError(f"Different trajectory for {row['policy']} / {row['seed']} / {key}")


def require_trained(device):
    if read(ROOT / "training.json")["settings"] != manifest(device):
        raise ValueError("Frozen configuration changed")
    for name in TRIALS:
        marker = read(ROOT / name / "finished.json")
        if marker["steps"] != STEPS or marker["updates"] != 247501:
            raise ValueError(f"Unfinished trial {name}")
        for step in model_steps():
            if not weights(name, step).exists():
                raise FileNotFoundError(weights(name, step))


def fixed(p, device):
    require_trained(device)
    seeds = list(load_protocol().seeds("comparison"))
    if len(seeds) != 100:
        raise ValueError("Expected 100 comparison seeds")
    p.update(evaluated=5000, transitions=STEPS * len(TRIALS), done_trials=len(TRIALS))
    for method, names in GROUPS.items():
        for name in names:
            p.stage("evaluation", detail=f"固定比較 {name} / 100 万遷移", method=f"{method} DDQN",
                    trial=name, seed=SEEDS[name[-1]], updates=247501, trial_steps=STEPS, trial_total=STEPS)
            folder = ROOT / "fixed" / name
            folder.mkdir(exist_ok=True, parents=True)
            target = folder / "episodes.json"
            if target.exists():
                existing = read(target)
                if [r["seed"] for r in existing] != seeds or any(r["policy"] != name for r in existing):
                    raise ValueError("Invalid comparison results")
                for row in existing:
                    p.evaluation(row["food_eaten"])
                continue
            agent = endpoint(name, device)
            reference = records(name, "comparison") if method == "H0" else None
            rows = []
            with agent.wrapper(agent.protocol.make_env()) as env, gzip.open(
                    folder / "traces.jsonl.gz", "wt", encoding="utf-8", compresslevel=2) as stream:
                for seed in seeds:
                    row = trace(agent, env, seed)
                    if reference is not None:
                        same_trace(row, next(reference))
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    rows.append(outcomes(row, method))
                    p.evaluation(row["food_eaten"])
            p.stage("replay", detail=f"{name} / 固定比較の再現確認")
            representative = representative_episode(rows)
            with gzip.open(folder / "traces.jsonl.gz", "rt", encoding="utf-8") as stream:
                saved = next(r for r in map(json.loads, stream) if r["seed"] == representative["seed"])
            fresh = endpoint(name, device)
            with fresh.wrapper(fresh.protocol.make_env()) as env:
                same_trace(trace(fresh, env, saved["seed"]), saved)
            Replay(saved["seed"], agent.protocol.config, tuple(saved["actions"])).save(folder / "replay.json")
            write_table(folder / "episodes", rows)
            print(name, mean(r["food_eaten"] for r in rows), flush=True)
    write_json(ROOT / "evaluated.json", dict(end=time(), episodes=p.state["evaluated"]))
    p.wait("固定評価終了", "集計とリプレイ資料の作成")


def verify(p, device):
    """Replay the endpoint policies from disk. Never count a verification as a new score."""
    require_trained(device)
    seeds = load_protocol().seeds("comparison")
    count = 0
    for method, names in GROUPS.items():
        for name in names:
            p.stage("test", method=f"{method} DDQN", trial=name, seed=SEEDS[name[-1]],
                    detail=f"固定評価の再現検証 {name} / {count} 件照合済み")
            agent = endpoint(name, device)
            folder = ROOT / "fixed" / name
            rows = read(folder / "episodes.json")
            with gzip.open(folder / "traces.jsonl.gz", "rt", encoding="utf-8") as stream, \
                    agent.wrapper(agent.protocol.make_env()) as env:
                for seed, saved, expected in zip(seeds, map(json.loads, stream), rows, strict=True):
                    actual = trace(agent, env, seed)
                    same_trace(actual, saved)
                    if outcomes(actual, method) != expected:
                        raise ValueError(f"Different outcome for {name} / {seed}")
                    count += 1
            print(name, count, flush=True)
    write_json(ROOT / "verification.json", dict(matched=count, device=device))
    p.wait("全固定評価の行動・Q 値・診断が一致", "最終テストと Git 反映")


def metrics(method, rows, budget):
    scores = [r["food_eaten"] for r in rows]
    trials = sorted({r["policy"] for r in rows})
    means = [mean(r["food_eaten"] for r in rows if r["policy"] == name) for name in trials]
    efficiency = [r["steps_per_food"] for r in rows if r["food_eaten"]]
    hits = sum(r["end_reason"] == "self_collision" for r in rows)
    diagnosed = all("avoidable" in r for r in rows)
    return dict(method=method, transitions_per_trial=budget, trials=len(trials), episodes=len(rows),
                score_mean=mean(scores), score_median=median(scores), score_max=max(scores),
                trial_sd=pstdev(means) if len(means) > 1 else None,
                **{f"reach_{n}": mean(r["length"] >= n for r in rows) for n in (30, 40, 50, 60)},
                self_per_1000=1000 * hits / sum(r["steps"] for r in rows),
                self_collision=hits, wall_collision=sum(r["end_reason"] == "wall_collision" for r in rows),
                avoidable=sum(bool(r["avoidable"]) for r in rows) if diagnosed else None,
                forced=sum(bool(r["forced"]) for r in rows) if diagnosed else None,
                no_food=sum(r["end_reason"] == "no_food_limit" for r in rows),
                repeats=sum(bool(r["period"]) for r in rows) if diagnosed else None,
                steps_per_food=mean(efficiency) if efficiency else None,
                survival_mean=mean(r["survival_steps"] for r in rows), clear_rate=mean(r["won"] for r in rows))


def check_reference(row, saved):
    if any(row[k] != saved[k] for k in ("seed", "end_reason", "steps", "food_eaten", "length")):
        raise ValueError(f"Reference changed: {saved['policy']} / {saved['seed']}")


def references():
    rows = []
    for name in trials("O1"):
        agent = Agent(model_path(name), "cpu")
        with agent.wrapper(agent.protocol.make_env()) as env:
            for saved in read(location(name) / "comparison-1000000" / "episodes.json"):
                row = trace(agent, env, saved["seed"])
                check_reference(row, saved)
                rows.append(outcomes(row, "O1-DDQN"))
    yield metrics("O1-DDQN", rows, STEPS)
    rows = [outcomes(r, "CNN") for name in trials("A") for r in records(name, "comparison")]
    yield metrics("CNN", rows, STEPS)
    wide = [r for r in read(EXTENSION / "ordinary_fixed.json") if r["transition"] == 2 * STEPS]
    for row in wide:
        row["forced"] = row["end_reason"] in COLLISIONS and not row["avoidable"]
    yield metrics("Wide-2M", wide, 2 * STEPS)
    baselines = read(Path("outputs/phase3/baselines/episodes.json"))
    for i in range(6):
        name = f"B{i}"
        rows = [r for r in baselines if r["policy"] == name]
        with load_protocol().make_env() as env:
            for row in rows:
                row.update(avoidable=False, forced=False, period=None)
                if row["won"]:
                    continue
                result, actions = run_baseline(env, name, row["seed"], record=True)
                check_reference(result, row)
                if row["end_reason"] in COLLISIONS:
                    # A collision leaves body, food and heading unchanged in v0.
                    row["avoidable"] = bool(exact_mask(env.unwrapped._game))
                    row["forced"] = not row["avoidable"]
                else:
                    row["period"] = cycle_period(dict(row, actions=actions))
        yield metrics(name, rows, 0)


def training_log(name):
    logs = []
    completed = 0
    seeds = load_protocol().seeds("training")
    for step in range(10_000, STEPS + 1, 10_000):
        file = ROOT / name / f"step-{step:07d}.json"
        log = read(file)
        if (log["seed"] != SEEDS[name[-1]] or log["transition"] != step or
                log["updates"] != (step - 10_000) // 4 + 1):
            raise ValueError(file)
        for episode in read(file.with_suffix(".episodes")):
            completed += 1
            if episode["seed"] not in seeds or episode["episode"] != completed:
                raise ValueError("Invalid episode order or seed")
        if completed != log["completed_episodes"]:
            raise ValueError("Episode count mismatch")
        logs.append(log)
    seconds = sum(r["train_seconds"] for r in logs)
    return dict(trial=name, seed=SEEDS[name[-1]], seconds=seconds, speed=STEPS/seconds,
                parameters=sum(p.numel() for p in HybridNetwork(hybrid_config(name[:2])).parameters()),
                max_rss_mib=max(r["rss_mib"] for r in logs), min_ram_free_mib=min(r["available_mib"] for r in logs),
                max_vram_mib=max(r.get("vram_used_mib", 0) for r in logs),
                min_commit_free_mib=min(r.get("commit_free_mib", float("inf")) for r in logs),
                updates=logs[-1]["updates"], episodes=completed)


def publish(p):
    p.stage("aggregation", detail="学習ログと固定比較の検証")
    if read(ROOT / "evaluated.json")["episodes"] != 6500:
        raise ValueError("Incomplete evaluation")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    write_csv(PUBLIC / "training.csv", [training_log(n) for n in TRIALS])
    scores, all_rows, by_trial, dev, paired = {}, [], [], [], []
    protocol = load_protocol()
    for method, names in GROUPS.items():
        for name in names:
            rows = read(ROOT / "fixed" / name / "episodes.json")
            if [r["seed"] for r in rows] != list(protocol.seeds("comparison")):
                raise ValueError(name)
            all_rows.extend(rows)
            by_trial.append(metrics(name, rows, STEPS))
            scores[method, name[-1]] = np.array([r["food_eaten"] for r in rows])
            folder = location(name) if method == "H0" else ROOT / name
            for step in range(100_000, STEPS+1, 100_000):
                data = read(folder / f"development-{step}" / "episodes.json")
                if [r["seed"] for r in data] != list(protocol.seeds("development")):
                    raise ValueError("Unexpected development seeds")
                dev.append(dict(method=method, trial=name, step=step, score=mean(r["food_eaten"] for r in data)))
    for a, b in combinations(GROUPS, 2):
        for key, seed in SEEDS.items():
            diff = scores[b, key] - scores[a, key]
            paired.append(dict(pair=b+"-"+a, seed=seed, delta=float(diff.mean()),
                               better=int((diff > 0).sum()), tied=int((diff == 0).sum()), worse=int((diff < 0).sum())))
    summary = [metrics(m, [r for r in all_rows if r["method"] == m], STEPS) for m in GROUPS]
    summary.extend(references())
    write_table(ROOT / "comparison", all_rows)
    for label, rows in (("comparison", summary), ("trials", by_trial), ("paired", paired), ("development", dev)):
        write_csv(PUBLIC / f"{label}.csv", rows)
    figures(dev, scores, summary[:3])
    p.wait("集計終了", "リプレイ資料の作成")


def figures(dev, scores, rows):
    fig = Figure(figsize=(11, 4.6), layout="constrained")
    curve, paired = fig.subplots(1, 2)
    style(curve, "Development · 50 seeds per trial")
    style(paired, "Fixed scores · paired training seeds")
    for m, col in COLORS.items():
        series = np.array([r["score"] for r in dev if r["method"] == m]).reshape(5, 10)
        x = np.arange(1, 11) / 10
        curve.fill_between(x, series.min(0), series.max(0), color=col, alpha=.12)
        curve.plot(x, series.mean(0), "o-", lw=2, ms=4, color=col, label=m)
    curve.set(xlabel="Training transitions (millions)", ylabel="Mean food count")
    curve.legend(frameon=False)
    for k, seed in SEEDS.items():
        paired.plot(list(GROUPS), [scores[m, k].mean() for m in GROUPS], "o-", label=str(seed))
    paired.set(ylabel="Mean food count / 100 episodes")
    paired.legend(frameon=False, fontsize=8, ncol=3)
    fig.savefig(PUBLIC / "learning.png", dpi=155)
    fig = Figure(figsize=(11, 4.6), layout="constrained")
    endings, reach = fig.subplots(1, 2)
    style(endings, "Episode outcomes · 500 episodes per method")
    bottom = np.zeros(3)
    for key, label, color in (("forced", "All actions collide", "#476782"),
                              ("avoidable", "Safe action available", "#e77b42"),
                              ("no_food", "Food timeout", "#d6b342"), ("clear_rate", "Clear", "#087b68")):
        values = [r[key] * 100 if key == "clear_rate" else r[key] / 5 for r in rows]
        endings.bar(list(GROUPS), values, bottom=bottom, label=label, width=.58, color=color)
        bottom += values
    endings.set(ylabel="Episodes (%)", ylim=(0, 100))
    endings.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=2, fontsize=8, frameon=False)
    style(reach, "Length reached before termination")
    levels = [30, 40, 50, 60]
    for r in rows:
        m = r["method"]
        reach.plot(levels, [100*r[f"reach_{n}"] for n in levels], "o-", label=m, color=COLORS[m])
    reach.set(xlabel="Body length", ylabel="Episodes (%)", xticks=levels, ylim=(-2, 102))
    reach.legend(frameon=False)
    fig.savefig(PUBLIC / "failures.png", dpi=155)
