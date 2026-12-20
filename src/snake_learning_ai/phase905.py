"""Fixed-policy P2 audit. Freeze sampling from the entire development Q trace before forking."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import phase904 as old
from .cnn import CNNInference
from .comparison import write_table
from .game import Action
from .phase3 import configure, read
from .phase51_analysis import check_reference
from .phase63_media import record
from .phase90 import fingerprint
from .phase902 import snapshot
from .phase903 import END, NAMES, SEEDS, agent, weights
from .phase903_eval import risks
from .phase904_stats import compare, flatten
from .progress import Progress
from .training import resources, write_json

ROOT = Path("outputs/phase9_0_5")
PUBLIC = Path("docs/phase9_0_5-results")
PERCENT = (5, 10, 20, 30, 50)


def ready(p, startup=False):
    """Keep 4 GiB plus streaming workspace, with context setup reserved only once."""
    from time import sleep
    from .training import memory
    limit = 4096+256+(768 if startup else 0)
    stage = p.state["stage"]
    paused = False
    while memory()["commit_free_mib"] < limit:
        if not paused:
            p.wait("Windows コミット余裕を確保中", f"残 {limit} MiB で自動再開")
            paused = True
        sleep(6)
    if paused:
        p.stage(stage, detail="コミット余裕を確認して再開")


def gap(q):
    a, b, _ = sorted(q, reverse=True)
    return a-b


def thresholds(values, fixed):
    return {"fixed": fixed, **{f"p{k}": float(np.quantile(values, k/100)) for k in PERCENT}}


def prior():
    with (old.PUBLIC/"cutoffs.csv").open(encoding="utf-8-sig") as f:
        cuts = {r["name"]: float(r["cutoff"]) for r in csv.DictReader(f) if r["source"] == "normal"}
    states = [flatten(ep, pt) for ep in old.normal() for pt in ep["points"]]
    close = [s for s in states if s[0]["gap"] <= cuts[s[0]["name"]]]
    result = compare(close, 10)
    if (len(states), result["states"], result["pair_states"], result["pairs"], result["better"],
            result["worse"]) != (6186, 1209, 46, 89, 7, 5):
        raise ValueError(result)
    if (result["q_accuracy"], result["risk_accuracy"]) != (50/89, 62/89):
        raise ValueError("Previous accuracy changed")
    rows = []
    for label in ("all", *NAMES, "without-A"):
        subset = [s for s in states if label == "all" or s[0]["name"] == label or
                  (label == "without-A" and s[0]["name"] != "Wide-A")]
        group = [s for s in subset if s[0]["gap"] <= cuts[s[0]["name"]]]
        rows.append(dict(group=label, sampled=len(subset), fixed=len(group), **compare(group, 10)))
    print("Previous", rows[0], rows[-1], flush=True)
    write_table(PUBLIC/"reproduction", rows)
    return cuts


def traces(name):
    with gzip.open(ROOT/f"{name}-trace.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def inputs():
    design = old.design()
    if design != read(old.ROOT/"design.json"):
        raise ValueError("P2 archive changed")
    return {**design["hashes"], **{f.as_posix(): fingerprint(f) for f in
            [old.PUBLIC/"cutoffs.csv", *(old.ROOT/f"{name}.jsonl.gz" for name in NAMES)]}}


@torch.no_grad()
def prepare(p):
    p.stage("aggregation", detail="9.0.4 の再現と全軌跡 Q 差の確定", total_evaluations=250, evaluated=0)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    files = inputs()
    fixed = prior()
    old_episodes = iter(old.normal())
    rows = []
    for i, name in enumerate(NAMES):
        # Only the first agent establishes a new CUDA context.
        ready(p, i == 0)
        model = agent(name, "cuda", END)
        refs = read(weights(name, END).parents[1]/f"development-{END}"/"episodes.json")
        values = []
        dest = ROOT/f"{name}-trace.jsonl.gz"
        with gzip.open(dest, "wt", compresslevel=3, encoding="utf-8") as f:
            for j, ref in enumerate(refs):
                ready(p)
                before = next(old_episodes)
                seed = ref["seed"]
                row, hidden = record(model, seed)
                check_reference(row, ref)
                if (name, seed, row["actions"]) != (before["name"], before["seed"], before["actions"]):
                    raise ValueError("M0 mismatch")
                prob = risks(model, hidden)
                previous = [pt["steps"] for pt in before["points"]]
                for pt in before["points"]:
                    np.testing.assert_array_equal(pt["q"], row["q"][pt["steps"]])
                    np.testing.assert_allclose(pt["risk"], prob[pt["steps"]], atol=1e-6, rtol=0)
                values.extend(map(gap, row["q"]))
                data = dict(name=name, seed=seed, actions=row["actions"], q=row["q"],
                            risk=prob.tolist(), previous=previous)
                f.write(json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n")
                p.update(trial=name, seed=model.seed, evaluated=i*50+j+1)
        del model
        cuts = thresholds(values, fixed[name])
        n = sum(x <= max(cuts.values()) for x in values)
        rows.append(dict(name=name, seed=SEEDS[name[-1]], steps=len(values), boards=n, **cuts))
        files[dest.as_posix()] = fingerprint(dest)
        print(rows[-1], flush=True)
    if sum(r["steps"] for r in rows) != 123984 or next(old_episodes, None) is not None:
        raise ValueError("Unexpected development coverage")
    write_table(PUBLIC/"cutoffs", rows)
    design = dict(base="d7c9f5ae27500cc53748d6a6cfded2ca7d69099a", trials=rows, inputs=files,
                  primary="new indices / fixed / three / D vs A / collision by 10 including first",
                  definition="all pre-action gaps, linear quantiles per model, inclusive; ties by action ID",
                  safe="at least two non-immediate choices; filter before ranking",
                  previous="same training seed, environment seed and step as Phase 9.0.4",
                  limits=[10, 50], pairs="unlike outcomes only, ties worth 0.5")
    write_json(ROOT/"design.json", design)
    write_json(PUBLIC/"design.json", design)
    p.wait("全盤面の Q 差と閾値を固定", "パイロットへ")


def states_for(model, env, trace, limit, progress, *, cache=True):
    """Cache deterministic M0 choices only, never game transitions, labels or branch states."""
    env.reset(seed=trace["seed"])
    game = env.unwrapped._game
    memo = {}

    def greedy(g):
        key = (g.direction, g.board.tobytes())
        if not cache or key not in memo:
            memo[key] = model.greedy(env.observation(dict(board=g.board, direction=g.direction)))
        return memo[key]

    actions = trace["actions"]
    points = []
    before = set(trace["previous"])
    for i, (action, q) in enumerate(zip(actions, trace["q"], strict=True)):
        if int(np.argmax(q)) != action:
            raise ValueError("Non-M0 trace")
        if gap(q) <= limit:
            branches = old.intervene(game, actions[i:i+old.LIMIT], greedy)
            points.append(dict(**snapshot(game), q=q, risk=trace["risk"][i], raw=action,
                               previous=i in before, branches=branches))
            if len(points) % 64 == 0:
                progress(len(points))
        game.advance(Action(action))
    if not game.end_reason:
        raise ValueError("Incomplete source")
    return dict(name=trace["name"], seed=trace["seed"], actions=actions, points=points)


def episodes():
    for name in NAMES:
        with gzip.open(ROOT/f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def plan():
    frozen = read(ROOT/"design.json")
    if frozen != read(PUBLIC/"design.json") or any(
            fingerprint(Path(k)) != v for k, v in frozen["inputs"].items()):
        raise ValueError("Input or thresholds changed")
    return frozen["trials"]


@torch.no_grad()
def run(p, pilot):
    trials = plan()
    total = sum(t["boards"] for t in trials)
    goal = total
    if pilot:
        trials = trials[:1]
        limit = max(trials[0]["fixed"], trials[0]["p50"])
        goal = sum(gap(q) <= limit for ep in list(traces(NAMES[0]))[:3] for q in ep["q"])
    elif read(ROOT/"pilot.json")["total"] != total:
        raise ValueError("Pilot required")
    usage = []
    started = perf_counter()
    done = 0
    for i, t in enumerate(trials):
        name = t["name"]
        size = goal if pilot else t["boards"]
        limit = max(t["fixed"], t["p50"])
        p.stage("pilot" if pilot else "evaluation", trial=name, seed=t["seed"], done_trials=i,
                total_trials=len(trials), unit="分岐", method="P2 · Q差診断", trial_steps=0,
                trial_total=size*3, transitions=done*3, total_transitions=goal*3,
                evaluated=done, total_evaluations=goal, counterfactual=done*3)
        ready(p, i == 0)
        model = agent(name, "cuda", END)
        model.greedy = CNNInference(model.online, "cuda")
        path = ROOT/("pilot.jsonl.gz" if pilot else f"{name}.jsonl.gz")
        temp = path.with_suffix(".tmp")
        trial = 0

        def notify(n):
            now = done+n
            speed = 3*now/(perf_counter()-started)
            p.update(transitions=3*now, evaluated=now, counterfactual=3*now, trial_steps=3*(trial+n),
                     speed=speed, remaining_s=3*(goal-now)/speed,
                     detail=f"{now:,}/{goal:,} 盤面 · {now*3:,}/{goal*3:,} 分岐 · {speed:.1f} 分岐/秒")
            ready(p)

        with model.wrapper(model.protocol.make_env()) as env, gzip.open(
                temp, "wt", encoding="utf-8", compresslevel=2) as out:
            for j, trace in enumerate(traces(name)):
                if pilot and j == 3:
                    break
                ep = states_for(model, env, trace, limit, notify)
                out.write(json.dumps(ep, separators=(",", ":"), allow_nan=False)+"\n")
                done += len(ep["points"])
                trial += len(ep["points"])
                notify(0)
                usage.append(dict(name=name, seed=trace["seed"], boards=done, **resources("cuda")))
        if trial != size:
            raise ValueError((name, trial, size))
        os.replace(temp, path)
        p.update(done_trials=i+1)
        del model
        print(name, done, "boards", flush=True)
    seconds = perf_counter()-started
    result = dict(total=total, boards=done, branches=done*3, seconds=seconds,
                  speed=done*3/seconds, estimate_s=seconds*total/done,
                  min_commit=min(u["commit_free_mib"] for u in usage),
                  rss=max(u["rss_mib"] for u in usage), vram=max(u["vram_used_mib"] for u in usage))
    key = "pilot" if pilot else "run"
    write_json(ROOT/f"{key}.json", result)
    write_json(ROOT/f"{key}-resources.json", usage)
    print(result, flush=True)
    p.wait("分岐・非干渉の確認完了", "次の工程へ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "pilot", "sample", "report", "replay"))
    stage = parser.parse_args().stage
    with Progress(ROOT, "9.0.5", resume=(ROOT/"status.json").exists()) as p, configure("cuda", 1):
        if stage == "prepare":
            prepare(p)
        elif stage in ("pilot", "sample"):
            run(p, stage == "pilot")
        elif stage == "report":
            from .phase905_report import publish
            publish(p)
        else:
            from .phase905_media import publish
            publish(p)


if __name__ == "__main__":
    main()
