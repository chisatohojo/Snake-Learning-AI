"""Phase 9.0.6: frozen greedy development trajectories and matched escape diagnostics."""
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import phase901, phase903, phase904, phase905
from .cnn import CNNInference
from .diagnostics import COLLISIONS
from .game import Action
from .phase3 import configure, read
from .phase51_analysis import check_reference
from .phase63_media import record
from .phase90 import fingerprint
from .phase902 import food_xy, order, signature, snapshot
from .phase903 import NAMES, SEEDS
from .phase905 import ready
from .phase906_space import LAGS, band, cell, keys, repeat, static, timed
from .progress import Progress
from .training import resources, write_json

ROOT = Path("outputs/phase9_0_6")
PUBLIC = Path("docs/phase9_0_6-results")
STEPS = {"P0": 4000000, "P1": 5000000, "P2": 5000000}


def load_model(condition, name):
    loader = phase903 if condition == "P2" else phase901
    return loader.agent(name, "cuda", STEPS[condition])


def manifest():
    rows = []
    for condition, step in STEPS.items():
        for name in NAMES:
            loader = phase903 if condition == "P2" else phase901
            model = loader.weights(name, step)
            refs = model.parents[1]/f"development-{step}"/"episodes.json"
            data = read(refs)
            if [r["seed"] for r in data] != list(range(1000000, 1000050)) or any(
                    r["policy"] != name or r["policy_seed"] != SEEDS[name[-1]] for r in data):
                raise ValueError("Development archive mismatch")
            rows.append(dict(condition=condition, name=name, step=step, seed=SEEDS[name[-1]],
                             model=model.as_posix(), weights=fingerprint(model), refs=refs.as_posix(),
                             reference=fingerprint(refs), steps=sum(r["steps"] for r in data)))
    return dict(base="66159e631a07cdc0614fa02914df4095871b3e65", trials=rows,
                lags=list(LAGS), mode="M0", horizon=50, high=30, previous=phase905.plan())


def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def path_for(t, pilot=False):
    return ROOT/("pilot" if pilot else "episodes")/(t["condition"]+"-"+t["name"]+".jsonl.gz")


def episodes():
    for t in read(ROOT/"design.json")["trials"]:
        yield from stream(path_for(t))


def cycle(rows):
    spatial, obs, full = [], [], []
    for r in rows:
        o, s = keys(tuple(r["body"]), r["direction"], r["apple"])
        obs.append(o)
        spatial.append(s)
        full.append((s, r["hunger"], json.dumps(r["rng"], sort_keys=True), r["i"]))
    result = {}
    for k, seq in (("o2", obs), ("space", spatial), ("full", full)):
        result[k+"_revisits"] = len(seq)-len(set(seq))
        result[k+"_first"] = repeat(seq)
    if result["space_first"]:
        start, period = result["space_first"]
        for i in range(start+period, len(rows)):
            if spatial[i] != spatial[i-period] or rows[i]["action"] != rows[i-period]["action"]:
                raise ValueError("Spatial revisit is not a deterministic loop")
    return result


def step_state(g, q, a):
    body = tuple(map(cell, g.snake))
    apple = cell(food_xy(g))
    head = body[0]
    dist = abs(head//20-apple//20)+abs(head%20-apple%20)
    ranks = order(q)
    if ranks[0] != a:
        raise ValueError("Expected M0")
    return dict(i=g.steps, body=body, direction=g.direction, apple=apple, distance=dist,
                length=len(body), band=band(len(body)), hunger=g.steps_without_food,
                rng=g.rng.bit_generator.state, action=a, q=q, order=ranks,
                **static(body, g.direction, apple), **timed(body, g.direction, apple))


def original(trial, model, ref, prior):
    seed = ref["seed"]
    row, _ = record(model, seed)
    check_reference(row, ref)
    if prior:
        if prior["seed"] != seed or prior["actions"] != row["actions"]:
            raise ValueError("P2 trajectory changed")
        np.testing.assert_array_equal(prior["q"], row["q"])
    rows = []
    with model.wrapper(model.protocol.make_env()) as env:
        env.reset(seed=seed)
        game = env.unwrapped._game
        for q, a in zip(row["q"], row["actions"], strict=True):
            r = step_state(game, q, a)
            r["event"] = game.advance(Action(a))
            if bool(r["mask"] & (1 << a)) != (r["event"] != "collision"):
                raise ValueError("Immediate collision mismatch")
            rows.append(r)
        if game.end_reason != ref["end_reason"] or game.steps != ref["steps"]:
            raise ValueError("End mismatch")
    for i, r in enumerate(rows):
        r["lag"] = len(rows)-1-i if game.end_reason in COLLISIONS else None
        r["delta_free"] = rows[i+1]["free"]-r["free"] if i+1 < len(rows) else None
        r["lost"] = i > 0 and rows[i-1]["tail"] and not r["tail"]
    return dict(condition=trial["condition"], name=model.name, seed=seed, end=game.end_reason,
                score=ref["food_eaten"], steps=len(rows), rows=rows, **cycle(rows))


def archive_points(ep, periodic, close):
    merged = {}
    for source, past in (("904", periodic), ("905", close)):
        if past is None:
            continue
        if (ep["name"], ep["seed"]) != (past["name"], past["seed"]):
            raise ValueError("Mismatched historical trial")
        for pt in past["points"]:
            i = pt["steps"]
            if i in merged and merged[i][1]["branches"] != pt["branches"]:
                raise ValueError("Inconsistent prior forks")
            merged[i] = source, pt
    return merged


def target_points(ep, saved):
    """All tail-loss onsets, collision checkpoints, and exact-length ordinary controls."""
    rows = ep["rows"]
    marks = {}
    controls = {}
    for r in rows:
        i = r["i"]
        if r["length"] >= 30:
            tags = []
            if r["lag"] in LAGS:
                tags.append("impact")
            if r["lost"]:
                tags.append("loss")
            if i in saved:
                tags.append("archive")
            if tags:
                marks[i] = tags
            if (r["lag"] is None or r["lag"] > 50) and not r["lost"] and r["tail"]:
                controls.setdefault(r["length"], i)
    for length in {rows[i]["length"] for i in marks if "loss" in marks[i] or "impact" in marks[i]}:
        if length in controls:
            marks.setdefault(controls[length], []).append("control")
    if ep["space_first"]:
        marks.setdefault(ep["space_first"][0], []).append("loop")
    return marks


def after(game, action):
    g = deepcopy(game)
    event = g.advance(Action(action))
    if event == "collision":
        return None
    body = tuple(map(cell, g.snake))
    food = food_xy(g)
    return static(body, g.direction, cell(food) if food else None)


def branch(ep, model, saved, marks=None):
    if marks is None:
        marks = target_points(ep, saved)
    actions = [r["action"] for r in ep["rows"]]
    model.greedy = CNNInference(model.online, "cuda")
    memo = {}
    points = []
    with model.wrapper(model.protocol.make_env()) as env:
        env.reset(seed=ep["seed"])
        g = env.unwrapped._game

        def greedy(state):
            key = state.board.tobytes(), state.direction
            if key not in memo:
                memo[key] = model.greedy(env.observation(dict(board=state.board, direction=state.direction)))
            return memo[key]

        for i, a in enumerate(actions):
            if i in marks:
                before = signature(g)
                point = snapshot(g)
                r = ep["rows"][i]
                if r["free"] != point["spatial"]["free"] or r["tail"] != point["spatial"]["tail"]:
                    raise ValueError("Flood fill disagrees with reference")
                if i in saved:
                    source, archived = saved[i]
                    if any(json.loads(json.dumps(v)) != archived[k] for k, v in point.items()):
                        raise ValueError("Archive state mismatch")
                    forks = archived["branches"]
                    if forks[a]["actions"] != actions[i:i+50]:
                        raise ValueError("Saved M0 mismatch")
                else:
                    source = "new"
                    forks = phase904.intervene(g, actions[i:i+50], greedy)
                for j, b in enumerate(forks):
                    b["post"] = after(g, j)
                    if (b["post"] is None) != b["immediate"]:
                        raise ValueError("Fork collision mismatch")
                if signature(g) != before:
                    raise ValueError("Source changed")
                points.append(dict(**point, tags=marks[i], source=source, branches=forks, raw=a, q=r["q"]))
            g.advance(Action(a))
        if g.end_reason != ep["end"]:
            raise ValueError("M0 changed")
    ep["points"] = points


@torch.no_grad()
def run(p, pilot):
    design = manifest()
    PUBLIC.mkdir(exist_ok=True, parents=True)
    if pilot:
        write_json(ROOT/"design.json", design)
    elif design != read(ROOT/"design.json") or not read(ROOT/"pilot.json")["speed"]:
        raise ValueError("Pilot design changed")
    trials = design["trials"]
    total = sum(t["steps"] for t in trials)
    if pilot:
        trials = trials[::5]
    refs = [read(Path(t["refs"]))[:3 if pilot else 50] for t in trials]
    goal = sum(r["steps"] for group in refs for r in group)
    count = done = forks = reused = 0
    usage = []
    start = perf_counter()
    for j, (t, group) in enumerate(zip(trials, refs, strict=True)):
        condition, name = t["condition"], t["name"]
        p.stage("pilot" if pilot else "evaluation", trial=f"{condition} {name}", seed=t["seed"],
                unit="手", method="M0 · 退路と循環", transitions=done, total_transitions=goal,
                trial_steps=0, trial_total=sum(r["steps"] for r in group), done_trials=j,
                total_trials=len(trials), evaluated=count, total_evaluations=sum(map(len, refs)))
        ready(p, j == 0)
        model = load_model(condition, name)
        if condition == "P2":
            trace = phase905.traces(name)
            periodic = stream(phase904.ROOT/f"{name}.jsonl.gz")
            close = stream(phase905.ROOT/f"{name}.jsonl.gz")
        dest = path_for(t, pilot)
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        trial = 0
        with gzip.open(tmp, "wt", compresslevel=2, encoding="utf-8") as f:
            for ref in group:
                ready(p)
                ep = original(t, model, ref, next(trace) if condition == "P2" else None)
                saved = archive_points(ep, next(periodic), next(close)) if condition == "P2" else {}
                branch(ep, model, saved)
                f.write(json.dumps(ep, separators=(",", ":"), allow_nan=False)+"\n")
                count += 1
                trial += ep["steps"]
                done += ep["steps"]
                forks += 3*len(ep["points"])
                reused += 3*sum(pt["source"] != "new" for pt in ep["points"])
                usage.append(dict(condition=condition, name=name, seed=ref["seed"], **resources("cuda")))
                speed = done/(perf_counter()-start)
                p.update(evaluated=count, trial_steps=trial, transitions=done, counterfactual=forks,
                         speed=speed, remaining_s=(goal-done)/speed, latest_score=ep["score"],
                         detail=f"{count} 件 · {done:,}/{goal:,} 手 · {forks:,} 分岐 · {speed:.0f} 手/秒")
        os.replace(tmp, dest)
        if condition == "P2":
            trace.close()
            periodic.close()
            close.close()
        del model
        p.update(done_trials=j+1)
        print(condition, name, count, done, forks, reused, flush=True)
    elapsed = perf_counter()-start
    result = dict(episodes=count, steps=done, branches=forks, reused=reused, seconds=elapsed,
                  speed=done/elapsed, estimate_s=total*elapsed/done, total=total,
                  min_commit=min(u["commit_free_mib"] for u in usage),
                  rss=max(u["rss_mib"] for u in usage), vram=max(u["vram_used_mib"] for u in usage))
    key = "pilot" if pilot else "run"
    write_json(ROOT/f"{key}-resources.json", usage)
    write_json(ROOT/f"{key}.json", result)
    write_json(PUBLIC/"design.json", design)
    print(result, flush=True)
    p.wait("軌跡と分岐の照合完了", "次の工程へ")


def entries(ep):
    return {i-1 for i, r in enumerate(ep["rows"]) if i and r["lost"] and ep["rows"][i-1]["length"] >= 30}


def merge(ep, extra):
    if (ep["name"], ep["condition"], ep["seed"]) != (extra["name"], extra["condition"], extra["seed"]):
        raise ValueError("Supplement mismatch")
    existing = {pt["steps"] for pt in ep["points"]}
    wanted = entries(ep)
    added = [pt["steps"] for pt in extra["points"]]
    if len(set(added)) != len(added) or set(added) != wanted-existing:
        raise ValueError("Missing or duplicate decision forks")
    for pt in ep["points"]:
        if pt["steps"] in wanted:
            pt["tags"].append("entry")
    ep["points"].extend(extra["points"])
    return ep


@torch.no_grad()
def extend(p):
    """Check the decision entering each static disconnection, computing only the missing triples."""
    design = manifest()
    if design != read(ROOT/"design.json"):
        raise ValueError("Archive changed")
    p.stage("evaluation", detail="退路が途切れる直前の初手を照合", evaluated=0, total_evaluations=750)
    start = perf_counter()
    count = added = existing = 0
    path = ROOT/"entry.jsonl.gz"
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as out:
        for j, t in enumerate(design["trials"]):
            ready(p, j == 0)
            model = load_model(t["condition"], t["name"])
            for ep in stream(path_for(t)):
                ready(p)
                wanted = entries(ep)
                missing = wanted-{pt["steps"] for pt in ep["points"]}
                existing += len(wanted)-len(missing)
                if missing:
                    branch(ep, model, {}, marks={i:["entry"] for i in missing})
                data = {k:ep[k] for k in ("name", "condition", "seed")}
                data["points"] = ep["points"] if missing else []
                out.write(json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n")
                added += len(missing)
                count += 1
                speed = count/(perf_counter()-start)
                p.update(evaluated=count, trial=f"{t['condition']} {t['name']}", seed=t["seed"],
                         detail=f"退路喪失前 {count}/750 件 · 追加 {added*3} 分岐 · {speed:.1f} 件/秒",
                         counterfactual=read(ROOT/"run.json")["branches"]+3*added,
                         remaining_s=(750-count)/speed)
            del model
    os.replace(tmp, path)
    write_json(ROOT/"entry.json", dict(episodes=count, added=3*added, overlap=3*existing,
                                      seconds=perf_counter()-start))
    p.wait("退路喪失直前の照合完了", "統合集計へ")


def merged_episodes():
    for ep, extra in zip(episodes(), stream(ROOT/"entry.jsonl.gz"), strict=True):
        yield merge(ep, extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "sample", "entry", "report", "replay"))
    stage = parser.parse_args().stage
    with Progress(ROOT, "9.0.6", resume=(ROOT/"status.json").exists()) as p, configure("cuda", 1):
        if stage in ("pilot", "sample"):
            run(p, stage == "pilot")
        elif stage == "entry":
            extend(p)
        elif stage == "report":
            from .phase906_report import publish
            publish(p)
        else:
            from .phase906_media import publish
            publish(p)


if __name__ == "__main__":
    main()
