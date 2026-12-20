"""Phase 9.0.4: read-only, periodic samples and single-action forks of P2."""
import argparse
from collections import deque
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .cnn import CNNInference
from .diagnostics import COLLISIONS
from .game import Action, SnakeGame, GameConfig, FOOD, HEAD, BODY
from .phase3 import configure, read
from .phase51_analysis import check_reference
from .phase63_media import record
from .phase90 import fingerprint
from .phase902 import signature, snapshot
from .phase903 import END, NAMES, SEEDS, THRESHOLD, agent, weights, available, ROOT as P2
from .phase903_eval import risks, target, stream
from .progress import Progress
from .protocol import load_protocol
from .training import resources, write_json

ROOT = Path("outputs/phase9_0_4")
PUBLIC = Path("docs/phase9_0_4-results")
HORIZONS = (10, 50)
LIMIT = 50
INTERVAL = 20
SALT = 904
NEAR = .2


def offset(name, seed):
    rng = np.random.default_rng(np.random.SeedSequence([SALT, SEEDS[name[-1]], seed]))
    return int(rng.integers(INTERVAL))


def design():
    seeds = list(load_protocol().seeds("development"))
    if seeds != list(range(1000000, 1000050)):
        raise ValueError("Unexpected development split")
    schedule = []
    hashes = {}
    for name in NAMES:
        path = weights(name, END)
        refs = path.parents[1]/f"development-{END}"/"episodes.json"
        for src in (path, refs, P2/"branches"/f"{name}.jsonl.gz", P2/"diagnostics"/f"{name}.npz"):
            hashes[src.as_posix()] = fingerprint(src)
        for seed, ref in zip(seeds, read(refs), strict=True):
            if (ref["seed"], ref["policy"]) != (seed, name):
                raise ValueError("Unexpected P2 reference")
            start = offset(name, seed)
            schedule.append(dict(name=name, seed=seed, start=start,
                                 points=len(range(start, ref["steps"], INTERVAL))))
    return dict(base="7e0546a71588e33759801845d9fbddfcc8ec0cd5", split="development", seeds=SEEDS,
                schedule=schedule, salt=SALT, interval=INTERVAL, limit=LIMIT, threshold=THRESHOLD,
                quantile=NEAR, gap="top two of all three Qs; per cohort and training seed, eligible states",
                eligible="at least two non-immediate actions", ties="0.5 pairs, index for argmax/argmin",
                hashes=hashes, horizons=list(HORIZONS), calibration_bins=10)


def rebuild(point):
    """Reconstruct the pre-action game from an archived, validated spatial snapshot."""
    g = SnakeGame(GameConfig(), np.random.default_rng(0))
    g.snake = deque(map(tuple, point["body"]))
    g.direction = point["direction"]
    g.rng.bit_generator.state = point["rng"]
    g.steps = g.survival_steps = point["steps"]
    g.steps_without_food = point["hunger"]
    g.board.fill(0)
    for x, y in g.snake:
        g.board[y, x] = BODY
    x, y = g.snake[0]
    g.board[y, x] = HEAD
    x, y = point["apple"]
    g.board[y, x] = FOOD
    return g


def fork(game, first, policy):
    clone = deepcopy(game)
    moves = []
    for i in range(LIMIT):
        action = first if i == 0 else policy(clone)
        clone.advance(Action(action))
        moves.append(action)
        if clone.end_reason:
            break
    reason = clone.end_reason or "horizon"
    t = len(moves)
    collision = t if reason in COLLISIONS else None
    return dict(action=first, actions=moves, steps=t, end=reason, collision=collision,
                immediate=collision == 1, survival=clone.survival_steps-game.survival_steps,
                food=len(clone.snake)-len(game.snake),
                **{f"y{h}": target(t, reason, h) for h in HORIZONS}), clone


def intervene(game, actions, policy):
    before = signature(game)
    ends = []
    for a in range(3):
        result, clone = fork(game, a, policy)
        if a == actions[0]:
            if result["actions"] != actions[:LIMIT]:
                raise ValueError("Greedy sequence did not reproduce")
            expected = deepcopy(game)
            for move in actions[:LIMIT]:
                expected.advance(Action(move))
            if signature(expected) != signature(clone):
                raise ValueError("Greedy branch state mismatch")
        ends.append(result)
    if signature(game) != before:
        raise ValueError("A fork changed the original game")
    return ends


@torch.no_grad()
def sample(model, ref, entry, saved):
    seed = entry["seed"]
    row, hidden = record(model, seed)
    check_reference(row, ref)
    actions = row["actions"]
    prob = risks(model, hidden)
    q = np.asarray(row["q"])
    np.testing.assert_array_equal(actions, saved[:, 4])
    np.testing.assert_array_equal(q.max(1), saved[:, 7])
    np.testing.assert_allclose(prob[np.arange(len(q)), :, actions], saved[:, 5:7], rtol=0, atol=1e-6)
    points = []
    model.greedy = CNNInference(model.online, model.device)
    with model.wrapper(model.protocol.make_env()) as env:
        env.reset(seed=seed)
        game = env.unwrapped._game

        def greedy(g):
            return model.greedy(env.observation(dict(board=g.board, direction=g.direction)))

        for i, a in enumerate(actions):
            if i % INTERVAL == entry["start"]:
                points.append(dict(**snapshot(game), q=row["q"][i], risk=prob[i].tolist(), raw=a,
                                   branches=intervene(game, actions[i:i+LIMIT], greedy)))
            game.advance(Action(a))
    if game.end_reason != ref["end_reason"] or len(points) != entry["points"] or game.steps != ref["steps"]:
        raise ValueError("Replay or sample size changed")
    return dict(entry, actions=actions, points=points, end=game.end_reason)


def archive():
    """Replay archived actions up to the same 50-step cap for survival and food."""
    for ep in stream():
        for pt in ep["points"]:
            game = rebuild(pt)
            for i, old in enumerate(pt["branches"]):
                moves = iter(old["actions"][1:])
                r, _ = fork(game, i, lambda _: next(moves))
                if (r["actions"] != old["actions"][:LIMIT] or r["immediate"] != old["immediate"]
                        or (old["steps"] <= LIMIT and (r["end"], r["food"]) != (old["end"], old["food"]))):
                    raise ValueError("Corrupt archived branch")
                pt["branches"][i] = r
        yield ep


def normal():
    for name in NAMES:
        with gzip.open(ROOT/f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def run(p, pilot):
    manifest = design()
    if pilot:
        write_json(ROOT/"design.json", manifest)
    elif manifest != read(ROOT/"design.json") or read(ROOT/"pilot.json")["speed"] <= 0:
        raise ValueError("Design, models or source logs changed")
    schedule = manifest["schedule"]
    total = sum(s["points"]*3 for s in schedule)
    if pilot:
        schedule = schedule[:5]
    goal = sum(s["points"]*3 for s in schedule)
    usage = []
    done = count = 0
    begin = perf_counter()
    for i, name in enumerate(NAMES):
        entries = [e for e in schedule if e["name"] == name]
        if not entries:
            continue
        if not available(p, 1024):
            return
        p.stage("pilot" if pilot else "evaluation", trial=name, seed=SEEDS[name[-1]], done_trials=i,
                total_trials=1 if pilot else 5, unit="分岐", method="P2 · M0 反実仮想",
                transitions=done, total_transitions=goal, trial_steps=0,
                trial_total=sum(e["points"]*3 for e in entries), evaluated=count, total_evaluations=len(schedule))
        model = agent(name, "cuda", END)
        folder = weights(name, END).parents[1]
        refs = read(folder/f"development-{END}"/"episodes.json")
        saved = np.load(P2/"diagnostics"/f"{name}.npz")["states"]
        path = ROOT/("pilot.jsonl.gz" if pilot else f"{name}.jsonl.gz")
        tmp = path.with_suffix(".tmp")
        trial = 0
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
            for entry, ref in zip(entries, refs[:len(entries)], strict=True):
                if not available(p):
                    return
                ep = sample(model, ref, entry, saved[saved[:, 0] == ref["seed"]])
                f.write(json.dumps(ep, separators=(",", ":"), allow_nan=False)+"\n")
                done += entry["points"]*3
                trial += entry["points"]*3
                count += 1
                speed = done/(perf_counter()-begin)
                eta = (goal-done)/speed
                usage.append(dict(processed=done, **resources("cuda")))
                p.update(transitions=done, counterfactual=done, trial_steps=trial, evaluated=count,
                         speed=speed, remaining_s=eta, detail=f"{done:,}/{goal:,} 分岐 · {speed:.1f} 分岐/秒 · 残り約 {eta:.0f} 秒")
        os.replace(tmp, path)
        p.update(done_trials=i+1)
        del model
        print(name, done, "branches", flush=True)
    elapsed = perf_counter()-begin
    result = dict(seconds=elapsed, speed=done/elapsed, estimate_s=total*elapsed/done, total=total,
                  episodes=count, branches=done, min_commit=min(r["commit_free_mib"] for r in usage),
                  rss=max(r["rss_mib"] for r in usage), vram=max(r["vram_used_mib"] for r in usage))
    write_json(ROOT/("pilot.json" if pilot else "run.json"), result)
    write_json(ROOT/("pilot-resources.json" if pilot else "resources.json"), usage)
    print(result, flush=True)
    p.wait("分岐と元行動の再現照合完了", "次の工程へ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "sample", "report", "replay"))
    mode = parser.parse_args().stage
    with Progress(ROOT, "9.0.4", resume=(ROOT/"status.json").exists()) as p, configure("cuda", 1):
        if mode in ("pilot", "sample"):
            run(p, mode == "pilot")
        elif mode == "report":
            from .phase904_report import publish
            publish(p)
        else:
            from .phase904_media import publish
            publish(p)
    if "コミット" in (p.state.get("waiting_reason") or ""):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
