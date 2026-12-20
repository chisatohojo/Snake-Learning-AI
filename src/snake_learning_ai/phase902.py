"""Single-action interventions in exact copies of a recorded internal Snake game."""
from collections import deque
from copy import deepcopy
import gzip
import json
import os
from time import time

import numpy as np
import torch

from .diagnostics import COLLISIONS, GRID
from .game import FOOD, Action
from .phase3 import read
from .phase52_analysis import describe, play
from .phase901 import START, END, ROOT, LAGS, HORIZONS, NAMES, SEEDS, agent, available
from .planning import WALL, SnakeState
from .protocol import load_protocol
from .training import resources, write_json

BRANCH = ROOT/"branches"
LIMIT = max(HORIZONS)


def food_xy(game):
    found = np.flatnonzero(game.board.ravel() == FOOD)
    if not len(found):
        return None
    y, x = divmod(int(found[0]), game.config.width)
    return x, y


def signature(game):
    """Include hidden game fields, the board and the entire independent apple RNG."""
    return (tuple(game.snake), game.direction, game.board.tobytes(), game.info(),
            deepcopy(game.rng.bit_generator.state))


def space(game, *, cells=False):
    """Static empty-space component. Tail is a possible endpoint, never a corridor."""
    head, *body = map(GRID.index, game.snake)
    obstacles = set(body)
    seen = {head}
    todo = deque([head])
    tail = False
    while todo:
        i = todo.popleft()
        for j in GRID.neighbors[i]:
            if j == WALL or j in seen:
                continue
            if j == body[-1]:
                tail = True
            if j not in obstacles:
                seen.add(j)
                todo.append(j)
    seen.remove(head)
    free = len(seen)
    hidden = game.board.size-len(game.snake)-free
    food = food_xy(game)
    result = dict(free=free, blocked=hidden, split=hidden > 0, tail=tail,
                  food=GRID.index(food) in seen if food else None)
    if cells:
        result["cells"] = sorted(seen)
    return result


def snapshot(game):
    return dict(steps=game.steps, body=list(game.snake), head=game.snake[0], tail=game.snake[-1],
                length=len(game.snake), direction=game.direction, apple=food_xy(game),
                hunger=game.steps_without_food, rng=deepcopy(game.rng.bit_generator.state),
                spatial=space(game))


def order(q):
    return sorted(range(3), key=lambda i: (-q[i], i))


def survived(steps, end, horizon):
    # A timeout at the horizon has exhausted play. A win is reported separately.
    return steps > horizon or (steps == horizon and end == "horizon")


def rollout(original, action, policy, *, frames=None):
    """The forced action is step 1 of 100. Every later decision is greedy M0."""
    game = deepcopy(original)
    foods = 0
    seen = {(tuple(game.snake), game.direction): 0}
    repeat = period = None
    actions = []
    for t in range(1, LIMIT+1):
        move = action if t == 1 else policy(game)
        actions.append(move)
        event = game.advance(Action(move))
        if t == 1:
            hit = event == "collision"
            after = None if hit else space(game)
        if event == "food":
            foods += 1
            seen.clear()
        if event != "collision":
            key = (tuple(game.snake), game.direction)
            if key in seen and repeat is None:
                repeat, period = t, t-seen[key]
            seen[key] = t
        if frames is not None:
            frames.append(frame(game))
        if game.end_reason is not None:
            break
    end = game.end_reason or "horizon"
    trapped = False
    if end in COLLISIONS:
        state = SnakeState(tuple(map(GRID.index, game.snake)), game.direction)
        apple = GRID.index(food_xy(game))
        trapped = all(state.advance(GRID, a, apple) is None for a in range(3))
    return dict(action=action, actions=actions, immediate=hit, after=after, trapped=trapped,
                steps=t, survival=game.survival_steps-original.survival_steps,
                food=foods, repeat=repeat, period=period, end=end,
                won=end == "board_filled", censored=end == "horizon",
                **{f"alive_{h}": survived(t, end, h) for h in HORIZONS}), game


def frame(game):
    return dict(head=GRID.index(game.snake[0]), body=list(map(GRID.index, game.snake)),
                apple=GRID.index(food_xy(game)) if food_xy(game) else None, direction=game.direction,
                end=game.end_reason, **space(game, cells=True))


def examine(game, lag, q, expected, terminal, policy):
    before = signature(game)
    raw = expected[0]
    ranks = order(q)
    if ranks[0] != raw or len(expected) != lag+1:
        raise ValueError("Incorrect collision cursor or greedy decision")
    outcomes = []
    for action in range(3):
        result, clone = rollout(game, action, policy)
        if action == raw and (result["actions"] != expected or signature(clone) != terminal):
            raise ValueError("Original branch failed to reproduce action suffix, RNG or terminal state")
        result.update(rank=ranks.index(action)+1, q=q[action], actual=action == raw,
                      beyond=survived(result["steps"], result["end"], lag+1))
        outcomes.append(result)
    if before != signature(game):
        raise ValueError("A branch modified its source")
    baseline = outcomes[raw]
    if baseline["survival"] != lag:
        raise ValueError("Wrong baseline survival")
    for r in outcomes:
        r.update(delta=r["survival"]-lag, gain=r["food"]-baseline["food"])
    return dict(lag=lag, **snapshot(game), q=q, raw=raw,
                safe=sum(not r["immediate"] for r in outcomes), branches=outcomes)


@torch.inference_mode()
def episode(model, env, reference):
    seed = reference["seed"]
    trace = play(model, env, seed, "M0")
    summary = describe(trace, "R0")
    if any(reference[k] != value for k, value in summary.items()):
        raise ValueError(f"Wrong M0 replay {model.name}/{seed}")
    terminal = signature(env.unwrapped._game)
    result = dict(name=model.name, step=model.steps, seed=seed, length=trace["length"],
                  score=trace["food_eaten"], steps=trace["steps"], end=trace["end_reason"],
                  cycle=reference["cycle_period"], digest=reference["digest"], points=[])
    if trace["end_reason"] not in COLLISIONS:
        return result

    def policy(g):
        obs = env.observation(dict(board=g.board, direction=g.direction))
        return model.greedy(obs)

    env.reset(seed=seed)
    game = env.unwrapped._game
    actions = trace["actions"]
    for i, action in enumerate(actions):
        lag = len(actions)-i-1
        if lag in LAGS:
            point = examine(game, lag, trace["q"][i], actions[i:], terminal, policy)
            result["points"].append(point)
        game.advance(Action(action))
    if signature(game) != terminal:
        raise ValueError("Branch simulation changed the source trajectory")
    result["points"].reverse()
    result["missing"] = [lag for lag in LAGS if lag >= len(actions)]
    return result


def stream():
    for step in (START, END):
        for name in NAMES:
            with gzip.open(BRANCH/f"{name}-{step}.jsonl.gz", "rt", encoding="utf8") as f:
                for line in f:
                    yield json.loads(line)


def analyze(p):
    BRANCH.mkdir(parents=True, exist_ok=True)
    refs = read(ROOT/"episodes.json")
    seeds = list(load_protocol().seeds("comparison"))
    count = points = collisions = 0
    usage = []
    start = time()
    for step in (START, END):
        for name in NAMES:
            p.stage("aggregation", trial=name, seed=SEEDS[name[-1]],
                    method=f"9.0.2 反実仮想 {count:,}/1,000", counterfactual=count,
                    detail=f"{name} · {step:,} · 元の行動列と全分岐の照合")
            if not available(p):
                return
            path = BRANCH/f"{name}-{step}.jsonl.gz"
            expected = [r for r in refs if r["policy"] == name and r["transition"] == step
                        and r["evaluation"] == "M0"]
            if [r["seed"] for r in expected] != seeds:
                raise ValueError("Unexpected M0 reference set")
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                model = agent(name, "cuda", step)
                with model.wrapper(model.protocol.make_env()) as env, gzip.open(
                        tmp, "wt", encoding="utf8", compresslevel=3) as handle:
                    for i, row in enumerate(expected):
                        if not available(p):
                            return
                        record = episode(model, env, row)
                        handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")
                        p.update(counterfactual=count+i+1, method=f"9.0.2 反実仮想 {count+i+1:,}/1,000",
                                 detail=f"{name} · {step:,} · {i+1}/100 · 元行動の再現と非干渉を照合")
                        if i % 10 == 0:
                            usage.append(dict(processed=count+i+1, **resources("cuda")))
                del model
                os.replace(tmp, path)
            with gzip.open(path, "rt", encoding="utf8") as handle:
                for line, ref in zip(handle, expected, strict=True):
                    record = json.loads(line)
                    hit = record["end"] in COLLISIONS
                    valid = [k for k in LAGS if k < record["steps"]] if hit else []
                    if (record["seed"] != ref["seed"] or record["digest"] != ref["digest"]
                            or [r["lag"] for r in record["points"]] != valid):
                        raise ValueError("Misaligned diagnostic result")
                    points += len(valid)
                    collisions += hit
                    count += 1
            print(step, name, count, collisions, points, flush=True)
    write_json(BRANCH/"summary.json", dict(episodes=count, collisions=collisions, points=points,
                                          branches=points*3, seconds=time()-start, resources=usage))
    p.update(counterfactual=count, method="9.0.2 反実仮想 1,000/1,000")
    p.wait("分岐検証完了", "分析集計・再生素材へ")
