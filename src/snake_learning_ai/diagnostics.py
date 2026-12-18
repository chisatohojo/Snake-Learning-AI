"""Read-only failure analysis. Planning is performed only after the last action."""
import argparse
import gzip
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .cnn import CNNInference
from .game import FOOD
from .phase3 import Agent, configure, read
from .phase4 import DESIGN, ROOT, location, model_path, trials
from .planning import SnakeState, escape_path, grid_geometry, reachable_cells, shortest_path
from .protocol import load_protocol

GRID = grid_geometry(20, 20)
LOOKBACKS = DESIGN["lookbacks"]
BANDS = ("3-9", "10-19", "20-29", "30-39", "40+")
COLLISIONS = ("self_collision", "wall_collision")


def inspect_state(grid, state, food):
    """Compare three immediate successors with one static shortest food route."""
    safe = [a for a in range(3) if state.advance(grid, a, food) is not None]
    path = shortest_path(grid, state.body[0], state.direction, food, set(state.body))
    retreat = None
    if path:
        grown = state
        for action in path:
            grown = grown.advance(grid, action, food)
        retreat = escape_path(grid, grown) is not None
    return dict(body=state.body, direction=state.direction, food=food, safe=safe,
                free=reachable_cells(grid, state) - 1, tail=escape_path(grid, state) is not None,
                food_steps=len(path) if path else None, food_first=int(path[0]) if path else None,
                post_food_tail=retreat)


def choose(agent, obs):
    action = agent.greedy(obs)
    if isinstance(agent.greedy, CNNInference):
        q = agent.greedy.last_q[0].tolist()
    else:
        q = agent.online(torch.from_numpy(obs).to(agent.device)).tolist()
    if action != int(np.argmax(q)) or not np.isfinite(q).all():
        raise ValueError("Invalid policy output")
    return action, q


@torch.inference_mode()
def trace(agent, env, seed, *, decision=None):
    obs, info = env.reset(seed=seed)
    game = env.unwrapped._game
    recent = deque(maxlen=max(LOOKBACKS))
    moves = [0] * len(BANDS)
    actions, values, scores = [], [], []
    while True:
        action, q = choose(agent, obs)
        if decision is not None:
            action = decision(obs, action, q, game)
        body = tuple(map(GRID.index, game.snake))
        food = int(np.flatnonzero(game.board.ravel() == FOOD)[0])
        recent.append((SnakeState(body, game.direction), food, game.steps_without_food))
        moves[min(len(body) // 10, 4)] += 1
        actions.append(action)
        values.append(q)
        obs, _, done, truncated, info = env.step(action)
        scores.append(info["food_eaten"])
        if done or truncated:
            break
    windows = []
    if info["end_reason"] in COLLISIONS:
        for lag in LOOKBACKS:
            if lag > len(recent):
                continue
            state, food, hunger = recent[-lag]
            snap = inspect_state(GRID, state, food)
            snap.update(lag=lag, steps_without_food=hunger, action=actions[-lag], q=values[-lag])
            if (snap["action"] not in snap["safe"]) != (lag == 1):
                raise ValueError("Diagnostic and actual collision disagree")
            windows.append(snap)
    return dict(policy=agent.name, seed=seed, **{key: info[key] for key in (
        "length", "end_reason", "steps", "survival_steps", "food_eaten", "won", "occupancy")},
        moves=moves, actions=actions, q=values, scores=scores, windows=windows)


def source_for(name, split):
    if split not in ("development", "comparison"):
        raise ValueError("Protected seed split")
    folder = location(name)
    if split == "development" and name in ("DDQN-A", "DDQN-B", "DDQN-C"):
        folder = Path("outputs/phase2") / name
    return folder / f"{split}-1000000" / "episodes.json"


def device_for(method):
    if method in ("A", "O1"):
        return "cuda" if method == "A" else "cpu"
    return read(ROOT / "training.json")["settings"]["devices"][method]


def trace_file(name, split):
    return ROOT / "diagnostics" / split / f"{name}.jsonl.gz"


def records(name, split):
    with gzip.open(trace_file(name, split), "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def diagnose(method, split):
    device = device_for(method)
    torch.use_deterministic_algorithms(device == "cuda")
    for name in trials(method):
        expected = read(source_for(name, split))
        if [r["seed"] for r in expected] != list(load_protocol().seeds(split)):
            raise ValueError("Unexpected evaluation seeds")
        agent = Agent(model_path(name), device)
        dest = trace_file(name, split)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with agent.wrapper(agent.protocol.make_env()) as env, gzip.open(
                tmp, "wt", encoding="utf-8", compresslevel=2) as stream:
            for row in expected:
                result = trace(agent, env, row["seed"])
                if any(result[key] != row[key] for key in result.keys() & row.keys()):
                    raise ValueError(f"Evaluation changed for {name}, {row['seed']}")
                stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        os.replace(tmp, dest)
        print(name, split, len(expected), "matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["initial", "new", "fixed"])
    stage = parser.parse_args().stage
    with configure("cuda", 1):
        if stage == "fixed":
            if not (ROOT / "evaluated.json").exists():
                parser.error("Complete the fixed evaluation first")
            for key in ("A", "B", "C"):
                diagnose(key, "comparison")
        else:
            for key in (("O1", "A") if stage == "initial" else ("B", "C")):
                diagnose(key, "development")
