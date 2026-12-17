"""Reconstruct frames from version-1 replays and export offline inspection material."""
import argparse
import json
from importlib.resources import files
from statistics import median

import numpy as np
import torch

from .diagnostics import GRID, device_for, records, trace
from .failure_report import LABELS, PUBLIC
from .game import FOOD
from .phase3 import Agent, configure, model_steps
from .phase4 import DESIGN, ROOT, model_path, trials
from .planning import SnakeState
from .protocol import load_protocol
from .replay import Replay
from .training_report import write_csv


def examples(method):
    rows = [r for name in trials(method) for r in records(name, "development")]
    for alternative, label in ((False, "forced"), (True, "alternative")):
        candidates = [r for r in rows if r["windows"] and bool(r["windows"][0]["safe"]) == alternative
                      and r["steps"] >= 20 and r["end_reason"] == "self_collision"]
        if candidates:
            center = median(r["food_eaten"] for r in candidates)
            yield label, min(candidates, key=lambda r: (abs(r["food_eaten"] - center), r["seed"], r["policy"]))
    if any(r["windows"] for r in rows):
        yield "long", max((r for r in rows if r["windows"]), key=lambda r: r["survival_steps"])
    timed_out = [r for r in rows if r["end_reason"] == "no_food_limit"]
    if timed_out:
        yield "timeout", max(timed_out, key=lambda r: r["steps"])


def frames(row):
    result = []
    protocol = load_protocol()
    with protocol.make_env() as env:
        _, info = env.reset(seed=row["seed"])
        game = env.unwrapped._game
        for i, action in enumerate(row["actions"]):
            state = SnakeState(tuple(map(GRID.index, game.snake)), game.direction)
            food = int(np.flatnonzero(game.board.ravel() == FOOD)[0])
            legal = sum(1 << a for a in range(3) if state.advance(GRID, a, food) is not None)
            result.append([state.body[0], food, state.direction, info["food_eaten"], action, legal,
                           *[round(q, 6) for q in row["q"][i]]])
            _, _, done, truncated, info = env.step(action)
            if info["food_eaten"] != row["scores"][i] or (done or truncated) != (i == row["steps"] - 1):
                raise ValueError("Invalid replay trajectory")
        if any(info[k] != row[k] for k in ("end_reason", "survival_steps", "food_eaten")):
            raise ValueError("Invalid replay outcome")
    return result


def save_clip(folder, row, kind, step=1_000_000):
    filename = f"{row['policy']}-{kind}-{step:07d}.json"
    replay = Replay(row["seed"], load_protocol().config, tuple(row["actions"]))
    path = folder / "replays" / filename
    replay.save(path)
    if Replay.load(path) != replay:
        raise ValueError("Replay serialization failed")
    meta = dict(trial=row["policy"], category=kind, transition=step, seed=row["seed"],
                score=row["food_eaten"], steps=row["steps"], end=row["end_reason"],
                file=f"replays/{filename}")
    return dict(**meta, windows=row["windows"], frames=frames(row))


def export(folder, clips):
    template = files("snake_learning_ai").joinpath("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(clips, separators=(",", ":"), allow_nan=False)
    (folder / "viewer.html").write_text(template.replace("__CLIPS__", data), encoding="utf-8")
    write_csv(folder / "clips.csv", [{k: v for k, v in r.items() if k not in ("windows", "frames")} for r in clips])


def publish(initial):
    methods = ["O1", "A"] if initial else list(LABELS)
    clips = []
    for method in methods:
        for kind, row in examples(method):
            clips.append(save_clip(PUBLIC, row, kind))
    if initial:
        export(PUBLIC, clips)
        return
    library = ROOT / "video"
    seed = DESIGN["replay_seed"]
    if seed not in load_protocol().seeds("development"):
        raise ValueError("Expected a development seed")
    for clip in clips:
        replay = Replay.load(PUBLIC / clip["file"])
        replay.save(library / clip["file"])
    featured = list(clips)
    with configure("cuda", 1):
        for method in methods:
            device = device_for(method)
            torch.use_deterministic_algorithms(device == "cuda")
            for name in trials(method):
                expected = next(r for r in records(name, "development") if r["seed"] == seed)
                for step in model_steps():
                    agent = Agent(model_path(name, step), device)
                    if agent.name != name or agent.steps != step:
                        raise ValueError("Model identity mismatch")
                    with agent.wrapper(agent.protocol.make_env()) as env:
                        row = trace(agent, env, seed)
                    if step == 1_000_000 and (expected["actions"] != row["actions"] or expected["q"] != row["q"]):
                        raise ValueError("Model replay mismatch")
                    clip = save_clip(library, row, "stage", step)
                    clips.append(clip)
                    if name.endswith("-A") and step in (10000, 500000, 1000000):
                        Replay.load(library / clip["file"]).save(PUBLIC / clip["file"])
                        featured.append(clip)
                print(name, "12 clips", flush=True)
    export(PUBLIC, featured)
    export(library, clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", action="store_true")
    publish(parser.parse_args().initial)
