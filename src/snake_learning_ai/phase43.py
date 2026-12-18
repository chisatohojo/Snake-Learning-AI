"""Exploratory action-selection experiment. Only development seeds enter this module."""
import gzip
import json
import os
from collections import Counter

import torch

from .diagnostics import GRID, records, trace
from .phase3 import Agent, configure, read
from .phase4 import trials
from .phase42 import END, ROOT, START, weights
from .planning import TURNS, WALL, safe_moves
from .protocol import load_protocol

GROUPS = {"CNN-1M": (trials("A"), START), "Wide-1M": (trials("C"), START), "Wide-2M": (trials("C"), END)}
MODES = ("M0", "M1", "M2")
ASSIST = ROOT / "assistance"
ALL = 0b111


def board_mask(obs):
    """M1 input is strictly the O2 tensor. Body includes the unmarked tail."""
    head = int(obs[0].argmax())
    direction = int(obs[3:, 0, 0].argmax())
    body = obs[1].ravel()
    mask = 0
    for a, turn in enumerate(TURNS):
        cell = GRID.neighbors[head][(direction + turn) % 4]
        if cell != WALL and not body[cell]:
            mask |= 1 << a
    return mask


def exact_mask(game):
    moves = safe_moves(GRID, game.board, GRID.index(game.snake[0]), game.direction, GRID.index(game.snake[-1]))
    return sum(1 << a for a, _ in moves)


def pick(q, mask):
    """Stable tie break by relative action index, including zero-mask fallback."""
    return max((a for a in range(3) if (mask or ALL) & (1 << a)), key=q.__getitem__)


class Decisions:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.masks = []
        self.counts = Counter()

    def __call__(self, obs, raw, q, game):
        if self.mode == "M1":
            mask = board_mask(obs)
        elif self.mode == "M2":
            mask = exact_mask(game)
        else:
            mask = ALL
        action = raw if self.mode == "M0" else pick(q, mask)
        # Privileged diagnostics are computed after fixing the decision.
        truth = mask if self.mode == "M2" else exact_mask(game)
        if self.mode == "M1" and mask & ~truth:
            raise ValueError("O2-only mask admitted a collision")
        self.masks.append(mask)
        c = self.counts
        if mask == 0:
            c["fallback"] += 1
        if not truth:
            c["forced"] += 1
        if self.mode == "M1" and truth & ~mask:
            c["tail_excluded"] += 1
            if truth & ~mask & (1 << raw):
                c["tail_top"] += 1
            if not mask:
                c["tail_only"] += 1
        unsafe = not (truth & (1 << raw))
        if unsafe:
            c["raw_unsafe"] += 1
        if raw != action:
            c["changed"] += 1
            c[f"from_{raw}_to_{action}"] += 1
            c["prevented" if unsafe else "safe_redirect"] += 1
        if not truth & (1 << action):
            c["avoidable" if truth else "unavoidable"] += 1
        return action


def trace_path(group, name, mode):
    return ASSIST / group / f"{name}-{mode}.jsonl.gz"


def rows(group, name, mode):
    with gzip.open(trace_path(group, name, mode), "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def episode(agent, env, seed, mode):
    if seed not in agent.protocol.seeds("development"):
        raise ValueError("Assistance is development-only")
    decisions = Decisions(mode)
    row = trace(agent, env, seed, decision=decisions)
    c = decisions.counts
    if (c["avoidable"] + c["unavoidable"] != int(bool(row["windows"]))
            or c["forced"] != c["unavoidable"] or c["raw_unsafe"] != c["prevented"] + int(bool(row["windows"]))):
        raise ValueError("Inconsistent collision counters")
    return dict(row, mode=mode, masks=decisions.masks, counts=dict(c))


def compare():
    seeds = list(load_protocol().seeds("development"))
    if len(seeds) != 50:
        raise ValueError("Unexpected development split")
    for group, (names, step) in GROUPS.items():
        for name in names:
            agent = Agent(weights(name, step), "cuda")
            if agent.steps != step or agent.name != name or agent.config["observation"] != "O2":
                raise ValueError("Incorrect model")
            original = [p.detach().clone() for p in agent.online.parameters()]
            if step == START:
                reference = list(records(name, "development"))
            else:
                reference = read(ROOT / name / f"development-{END}" / "episodes.json")
            for mode in MODES:
                dest = trace_path(group, name, mode)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".tmp")
                with agent.wrapper(agent.protocol.make_env()) as env, gzip.open(
                        tmp, "wt", encoding="utf-8", compresslevel=2) as stream:
                    for seed, ref in zip(seeds, reference, strict=True):
                        result = episode(agent, env, seed, mode)
                        # Archived diagnostic windows encode tuples as JSON arrays.
                        keys = (result.keys() & ref.keys()) - {"windows"}
                        if mode == "M0" and any(result[k] != ref[k] for k in keys):
                            raise ValueError(f"M0 changed: {name} {seed}")
                        stream.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
                os.replace(tmp, dest)
                print(group, name, mode, len(seeds), flush=True)
            torch.testing.assert_close(original, list(agent.online.parameters()), atol=0, rtol=0)


if __name__ == "__main__":
    with configure("cuda", 1):
        compare()
