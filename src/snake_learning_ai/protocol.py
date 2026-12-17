"""The versioned evaluation settings shared with later training phases."""

import json
from dataclasses import dataclass
from importlib.resources import files
from itertools import pairwise
from pathlib import Path

import gymnasium as gym

from . import ENV_ID, GameConfig, Rewards
from .game import INITIAL_LENGTH
from .policies import POLICIES


@dataclass(frozen=True)
class EvaluationProtocol:
    settings: dict
    config: GameConfig
    rewards: Rewards

    def seeds(self, split: str) -> range:
        start, end = self.settings["seed_ranges_inclusive"][split]
        return range(start, end + 1)

    def make_env(self) -> gym.Env:
        return gym.make(ENV_ID, config=self.config, rewards=self.rewards, render_mode=None)


def load_protocol(path: Path | None = None) -> EvaluationProtocol:
    source = path if path is not None else files("snake_learning_ai").joinpath("configs", "evaluation-v1.json")
    try:
        settings = json.loads(source.read_text(encoding="utf-8"))
        if (settings["environment_id"] != ENV_ID or settings["initial_length"] != INITIAL_LENGTH
                or settings["render_mode"] is not None):
            raise ValueError("Protocol requires headless SnakeGrid-v0 with the original starting length")
        if settings["baseline_ids"] != list(POLICIES):
            raise ValueError("Protocol must list B0 through B5 in order")
        seed_ranges = settings["seed_ranges_inclusive"]
        if set(seed_ranges) != {"training", "development", "comparison", "final"}:
            raise ValueError("Protocol must define all four seed splits")
        for start, end in seed_ranges.values():
            if type(start) is not int or type(end) is not int or not 0 <= start <= end:
                raise ValueError("Seed splits require nonnegative, inclusive integer bounds")
        if any(first[1] >= second[0] for first, second in pairwise(sorted(seed_ranges.values()))):
            raise ValueError("Seed splits must be disjoint")
        protocol = EvaluationProtocol(settings, GameConfig(**settings["board"]), Rewards(**settings["rewards"]))
        if len(protocol.seeds("comparison")) != 100:
            raise ValueError("The comparison split must contain 100 seeds")
        return protocol
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid evaluation protocol: {error}") from error
