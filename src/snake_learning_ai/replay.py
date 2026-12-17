"""Save and replay a complete or partial action log."""

import json
from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path

import gymnasium as gym

from .game import Action, GameConfig

REPLAY_VERSION = 1


@dataclass(frozen=True)
class Replay:
    seed: int
    config: GameConfig
    actions: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Replay seed must be a nonnegative integer")
        actions = tuple(self.actions)
        if any(
            not isinstance(action, Integral) or isinstance(action, bool) or not 0 <= action < len(Action)
            for action in actions
        ):
            raise ValueError("Replay actions must be integers 0, 1, or 2")
        object.__setattr__(self, "actions", tuple(map(int, actions)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"version": REPLAY_VERSION, **asdict(self)}
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Replay":
        record = json.loads(path.read_text(encoding="utf-8"))
        version = record.get("version") if isinstance(record, dict) else None
        if type(version) is not int or version != REPLAY_VERSION:
            raise ValueError("Unsupported replay format")
        try:
            actions = record["actions"]
            if not isinstance(actions, list):
                raise ValueError("Replay actions must be a JSON array")
            return cls(record["seed"], GameConfig(**record["config"]), tuple(actions))
        except (KeyError, TypeError) as error:
            raise ValueError("Replay requires seed, config, and actions") from error

    def play(self, env: gym.Env):
        """Reset env, then return its reset result and a lazy iterator over step results."""
        if env.unwrapped.config != self.config:
            raise ValueError("Environment config differs from replay config")
        return env.reset(seed=self.seed), map(env.step, self.actions)
