"""Gymnasium API for the Snake grid."""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from .game import DIRECTIONS, EMPTY, FOOD, Action, GameConfig, Rewards, SnakeGame


class SnakeGridEnv(gym.Env[dict[str, Any], int]):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 12}

    def __init__(
        self,
        config: GameConfig | None = None,
        rewards: Rewards | None = None,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")

        self.config = config if config is not None else GameConfig()
        self.rewards = rewards if rewards is not None else Rewards()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Dict(
            {
                "board": spaces.Box(
                    low=EMPTY,
                    high=FOOD,
                    shape=(self.config.height, self.config.width),
                    dtype=np.uint8,
                ),
                "direction": spaces.Discrete(len(DIRECTIONS)),
            }
        )
        self._game: SnakeGame | None = None
        self._episode_seed: int | None = None
        self._renderer = None

    def _observation(self, game: SnakeGame) -> dict[str, Any]:
        return {"board": game.board.copy(), "direction": game.direction}

    def _info(self, game: SnakeGame) -> dict[str, Any]:
        return {**game.info(), "seed": self._episode_seed}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**63, dtype=np.int64))
        self._episode_seed = int(seed)
        self._game = SnakeGame(self.config, np.random.default_rng(self._episode_seed))
        if self.render_mode == "human":
            self.render()
        return self._observation(self._game), self._info(self._game)

    def step(self, action: int):
        game = self._game
        if game is None or game.end_reason is not None:
            raise ResetNeeded("Call reset() before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}. Expected 0, 1, or 2")

        event = game.advance(Action(int(action)))
        truncated = game.end_reason == "no_food_limit"
        terminated = game.end_reason is not None and not truncated
        if self.render_mode == "human":
            self.render()
        return (
            self._observation(game),
            float(getattr(self.rewards, event)),
            terminated,
            truncated,
            self._info(game),
        )

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._game is None:
            raise ResetNeeded("Call reset() before rendering")
        if self._renderer is None:
            from .rendering import SnakeRenderer

            self._renderer = SnakeRenderer(self.config, self.render_mode)
        return self._renderer.draw(self._game.board, self._game.direction, self._game.info())

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
