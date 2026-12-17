"""Register SnakeGrid-v0 when this package is imported."""

from gymnasium import register

from .env import SnakeGridEnv
from .game import Action, GameConfig, Rewards

ENV_ID = "SnakeGrid-v0"
register(id=ENV_ID, entry_point="snake_learning_ai.env:SnakeGridEnv")

__all__ = ["ENV_ID", "Action", "GameConfig", "Rewards", "SnakeGridEnv"]
