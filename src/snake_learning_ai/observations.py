"""Learning observations layered over the unchanged SnakeGrid-v0 API."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import SnakeGridEnv
from .game import BODY, FOOD, HEAD
from .planning import grid_geometry, safe_moves

RGB_PALETTE = np.array(((25, 39, 46), (126, 239, 189), (50, 171, 136), (250, 113, 117)), dtype=np.uint8)


class FeatureObservation(gym.ObservationWrapper, gym.utils.RecordConstructorArgs):
    """O1, an 11-element vector with a tail-aware collision mask."""

    def __init__(self, env: gym.Env) -> None:
        gym.utils.RecordConstructorArgs.__init__(self)
        super().__init__(env)
        base = env.unwrapped
        if not isinstance(base, SnakeGridEnv):
            raise TypeError("FeatureObservation requires SnakeGrid-v0")
        self._base = base
        self._grid = grid_geometry(base.config.width, base.config.height)
        low = np.array([0] * 7 + [-1, -1, 0, 0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=np.ones_like(low), dtype=np.float32)

    def observation(self, observation: dict) -> np.ndarray:
        game = self._base._game
        grid = self._grid
        board, direction = observation["board"], observation["direction"]
        head, tail = grid.index(game.snake[0]), grid.index(game.snake[-1])
        features = np.zeros(11, dtype=np.float32)
        features[:3] = 1
        for action, _ in safe_moves(grid, board, head, direction, tail):
            features[action] = 0
        features[3 + direction] = 1
        food = np.flatnonzero(board.ravel() == FOOD)
        if food.size:
            fy, fx = divmod(int(food[0]), grid.width)
            hy, hx = divmod(head, grid.width)
            features[7] = (fx - hx) / (grid.width - 1)
            features[8] = (fy - hy) / (grid.height - 1)
            features[9] = (abs(fx - hx) + abs(fy - hy)) / (grid.width + grid.height - 2)
        features[10] = len(game.snake) / board.size
        return features


class BoardObservation(gym.ObservationWrapper, gym.utils.RecordConstructorArgs):
    """O2, three cell masks and four constant direction planes in CHW order."""

    def __init__(self, env: gym.Env) -> None:
        gym.utils.RecordConstructorArgs.__init__(self)
        super().__init__(env)
        height, width = env.observation_space["board"].shape
        self.observation_space = spaces.Box(0, 1, (7, height, width), np.float32)

    def observation(self, observation: dict) -> np.ndarray:
        board = observation["board"]
        planes = np.zeros(self.observation_space.shape, dtype=np.float32)
        planes[0] = board == HEAD
        planes[1] = board == BODY
        planes[2] = board == FOOD
        planes[3 + observation["direction"]].fill(1)
        return planes


class RGBObservation(gym.ObservationWrapper, gym.utils.RecordConstructorArgs):
    """O3, HUD-free RGB pixels rendered by NumPy, in HWC order."""

    def __init__(self, env: gym.Env, *, height: int = 84, width: int = 84) -> None:
        gym.utils.RecordConstructorArgs.__init__(self, height=height, width=width)
        super().__init__(env)
        if type(height) is not int or type(width) is not int or min(height, width) < 1:
            raise ValueError("RGB observation height and width must be positive integers")
        board_height, board_width = env.observation_space["board"].shape
        self._rows = ((2 * np.arange(height) + 1) * board_height // (2 * height))[:, None]
        self._columns = (2 * np.arange(width) + 1) * board_width // (2 * width)
        self.observation_space = spaces.Box(0, 255, (height, width, 3), np.uint8)

    def observation(self, observation: dict) -> np.ndarray:
        return RGB_PALETTE[observation["board"][self._rows, self._columns]]
