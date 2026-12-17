"""Game rules and state, independent of Gymnasium and rendering."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from math import isfinite

import numpy as np

EMPTY, HEAD, BODY, FOOD = range(4)
NORTH, EAST, SOUTH, WEST = range(4)
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
INITIAL_LENGTH = 3


class Action(IntEnum):
    STRAIGHT = 0
    LEFT = 1
    RIGHT = 2


@dataclass(frozen=True)
class GameConfig:
    width: int = 20
    height: int = 20
    max_steps_without_food: int | None = 400

    def __post_init__(self) -> None:
        for name, minimum in (("width", INITIAL_LENGTH), ("height", 2)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        limit = self.max_steps_without_food
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_steps_without_food must be a positive integer or None")


@dataclass(frozen=True)
class Rewards:
    food: float = 1.0
    collision: float = -1.0
    move: float = 0.0

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.food, self.collision, self.move)):
            raise ValueError("rewards must be finite")


class SnakeGame:
    def __init__(self, config: GameConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng
        self.direction = EAST
        self.steps = 0
        self.survival_steps = 0
        self.steps_without_food = 0
        self.end_reason: str | None = None

        head_x = max(INITIAL_LENGTH - 1, config.width // 2)
        y = config.height // 2
        self.snake = deque((x, y) for x in range(head_x, head_x - INITIAL_LENGTH, -1))
        self.board = np.zeros((config.height, config.width), dtype=np.uint8)
        self.board[y, head_x - INITIAL_LENGTH + 1 : head_x] = BODY
        self.board[y, head_x] = HEAD
        self._place_food()

    def _place_food(self) -> None:
        free_cells = np.flatnonzero(self.board.ravel() == EMPTY)
        index = free_cells[self.rng.integers(len(free_cells))]
        self.board.flat[index] = FOOD

    def advance(self, action: Action) -> str:
        """Advance one turn and return the event used for learning rewards."""
        direction = (self.direction + (0, -1, 1)[action]) % len(DIRECTIONS)
        head_x, head_y = self.snake[0]
        dx, dy = DIRECTIONS[direction]
        x, y = head_x + dx, head_y + dy
        self.steps += 1

        if not (0 <= x < self.config.width and 0 <= y < self.config.height):
            self.end_reason = "wall_collision"
            return "collision"
        cell = self.board[y, x]
        if cell == BODY and (x, y) != self.snake[-1]:
            self.end_reason = "self_collision"
            return "collision"

        self.direction = direction
        self.survival_steps += 1
        if cell != FOOD:
            tail_x, tail_y = self.snake.pop()
            self.board[tail_y, tail_x] = EMPTY
        self.board[head_y, head_x] = BODY
        self.snake.appendleft((x, y))
        self.board[y, x] = HEAD

        if cell == FOOD:
            self.steps_without_food = 0
            if len(self.snake) == self.board.size:
                self.end_reason = "board_filled"
            else:
                self._place_food()
            return "food"

        self.steps_without_food += 1
        if self.steps_without_food == self.config.max_steps_without_food:
            self.end_reason = "no_food_limit"
        return "move"

    def info(self) -> dict:
        length = len(self.snake)
        return {
            "food_eaten": length - INITIAL_LENGTH,
            "length": length,
            "occupancy": length / self.board.size,
            "steps": self.steps,
            "survival_steps": self.survival_steps,
            "steps_without_food": self.steps_without_food,
            "end_reason": self.end_reason,
            "won": self.end_reason == "board_filled",
        }
