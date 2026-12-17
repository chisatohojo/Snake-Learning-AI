"""Reference policies for a single reset SnakeGrid-v0 episode."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import gymnasium as gym
import numpy as np

from .env import SnakeGridEnv
from .game import BODY, FOOD, HEAD, Action
from .planning import (
    WALL,
    Grid,
    SnakeState,
    cycle_headings,
    grid_geometry,
    relative_action,
    safe_food_path,
    safe_moves,
    shortest_path,
    survival_path,
)


@dataclass(frozen=True)
class PolicySpec:
    name: str
    information: str
    privileged: bool


POLICIES = {
    "B0": PolicySpec("Random", "none", False),
    "B1": PolicySpec("Safe Random", "local cells, direction, tail position", True),
    "B2": PolicySpec("Greedy", "local cells, direction, food position, tail position", True),
    "B3": PolicySpec("BFS", "board, direction, tail position", True),
    "B4": PolicySpec("Safe BFS", "food position, direction, full ordered body", True),
    "B5": PolicySpec("Hamiltonian Cycle", "board dimensions, initial ordered body, head and direction", True),
}


def policy_seed(episode_seed: int) -> int:
    sequence = np.random.SeedSequence(episode_seed, spawn_key=(1,))
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _greedy(grid: Grid, moves: list[tuple[int, int]], food: int) -> int:
    if not moves:
        return Action.STRAIGHT
    return min(moves, key=lambda move: grid.distance(move[1], food))[0]


def make_policy(name: str, env: gym.Env, *, episode_seed: int) -> Callable[[dict], int]:
    """Create a policy for the current episode without consuming the game's RNG."""
    if name not in POLICIES:
        raise ValueError(f"Unknown baseline: {name}")
    if name in ("B0", "B1"):
        rng = np.random.default_rng(policy_seed(episode_seed))
    if name == "B0":
        return lambda _: int(rng.integers(len(Action)))

    base = env.unwrapped
    if not isinstance(base, SnakeGridEnv) or base._game is None or base._game.steps != 0:
        raise ValueError("Create the baseline after resetting SnakeGrid-v0")
    game = base._game
    grid = grid_geometry(game.config.width, game.config.height)
    if name == "B5":
        headings = cycle_headings(grid.width, grid.height, tuple(map(grid.index, game.snake)))

        def follow_cycle(_: dict) -> int:
            return relative_action(game.direction, headings[grid.index(game.snake[0])])

        return follow_cycle

    if name == "B4":
        plan = deque()
        planned_food = WALL

        @lru_cache(maxsize=1024)
        def route(state: SnakeState, food: int) -> tuple[Action, ...]:
            return safe_food_path(grid, state, food) or survival_path(grid, state, food)

        def safe_bfs(observation: dict) -> int:
            nonlocal planned_food
            food = int(np.flatnonzero(observation["board"].ravel() == FOOD)[0])
            if food != planned_food:
                plan.clear()
                route.cache_clear()
                planned_food = food
            if plan:
                return plan.popleft()

            state = SnakeState(tuple(map(grid.index, game.snake)), observation["direction"])
            plan.extend(route(state, food))
            return plan.popleft()

        return safe_bfs

    def choose(observation: dict) -> int:
        board = observation["board"]
        heading = observation["direction"]
        head, tail = grid.index(game.snake[0]), grid.index(game.snake[-1])
        moves = safe_moves(grid, board, head, heading, tail)
        if not moves:
            return Action.STRAIGHT
        if name == "B1":
            return moves[rng.integers(len(moves))][0]

        food = int(np.flatnonzero(board.ravel() == FOOD)[0])
        if name == "B3":
            blocked = set(map(int, np.flatnonzero((board == HEAD) | (board == BODY))))
            path = shortest_path(grid, head, heading, food, blocked, first_step_tail=tail)
            if path:
                return path[0]
        return _greedy(grid, moves, food)

    return choose
