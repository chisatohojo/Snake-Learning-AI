"""Grid searches and a deterministic, tail-aware model of Snake moves."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .game import BODY, DIRECTIONS, Action

TURNS = (0, -1, 1)
WALL = -1
SAFE_BFS_BUDGET = 64
SAFE_BFS_RADIUS = 8
MIN_ESCAPE_REGION = 8
RETREAT_PREFIX = 6
RELATIVE_ACTIONS = tuple(Action)


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    neighbors: tuple[tuple[int, ...], ...]

    def index(self, cell: tuple[int, int]) -> int:
        x, y = cell
        return y * self.width + x

    def distance(self, first: int, second: int) -> int:
        y1, x1 = divmod(first, self.width)
        y2, x2 = divmod(second, self.width)
        return abs(x1 - x2) + abs(y1 - y2)


@lru_cache(maxsize=32)
def grid_geometry(width: int, height: int) -> Grid:
    neighbors = []
    for y in range(height):
        for x in range(width):
            neighbors.append(tuple(
                (y + dy) * width + x + dx
                if 0 <= x + dx < width and 0 <= y + dy < height else WALL
                for dx, dy in DIRECTIONS
            ))
    return Grid(width, height, tuple(neighbors))


def relative_action(direction: int, next_direction: int) -> Action:
    turn = (next_direction - direction) % 4
    if turn == 2:
        raise ValueError("A path cannot reverse direction")
    return (Action.STRAIGHT, Action.RIGHT, Action.LEFT)[turn if turn < 2 else 2]


def safe_moves(grid: Grid, board: np.ndarray, head: int, direction: int, tail: int) -> list[tuple[int, int]]:
    cells = board.ravel()
    moves = []
    for action, turn in enumerate(TURNS):
        cell = grid.neighbors[head][(direction + turn) % 4]
        if cell != WALL and (cell == tail or cells[cell] != BODY):
            moves.append((action, cell))
    return moves


def shortest_path(
    grid: Grid, head: int, direction: int, goal: int, blocked: set[int], *, first_step_tail: int = WALL
) -> tuple[Action, ...] | None:
    """Search a static grid, allowing the current tail as a special first edge."""
    parents = {head: (head, direction)}
    pending = deque([head])
    while pending:
        cell = pending.popleft()
        if cell == goal:
            actions = []
            while cell != head:
                previous, arriving_direction = parents[cell]
                actions.append(relative_action(parents[previous][1], arriving_direction))
                cell = previous
            return tuple(reversed(actions))

        headings = ((direction + turn) % 4 for turn in TURNS) if cell == head else range(4)
        for heading in headings:
            neighbor = grid.neighbors[cell][heading]
            if neighbor == WALL or neighbor in parents:
                continue
            if neighbor in blocked and (cell != head or neighbor != first_step_tail):
                continue
            parents[neighbor] = cell, heading
            pending.append(neighbor)
    return None


@dataclass(frozen=True)
class SnakeState:
    body: tuple[int, ...]
    direction: int

    def advance(self, grid: Grid, action: int, food: int) -> "SnakeState | None":
        direction = (self.direction + TURNS[action]) % 4
        cell = grid.neighbors[self.body[0]][direction]
        retained_body = self.body if cell == food else self.body[:-1]
        if cell == WALL or cell in retained_body:
            return None
        return SnakeState((cell,) + retained_body, direction)


def _simulate(
    grid: Grid, state: SnakeState, actions: tuple[Action, ...], food: int = WALL
) -> SnakeState | None:
    for action in actions:
        next_state = state.advance(grid, action, food)
        if next_state is None:
            return None
        state = next_state
    return state


def reachable_cells(grid: Grid, state: SnakeState, *, limit: int | None = None) -> int:
    """Flood-fill free cells from the head, including the head in the count."""
    head = state.body[0]
    seen = set(state.body)
    seen.add(WALL)
    pending = [head]
    count = 1
    target = limit if limit is not None else len(grid.neighbors)
    while pending and count < target:
        for cell in grid.neighbors[pending.pop()]:
            if cell not in seen:
                seen.add(cell)
                pending.append(cell)
                count += 1
    return count


def escape_path(grid: Grid, state: SnakeState, *, avoid: int = WALL) -> tuple[Action, ...] | None:
    """Find a simple route to the tail, treating all other segments as occupied."""
    return shortest_path(grid, state.body[0], state.direction, state.body[-1], set(state.body[:-1]) | {avoid})


def _safe_after_food(grid: Grid, state: SnakeState) -> bool:
    free = len(grid.neighbors) - len(state.body)
    minimum = min(MIN_ESCAPE_REGION, free + 1)
    return free == 0 or (reachable_cells(grid, state, limit=minimum) >= minimum and escape_path(grid, state) is not None)


def safe_food_path(grid: Grid, state: SnakeState, food: int) -> tuple[Action, ...] | None:
    path = shortest_path(
        grid, state.body[0], state.direction, food, set(state.body), first_step_tail=state.body[-1]
    )
    if path:
        grown = _simulate(grid, state, path, food)
        if grown is not None and _safe_after_food(grid, grown):
            return path
    if grid.distance(state.body[0], food) > SAFE_BFS_RADIUS:
        return None

    pending = deque([(state, ())])
    seen = {state}
    for _ in range(SAFE_BFS_BUDGET):
        if not pending:
            break
        current, actions = pending.popleft()
        for action in RELATIVE_ACTIONS:
            next_state = current.advance(grid, action, food)
            if next_state is None or next_state in seen:
                continue
            seen.add(next_state)
            path = actions + (action,)
            if next_state.body[0] == food:
                if _safe_after_food(grid, next_state):
                    return path
            else:
                pending.append((next_state, path))
    return None


def survival_path(grid: Grid, state: SnakeState, food: int) -> tuple[Action, ...]:
    best_rank = None
    best_path = (Action.STRAIGHT,)
    for action in RELATIVE_ACTIONS:
        next_state = state.advance(grid, action, food)
        if next_state is None:
            continue
        head = next_state.body[0]
        retreat = escape_path(grid, next_state, avoid=food)
        rank = (
            head != food,
            retreat is not None,
            reachable_cells(grid, next_state),
            -grid.distance(head, food),
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_path = (action,)
            if retreat and head != food:
                best_path += retreat[:RETREAT_PREFIX - 1]
    return best_path


def _row_cycle(width: int, height: int) -> list[tuple[int, int]]:
    cells = [(0, 0)]
    for y in range(height):
        xs = range(1, width) if y % 2 == 0 else range(width - 1, 0, -1)
        cells.extend((x, y) for x in xs)
    cells.extend((0, y) for y in range(height - 1, 0, -1))
    return cells


@lru_cache(maxsize=32)
def hamiltonian_cycle(width: int, height: int, body: tuple[int, ...]) -> tuple[int, ...]:
    """Find a serpentine cycle whose predecessor chain matches the starting body."""
    for transpose in (False, True):
        columns, rows = (height, width) if transpose else (width, height)
        if rows % 2:
            continue
        cells = _row_cycle(columns, rows)
        if transpose:
            cells = [(y, x) for x, y in cells]
        for flip_x in (False, True):
            for flip_y in (False, True):
                cycle = [(height - 1 - y if flip_y else y) * width + (width - 1 - x if flip_x else x)
                         for x, y in cells]
                for ordering in (cycle, cycle[::-1]):
                    start = ordering.index(body[0])
                    if all(ordering[(start - offset) % len(ordering)] == cell for offset, cell in enumerate(body)):
                        return tuple(ordering)
    raise ValueError(f"B5 unsupported on {width}x{height}: no constructed cycle aligns with the initial snake")


@lru_cache(maxsize=32)
def cycle_headings(width: int, height: int, body: tuple[int, ...]) -> tuple[int, ...]:
    grid = grid_geometry(width, height)
    cycle = hamiltonian_cycle(width, height, body)
    headings = [WALL] * len(cycle)
    for cell, successor in zip(cycle, cycle[1:] + cycle[:1]):
        headings[cell] = grid.neighbors[cell].index(successor)
    return tuple(headings)
