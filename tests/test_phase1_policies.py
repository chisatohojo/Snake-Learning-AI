from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest

from snake_learning_ai import ENV_ID, Action, GameConfig
from snake_learning_ai.game import EAST, FOOD, NORTH
from snake_learning_ai.planning import (
    SnakeState,
    escape_path,
    grid_geometry,
    hamiltonian_cycle,
    reachable_cells,
    safe_food_path,
    safe_moves,
    shortest_path,
    survival_path,
)
from snake_learning_ai.policies import POLICIES, make_policy, policy_seed


@pytest.mark.parametrize("name", tuple(POLICIES))
def test_policy_actions_are_valid_and_seeded(name):
    seed = 1000003
    traces = []
    with gym.make(ENV_ID) as env:
        grid = grid_geometry(20, 20)
        for _ in range(2):
            observation, _ = env.reset(seed=seed)
            rng_before = deepcopy(env.unwrapped._game.rng.bit_generator.state)
            policy = make_policy(name, env, episode_seed=seed)
            trace = []
            for turn in range(60):
                game = env.unwrapped._game
                action = policy(observation)
                if turn == 0:
                    assert game.rng.bit_generator.state == rng_before
                assert env.action_space.contains(action)
                possible = safe_moves(grid, observation["board"], grid.index(game.snake[0]),
                                      observation["direction"], grid.index(game.snake[-1]))
                if possible and name != "B0":
                    assert action in dict(possible)
                observation, reward, terminated, truncated, info = env.step(action)
                trace.append((action, reward, info["end_reason"], observation["board"].tobytes()))
                if terminated or truncated:
                    break
            traces.append(trace)
    assert traces[0] == traces[1]


def test_random_baseline_keeps_phase0_sampling():
    seed = 1000000
    with gym.make(ENV_ID) as env:
        observation, _ = env.reset(seed=seed)
        env.action_space.seed(policy_seed(seed))
        policy = make_policy("B0", env, episode_seed=seed)
        assert policy_seed(seed) != seed
        assert [policy(observation) for _ in range(40)] == [env.action_space.sample() for _ in range(40)]


def test_static_bfs_avoids_reverse_and_can_use_the_vacating_tail_first():
    grid = grid_geometry(5, 5)
    assert shortest_path(grid, 12, EAST, 10, {12, 11, 13, 7}) == (
        Action.RIGHT, Action.RIGHT, Action.STRAIGHT, Action.RIGHT
    )
    assert shortest_path(grid, 12, EAST, 2, {12, 7, 13, 17}) is None
    assert shortest_path(grid, 12, EAST, 2, {12, 7, 13, 17}, first_step_tail=7) == (
        Action.LEFT, Action.STRAIGHT
    )


def test_simulator_matches_environment_when_head_enters_old_tail():
    with gym.make(ENV_ID, config=GameConfig(5, 5)) as env:
        env.reset(seed=1)
        for action in (Action.STRAIGHT, Action.RIGHT, Action.RIGHT):
            observation, *_ = env.step(action)
        game = env.unwrapped._game
        grid = grid_geometry(5, 5)
        state = SnakeState(tuple(map(grid.index, game.snake)), observation["direction"])
        food = int(np.flatnonzero(observation["board"].ravel() == FOOD)[0])
        predicted = state.advance(grid, Action.RIGHT, food)
        assert predicted.body[0] == state.body[-1]
        observation, _, terminated, truncated, _ = env.step(Action.RIGHT)
        assert not terminated and not truncated
        assert predicted == SnakeState(tuple(map(grid.index, game.snake)), observation["direction"])


def test_safe_bfs_checks_escape_after_growth_and_can_retreat():
    grid = grid_geometry(4, 3)
    state = SnakeState((1, 5, 4, 8, 9), NORTH)
    food = 0
    assert shortest_path(grid, 1, NORTH, food, set(state.body)) == (Action.LEFT,)
    trapped = state.advance(grid, Action.LEFT, food)
    assert len(trapped.body) == len(state.body) + 1
    assert reachable_cells(grid, trapped) == 1
    assert escape_path(grid, trapped) is None
    path = safe_food_path(grid, state, food)
    assert path is None or path[0] == Action.RIGHT

    retreat = survival_path(grid, state, food)
    assert retreat[0] == Action.RIGHT
    for action in retreat:
        state = state.advance(grid, action, food)
        assert state is not None and state.body[0] != food


def test_bfs_fallback_matches_greedy(monkeypatch):
    with gym.make(ENV_ID) as env:
        observation, _ = env.reset(seed=1000000)
        monkeypatch.setattr("snake_learning_ai.policies.shortest_path", lambda *args, **kwargs: None)
        greedy = make_policy("B2", env, episode_seed=1000000)
        bfs = make_policy("B3", env, episode_seed=1000000)
        assert bfs(observation) == greedy(observation)


def test_default_hamiltonian_cycle_closes_and_clears_the_board():
    seed = 1000000
    with gym.make(ENV_ID) as env:
        observation, _ = env.reset(seed=seed)
        grid = grid_geometry(20, 20)
        body = tuple(map(grid.index, env.unwrapped._game.snake))
        cycle = hamiltonian_cycle(20, 20, body)
        assert len(cycle) == 400 and set(cycle) == set(range(400))
        assert all(grid.distance(a, b) == 1 for a, b in zip(cycle, cycle[1:] + cycle[:1]))
        head_index = cycle.index(body[0])
        assert tuple(cycle[(head_index - i) % len(cycle)] for i in range(len(body))) == body
        policy = make_policy("B5", env, episode_seed=seed)
        while True:
            observation, _, terminated, truncated, info = env.step(policy(observation))
            if terminated or truncated:
                break
    assert terminated and not truncated
    assert info["end_reason"] == "board_filled"
    assert info["won"] and info["food_eaten"] == 397 and info["occupancy"] == 1.0


def test_hamiltonian_policy_rejects_unsupported_grid():
    with gym.make(ENV_ID, config=GameConfig(5, 5)) as env:
        env.reset(seed=1000000)
        with pytest.raises(ValueError, match="B5 unsupported on 5x5"):
            make_policy("B5", env, episode_seed=1000000)
