import gymnasium as gym
import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from snake_learning_ai import ENV_ID, Action, GameConfig, Rewards
from snake_learning_ai.game import BODY, EAST, EMPTY, FOOD, HEAD, NORTH


def test_straight_and_relative_turns():
    with gym.make(ENV_ID, config=GameConfig(5, 5)) as env:
        initial, _ = env.reset(seed=1)
        observation, reward, terminated, truncated, _ = env.step(Action.LEFT)
        assert observation["board"][1, 2] == HEAD
        assert observation["board"][2, 0] == EMPTY
        assert observation["direction"] == NORTH
        assert (reward, terminated, truncated) == (0.0, False, False)

        observation, *_ = env.step(Action.STRAIGHT)
        assert observation["board"][0, 2] == HEAD
        assert observation["direction"] == NORTH

        observation, *_ = env.step(Action.RIGHT)
        assert observation["board"][0, 3] == HEAD
        assert observation["direction"] == EAST
        assert initial["board"][2, 2] == HEAD  # Previously returned arrays are snapshots.
        with pytest.raises(ValueError, match="Invalid action"):
            env.step(3)


def test_eating_grows_and_reward_is_independent_of_score():
    with gym.make(ENV_ID, config=GameConfig(5, 5), rewards=Rewards(food=7.5)) as env:
        observation, _ = env.reset(seed=1)
        assert observation["board"][2, 3] == FOOD
        observation, reward, terminated, truncated, info = env.step(Action.STRAIGHT)
        assert (reward, terminated, truncated) == (7.5, False, False)
        assert info["food_eaten"] == 1
        assert info["length"] == 4
        assert info["occupancy"] == 4 / 25
        assert observation["board"][2, 0] == BODY
        assert observation["board"][2, 3] == HEAD
        assert np.count_nonzero(observation["board"] == FOOD) == 1


def test_wall_collision_leaves_last_valid_state():
    with gym.make(ENV_ID, config=GameConfig(3, 2, max_steps_without_food=1)) as env:
        initial, _ = env.reset(seed=0)
        observation, reward, terminated, truncated, info = env.step(Action.STRAIGHT)
        assert (reward, terminated, truncated) == (-1.0, True, False)
        assert info["end_reason"] == "wall_collision"
        assert info["steps"] == 1
        assert info["survival_steps"] == 0
        np.testing.assert_array_equal(initial["board"], observation["board"])
        assert observation["direction"] == initial["direction"]
        with pytest.raises(ResetNeeded):
            env.step(Action.LEFT)


@pytest.mark.parametrize(("seed", "expected_food", "end_reason"), [
    (1, 1, None),
    (907, 2, "self_collision"),
])
def test_turn_into_tail_cell_or_body(seed, expected_food, end_reason):
    with gym.make(ENV_ID, config=GameConfig(5, 5)) as env:
        env.reset(seed=seed)
        for action in (Action.STRAIGHT, Action.RIGHT, Action.RIGHT):
            before, _, terminated, truncated, _ = env.step(action)
            assert not terminated and not truncated
        assert before["board"][2, 2] == BODY
        after, reward, terminated, truncated, info = env.step(Action.RIGHT)
        assert not truncated
        assert info["food_eaten"] == expected_food
        assert info["end_reason"] == end_reason
        if end_reason is None:
            assert not terminated and reward == 0.0
            assert after["board"][2, 2] == HEAD
            assert info["survival_steps"] == 4
        else:
            assert terminated and reward == -1.0
            assert info["survival_steps"] == 3
            np.testing.assert_array_equal(after["board"], before["board"])


def test_food_is_placed_only_on_open_cells():
    with gym.make(ENV_ID, config=GameConfig(7, 6)) as env:
        positions = set()
        for seed in range(100):
            observation, _ = env.reset(seed=seed)
            board = observation["board"]
            assert board.shape == (6, 7)
            locations = np.argwhere(board == FOOD)
            assert locations.shape == (1, 2)
            position = tuple(locations[0])
            assert position not in {(3, 1), (3, 2), (3, 3)}
            positions.add(position)
        assert len(positions) > 1


def test_board_clear_has_no_food_and_is_a_termination():
    with gym.make(ENV_ID, config=GameConfig(3, 2, max_steps_without_food=1)) as env:
        env.reset(seed=0)
        for action in (Action.LEFT, Action.LEFT):
            _, reward, terminated, truncated, _ = env.step(action)
            assert (reward, terminated, truncated) == (1.0, False, False)
        observation, reward, terminated, truncated, info = env.step(Action.STRAIGHT)
        assert (reward, terminated, truncated) == (1.0, True, False)
        assert set(np.unique(observation["board"])) == {HEAD, BODY}
        assert info["food_eaten"] == 3
        assert info["length"] == 6
        assert info["occupancy"] == 1.0
        assert info["end_reason"] == "board_filled"
        assert info["won"] is True


def test_food_on_last_allowed_step_resets_counter():
    with gym.make(ENV_ID, config=GameConfig(5, 5, max_steps_without_food=3)) as env:
        env.reset(seed=1)
        for action in (Action.LEFT, Action.RIGHT, Action.RIGHT):
            _, _, terminated, truncated, info = env.step(action)
            assert not terminated and not truncated
        assert info["steps_without_food"] == 0
        assert info["food_eaten"] == 1


@pytest.mark.parametrize("limit", [4, None])
def test_no_food_loop_and_optional_truncation(limit):
    with gym.make(ENV_ID, config=GameConfig(5, 5, max_steps_without_food=limit)) as env:
        env.reset(seed=1)
        steps = limit or 12
        for step in range(1, steps + 1):
            _, reward, terminated, truncated, info = env.step(Action.LEFT)
            assert not terminated and reward == 0.0
            assert truncated == (step == limit)
        assert info["survival_steps"] == steps
        assert info["steps_without_food"] == steps
        assert info["end_reason"] == ("no_food_limit" if limit else None)


def test_implicit_episode_seed_can_be_reused():
    with gym.make(ENV_ID) as env:
        first, first_info = env.reset()
        second, second_info = env.reset()
        assert first_info["seed"] != second_info["seed"]
        again, again_info = env.reset(seed=first_info["seed"])
        np.testing.assert_array_equal(again["board"], first["board"])
        assert again["direction"] == first["direction"]
        assert again_info == first_info


def test_registered_gymnasium_api(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with gym.make("snake_learning_ai:SnakeGrid-v0") as env:
        check_env(env.unwrapped)
