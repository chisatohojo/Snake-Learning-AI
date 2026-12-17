import gymnasium as gym
import numpy as np
import pytest

from snake_learning_ai import ENV_ID, Action, GameConfig
from snake_learning_ai.observations import BoardObservation, FeatureObservation, RGBObservation, RGB_PALETTE


@pytest.mark.parametrize(("wrapper_class", "shape", "dtype"), [
    (FeatureObservation, (11,), np.float32),
    (BoardObservation, (7, 5, 5), np.float32),
    (RGBObservation, (84, 84, 3), np.uint8),
])
def test_observation_spaces_and_unchanged_game_results(wrapper_class, shape, dtype):
    config = GameConfig(5, 5)
    with gym.make(ENV_ID, config=config) as raw, wrapper_class(gym.make(ENV_ID, config=config)) as wrapped:
        _, raw_info = raw.reset(seed=907)
        transformed, info = wrapped.reset(seed=907)
        assert info == raw_info
        assert transformed.shape == shape and transformed.dtype == dtype
        assert wrapped.observation_space.contains(transformed)
        with gym.make(wrapped.spec) as restored:
            reproduced, _ = restored.reset(seed=907)
            np.testing.assert_array_equal(transformed, reproduced)
        for action in (Action.STRAIGHT, Action.RIGHT, Action.RIGHT, Action.RIGHT):
            sample, *result = wrapped.step(action)
            assert wrapped.observation_space.contains(sample)
            assert result == list(raw.step(action)[1:])


def test_feature_vector_normalizes_food_direction_length_and_tail():
    with FeatureObservation(gym.make(ENV_ID, config=GameConfig(5, 5))) as env:
        obs, _ = env.reset(seed=1)
        np.testing.assert_allclose(obs, [0, 0, 0, 0, 1, 0, 0, 0.25, 0, 0.125, 3 / 25])
        for action in (Action.STRAIGHT, Action.RIGHT, Action.RIGHT):
            obs, *_ = env.step(action)
        assert obs[2] == 0  # This turn enters the current tail and survives.
    with FeatureObservation(gym.make(ENV_ID, config=GameConfig(3, 2))) as env:
        env.reset(seed=0)
        for action in (Action.LEFT, Action.LEFT, Action.STRAIGHT):
            obs, _, terminated, _, _ = env.step(action)
        assert terminated
        np.testing.assert_array_equal(obs[7:11], [0, 0, 0, 1])


def test_board_wrapper_channels():
    with BoardObservation(gym.make(ENV_ID, config=GameConfig(5, 5))) as env:
        obs, _ = env.reset(seed=1)
        np.testing.assert_array_equal(obs[:3].sum(axis=(1, 2)), [1, 2, 1])
        assert obs[0, 2, 2] == 1 and obs[2, 2, 3] == 1
        np.testing.assert_array_equal(obs[3:].sum(axis=(1, 2)), [0, 25, 0, 0])


def test_rgb_wrapper_resizes_without_using_the_renderer(monkeypatch):
    with RGBObservation(gym.make(ENV_ID, config=GameConfig(5, 5)), height=10, width=15) as env:
        monkeypatch.setattr(env.unwrapped, "render", lambda: pytest.fail("Learning RGB must not call render"))
        obs, _ = env.reset(seed=1)
        assert obs.shape == (10, 15, 3)
        np.testing.assert_array_equal(obs[4:6, 6:9], np.broadcast_to(RGB_PALETTE[1], (2, 3, 3)))
        np.testing.assert_array_equal(obs[4, 9], RGB_PALETTE[3])
        with gym.make(env.spec) as restored:
            assert restored.observation_space.shape == (10, 15, 3)
