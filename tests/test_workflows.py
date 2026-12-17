import csv
import itertools
import json
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import pytest

from snake_learning_ai import ENV_ID, Action, GameConfig, Rewards
from snake_learning_ai.cli import main
from snake_learning_ai.evaluation import evaluate_episode, write_results
from snake_learning_ai.replay import Replay


def assert_same_observation(actual, expected):
    np.testing.assert_array_equal(actual["board"], expected["board"])
    assert actual["direction"] == expected["direction"]


def test_replay_file_round_trips_full_trajectory(tmp_path):
    path = tmp_path / "recordings" / "win.json"
    recording = Replay(0, GameConfig(3, 2), (Action.LEFT, np.int64(1), Action.STRAIGHT))
    recording.save(path)
    loaded = Replay.load(path)
    assert loaded == recording

    with gym.make(ENV_ID, config=recording.config) as original:
        initial_observation, initial_info = original.reset(seed=recording.seed)
        expected = [original.step(action) for action in recording.actions]
    with gym.make(ENV_ID, config=loaded.config) as playback:
        (observation, info), steps = loaded.play(playback)
        assert_same_observation(observation, initial_observation)
        assert info == initial_info
        for actual_step, expected_step in zip(steps, expected, strict=True):
            assert_same_observation(actual_step[0], expected_step[0])
            assert actual_step[1:] == expected_step[1:]
    with gym.make(ENV_ID) as other_board:
        with pytest.raises(ValueError, match="config differs"):
            loaded.play(other_board)


@pytest.mark.parametrize("mode", ["rgb_array", "human"])
def test_rendering_preserves_trajectory(mode, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    config = GameConfig(5, 5)
    with gym.make(ENV_ID, config=config) as plain, gym.make(ENV_ID, config=config, render_mode=mode) as drawn:
        expected, expected_info = plain.reset(seed=907)
        actual, actual_info = drawn.reset(seed=907)
        assert_same_observation(actual, expected)
        assert actual_info == expected_info
        first_frame = drawn.render()
        second_frame = drawn.render()
        if mode == "rgb_array":
            assert first_frame.ndim == 3 and first_frame.shape[2] == 3
            assert first_frame.dtype == np.uint8 and first_frame.flags.c_contiguous
            np.testing.assert_array_equal(first_frame, second_frame)
            first_frame.fill(0)
            np.testing.assert_array_equal(drawn.render(), second_frame)
        else:
            assert first_frame is None and second_frame is None

        for action in (Action.STRAIGHT, Action.RIGHT, Action.RIGHT, Action.RIGHT):
            expected_step = plain.step(action)
            actual_step = drawn.step(action)
            drawn.render()
            assert_same_observation(actual_step[0], expected_step[0])
            assert actual_step[1:] == expected_step[1:]
        assert actual_step[-1]["end_reason"] == "self_collision"
        assert plain.render() is None


def test_evaluation_metrics_and_exports(tmp_path):
    config = GameConfig(3, 2)
    with gym.make(ENV_ID, config=config, rewards=Rewards(food=-8.0)) as env:
        moves = iter((Action.LEFT, Action.LEFT, Action.STRAIGHT))
        result = evaluate_episode(env, lambda _: next(moves), seed=0)
    csv_path = tmp_path / "results" / "games.csv"
    json_path = tmp_path / "results" / "games.json"
    write_results(iter([result]), csv_path=csv_path, json_path=json_path)
    assert json.loads(json_path.read_text(encoding="utf-8")) == [asdict(result)]
    assert result.duration_seconds > 0
    assert (result.food_eaten, result.length, result.occupancy) == (3, 6, 1.0)
    assert result.end_reason == "board_filled" and result.won
    with csv_path.open(encoding="utf-8", newline="") as source:
        assert list(csv.DictReader(source)) == [
            {key: str(value) for key, value in asdict(result).items()}
        ]


def test_manual_input_record_and_headless_playback(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    from snake_learning_ai import cli

    captions = []
    monkeypatch.setattr(pygame.display, "set_caption", captions.append)
    event_batches = iter([
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT),  # Immediate reverse ignored.
         pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PLUS)],
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP)],
        [pygame.event.Event(pygame.QUIT)],
    ])
    monkeypatch.setattr(pygame.event, "get", lambda: next(event_batches))
    ticks = itertools.count()
    monkeypatch.setattr(cli, "perf_counter", lambda: next(ticks))
    path = tmp_path / "session.json"
    main(["play", "--width", "5", "--height", "5", "--seed", "1", "--record", str(path)])
    assert captions[-1] == "Snake Grid | 13 steps/s"
    assert Replay.load(path).actions == (0, 1)

    capsys.readouterr()
    main(["replay", str(path)])
    info = json.loads(capsys.readouterr().out)
    assert info["seed"] == 1 and info["steps"] == 2
    assert info["food_eaten"] == 1 and info["end_reason"] is None
