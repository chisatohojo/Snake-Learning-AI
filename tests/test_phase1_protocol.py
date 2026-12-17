import json
from pathlib import Path

import pytest

from snake_learning_ai import Rewards
from snake_learning_ai.cli import main
from snake_learning_ai.comparison import run_baseline, run_comparison, summarize
from snake_learning_ai.protocol import load_protocol
from snake_learning_ai.replay import Replay


def test_fixed_seed_splits_and_reserved_final(tmp_path):
    protocol = load_protocol()
    assert (protocol.config.width, protocol.config.height, protocol.config.max_steps_without_food) == (20, 20, 400)
    assert protocol.seeds("training") == range(0, 1000000)
    assert protocol.seeds("development") == range(1000000, 1000050)
    assert protocol.seeds("comparison") == range(2000000, 2000100)
    assert protocol.seeds("final") == range(3000000, 3000500)
    with pytest.raises(ValueError, match="only development and comparison"):
        run_comparison(protocol, tmp_path, split="final")
    with pytest.raises(ValueError, match="only on the development split"):
        run_comparison(protocol, tmp_path, limit=3)
    assert not list(tmp_path.iterdir())


def test_episode_metrics_are_reproducible_and_reward_is_separate():
    protocol = load_protocol()
    seed = protocol.seeds("development").start
    with protocol.make_env() as env:
        first, moves = run_baseline(env, "B3", seed, record=True)
        env.unwrapped.rewards = Rewards(food=7.5, collision=-2.0)
        second, next_moves = run_baseline(env, "B3", seed, record=True)
    assert moves == next_moves
    assert first["reward_total"] != second["reward_total"]
    timing_and_reward = {"duration_seconds", "env_seconds", "policy_seconds", "reward_total"}
    assert {k: v for k, v in first.items() if k not in timing_and_reward} == {
        k: v for k, v in second.items() if k not in timing_and_reward
    }


def test_zero_score_efficiency_is_undefined():
    with load_protocol().make_env() as env:
        scored, _ = run_baseline(env, "B0", 1000000)
        zero, _ = run_baseline(env, "B0", 1000001)
    assert scored["steps_per_food"] == scored["steps"] / scored["food_eaten"]
    assert zero["steps_per_food"] is None
    empty_efficiency = summarize("B0", [zero])
    assert empty_efficiency["steps_per_food_mean"] is None and empty_efficiency["zero_score_episodes"] == 1
    summary = summarize("B0", [scored, zero])
    assert summary["score_mean"] == summary["score_median"] == summary["score_stddev"] == 0.5
    assert summary["steps_per_food_mean"] == scored["steps_per_food"]
    assert summary["wall_collision"] == 2


def test_phase0_v1_replay_works_from_cli(tmp_path: Path, capsys):
    fixture = tmp_path / "phase0.json"
    fixture.write_text(
        '{"version":1,"seed":0,"config":{"width":3,"height":2,"max_steps_without_food":400},'
        '"actions":[1,1,0]}', encoding="utf-8",
    )
    assert Replay.load(fixture).actions == (1, 1, 0)
    main(["replay", str(fixture)])
    info = json.loads(capsys.readouterr().out)
    assert info["won"] and info["end_reason"] == "board_filled" and info["food_eaten"] == 3
