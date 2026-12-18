import numpy as np
import pytest
import torch

from snake_learning_ai.cnn import CNNTrainer, PackedReplay
from snake_learning_ai.env import SnakeGridEnv
from snake_learning_ai.game import FOOD, GameConfig
from snake_learning_ai.observations import BoardObservation
from snake_learning_ai.phase3 import load_state, verified_checkpoint
from snake_learning_ai.phase4 import config_for
from snake_learning_ai.phase62 import DESIGN, GROUPS, STEPS, TRIALS, reward_config
from snake_learning_ai.reward_ddqn import (
    RewardHistory, RewardReplay, RewardTrainer, learning_reward, packed_key,
)

RULES = DESIGN["rewards"]


def test_design():
    assert GROUPS["R0"] == [f"Wide-{k}" for k in "ABCDE"]
    assert TRIALS == [f"R{i}-{k}" for i in [1, 2] for k in "ABCDE"]
    assert len(TRIALS)*STEPS == 10_000_000
    base = config_for("C")
    assert not DESIGN["training_mask"] and DESIGN["gamma"] == base["gamma"] == .99
    assert reward_config("R0") == base
    for method in ("R1", "R2"):
        assert reward_config(method) == dict(base, reward_rule=RULES[method])


@pytest.mark.parametrize("method,normal,repeated", [
    ("R0", 0., 0.), ("R1", -.005, -.005), ("R2", 0., -.05)])
def test_exclusive_penalties(method, normal, repeated):
    rule = RULES[method]
    assert learning_reward(rule, 0., False) == normal
    assert learning_reward(rule, 0., True) == repeated
    for reward in (1., -1.):
        assert learning_reward(rule, reward, True) == reward


def make_env(limit=400):
    return RewardHistory(BoardObservation(SnakeGridEnv(GameConfig(max_steps_without_food=limit))), RULES["R2"])


def test_reset_food_collision():
    with make_env() as env:
        initial, _ = env.reset(seed=14)
        assert env.seen == {packed_key(initial)}
        game = env.unwrapped._game
        game.board[game.board == FOOD] = 0
        game.board[10, 11] = FOOD
        following, reward, *_ = env.step(0)
        assert reward == 1 and env.seen == {packed_key(following)}
        assert packed_key(following) != packed_key(initial)
        while True:
            prior = env.seen.copy()
            obs, reward, done, _, info = env.step(0)
            if done:
                assert reward == -1 and info["game_reward"] == -1
                assert prior == env.seen and not env.revisits
                break
        reset, _ = env.reset(seed=91)
        assert env.seen == {packed_key(reset)} and env.game_return == 0


def test_revisit_after_turns_including_timeout():
    with make_env(7) as env:
        env.reset(seed=0)
        moves = [env.step(2) for _ in range(7)]
        assert all(packed_key(moves[i][0]) == packed_key(moves[i+4][0]) for i in range(3))
        assert [m[1] for m in moves] == [0.]*4 + [-.05]*3
        assert moves[-1][3] and moves[-1][-1]["game_return"] == 0
        assert env.revisits == 3


def test_direction_part_of_exact_key():
    with make_env() as env:
        obs, _ = env.reset(seed=37)
        original = packed_key(obs)
        obs[3:] = np.roll(obs[3:], 1, 0)
        assert len(original) == 101 and packed_key(obs) != original


def test_packed_rewards_wraparound():
    with make_env() as env:
        obs, _ = env.reset(seed=0)
        nxt = env.step(0)[0]
    replay = RewardReplay(4)
    for r, base in [(0, 0), (-.005, 0), (-.05, 0), (1, 1), (-1, -1)]:
        replay.add(obs, 2, r, nxt, base == -1, r == -.05, game_reward=base)
    assert replay.total == 5 and replay.data.shape == (4, 212)
    states, following, _, rewards, ended = replay.tensors(replay.snapshot())
    assert torch.equal(rewards, torch.tensor([-1., -.005, -.05, 1.]))
    assert ended.tolist() == [True, False, False, False]
    assert replay.data[:, 205].tolist() == [0, 0, 1, 0]
    assert PackedReplay(1).tensors(replay.snapshot()[:, :206])[3].tolist() == [-1, 0, 0, 1]
    np.testing.assert_array_equal(states[0].numpy(), obs)
    np.testing.assert_array_equal(following[-1].numpy(), nxt)


@pytest.mark.parametrize("method", ["R0", "R1", "R2"])
def test_exact_resume(tmp_path, method):
    cls = CNNTrainer if method == "R0" else RewardTrainer
    torch.set_num_threads(1)
    cfg = dict(reward_config(method), capacity=24, learning_starts=8, batch_size=4, target_interval=16)
    trainer = cls("DDQN", 1729, cfg, "cpu")
    trainer._random_action = lambda: 2
    for step in (8, 16, 24):
        trainer.advance(step)
        verified_checkpoint(trainer, tmp_path, {"transition": step})
    del trainer._random_action
    paths = sorted(tmp_path.glob("*.pt"))
    assert len(paths) == 2
    state = load_state(paths[-1])
    assert state.get("replay_version", 1) == (1 if method == "R0" else 2)
    restored = cls("DDQN", 1729, cfg, "cpu")
    restored.restore(paths[-1])
    if method == "R2":
        assert restored.env.seen == trainer.env.seen and restored.env.revisits > 0
        assert state["visited"] == sorted(k.hex() for k in trainer.env.seen)
    assert trainer.advance(100) == restored.advance(100)
    assert trainer.checkpoint_extra() == restored.checkpoint_extra()
    assert [r.bit_generator.state for r in trainer.rngs] == [r.bit_generator.state for r in restored.rngs]
    assert trainer.env.unwrapped._game.snake == restored.env.unwrapped._game.snake
    assert trainer.env.unwrapped._game.rng.bit_generator.state == restored.env.unwrapped._game.rng.bit_generator.state
    np.testing.assert_array_equal(trainer.obs, restored.obs)
    np.testing.assert_array_equal(trainer.buffer.data, restored.buffer.data)
    for k in ("optimizer", "online", "target"):
        torch.testing.assert_close(getattr(trainer, k).state_dict(), getattr(restored, k).state_dict(), rtol=0, atol=0)
    if method == "R2":
        state["visited"] = []
        torch.save(state, tmp_path / "invalid.pt")
        with pytest.raises(ValueError, match="extension"):
            restored.restore(tmp_path / "invalid.pt")


def test_observational_and_spatial_recurrence():
    from snake_learning_ai.phase62_analysis import analyze
    row = dict(seed=0, actions=[2]*400, steps=400, end_reason="no_food_limit", scores=[0]*400)
    frames = [[] for _ in row["actions"]]
    stats = analyze(row, RULES["R2"], frames)
    assert stats["cycle_period"] == 4 and stats["first_repeat"] == 5
    assert stats["ordered_revisits"] == stats["o2_revisits"] == 396
    assert stats["completed_laps"] == 99 and stats["steps_band_0"] == 400
    assert frames[-1] == [0., -.05, 1, 4]
    assert frames[0] == [0., 0., 0, 0]


def test_diagnostics_do_not_count_collision_as_revisit():
    from snake_learning_ai.phase62_analysis import analyze
    row = dict(seed=0, actions=[0]*10, steps=10, end_reason="wall_collision", scores=[0]*10)
    frames = [[] for _ in row["actions"]]
    stats = analyze(row, RULES["R1"], frames)
    assert stats["o2_revisits"] == 0 and stats["cycle_period"] is None
    assert frames[0] == [0., -.005, 0, 0]
    assert frames[-1] == [-1., -1., 0, 0]


def test_reward_validation():
    from snake_learning_ai.phase62_report import reward_means
    episode = dict(end_reason="self_collision", food_eaten=2, survival_steps=40,
                   game_return=1., episode_reward=.9, o2_revisits=2)
    assert reward_means([episode], "R2") == dict(finished=1, game_return=1., training_return=.9)
    with pytest.raises(ValueError):
        reward_means([episode], "R1")


def test_old_weights_load_for_standard_inference(tmp_path, monkeypatch):
    from snake_learning_ai import phase62
    from snake_learning_ai.cnn import cnn_network
    from snake_learning_ai.phase3 import save_model
    from snake_learning_ai.phase52_analysis import play
    torch.set_num_threads(1)
    outputs = []
    for method in GROUPS:
        cfg = reward_config(method)
        name = GROUPS[method][0]
        torch.manual_seed(1729)
        path = save_model(tmp_path/name, name, STEPS, 1729, cfg, cnn_network(cfg))
        monkeypatch.setattr(phase62, "weights", lambda *args: path)
        agent = phase62.load_agent(name, "cpu")
        assert agent.wrapper is BoardObservation
        with agent.wrapper(agent.protocol.make_env()) as env:
            row = play(agent, env, 1_000_000, "M0")
            outputs.append((row["actions"], row["q"], row["scores"]))
    assert outputs[0] == outputs[1] == outputs[2]


def test_initial_observation_is_penalized_on_return():
    with make_env() as env:
        initial, _ = env.reset(seed=0)
        # Follow a rectangle and return facing east with the original body order.
        for action in (2, 2, 0, 2, 2, 0):
            obs, reward, *_ = env.step(action)
        assert packed_key(obs) == packed_key(initial)
        assert reward == -.05 and env.revisits == 1


def test_reserve_rejects_insufficient_headroom(monkeypatch, tmp_path):
    from snake_learning_ai import phase62
    from snake_learning_ai.progress import Progress
    with Progress(tmp_path, "6.2", outputs=tmp_path) as p:
        monkeypatch.setattr(phase62, "memory", lambda: {"commit_free_mib": 4096})
        assert not phase62.ready(p) and p.state["stage"] == "waiting"
        monkeypatch.setattr(phase62, "memory", lambda: {"commit_free_mib": 8192})
        assert phase62.ready(p)


def test_seeded_result_invariant_under_diagnostics():
    from snake_learning_ai.phase62_analysis import analyze
    row = dict(seed=0, actions=[2]*400, steps=400, end_reason="no_food_limit", scores=[0]*400)
    state = torch.get_rng_state()
    frames = [[] for _ in row["actions"]]
    assert analyze(row, RULES["R2"]) == analyze(row, RULES["R1"], frames)
    assert all(frame[1] == -.005 for frame in frames)
    assert torch.equal(state, torch.get_rng_state())
