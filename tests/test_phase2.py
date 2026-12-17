import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from snake_learning_ai.dqn import ReplayBuffer, Trainer, epsilon, settings, td_target
from snake_learning_ai.replay import Replay
from snake_learning_ai.training import assessment, evaluate, run_trial


@pytest.fixture
def config():
    torch.set_num_threads(1)
    return dict(settings(), capacity=60, batch_size=8, learning_starts=16, target_interval=40,
                steps=120, checkpoint_interval=40, development_interval=80)


def test_target_uses_only_termination_and_online_selection_for_double():
    target = torch.tensor([[4., 2., 1.], [1., 3., 2.], [2., 5., 0.]], requires_grad=True)
    online = torch.tensor([[0., 3., 2.], [2., 0., 1.], [2., 0., 1.]])
    rewards = torch.tensor([1., -1., 0.])
    terminated = torch.tensor([False, True, False])
    dqn = td_target(rewards, terminated, target, 0.5)
    double = td_target(rewards, terminated, target, 0.5, online)
    assert not dqn.requires_grad and not double.requires_grad
    torch.testing.assert_close(dqn, torch.tensor([3., -1., 2.5]))
    torch.testing.assert_close(double, torch.tensor([2., -1., 1.]))


def test_buffer_wrap_and_truncation():
    buffer = ReplayBuffer(2)
    for index in range(3):
        buffer.add(np.full(11, index), 1, -1, np.full(11, index + 1), index == 1, index == 2)
    assert buffer.data.flags.c_contiguous and buffer.data.dtype == np.float32
    assert buffer.total == 3
    np.testing.assert_array_equal(buffer.data[:, [0, 11, 24, 25]], [[2, 3, 0, 1], [1, 2, 1, 0]])
    assert buffer.sample(np.random.default_rng(0), 4, "cpu").shape == (4, 26)


def test_epsilon_schedule():
    assert [epsilon(step, settings()) for step in (0, 250000, 500000, 1000000)] == pytest.approx(
        [1, 0.525, 0.05, 0.05]
    )


def test_paired_seeds_and_target_schedule(config):
    dqn = Trainer("DQN", 1729, config, "cpu")
    ddqn = Trainer("DDQN", 1729, config, "cpu")
    assert dqn.episode_seed == ddqn.episode_seed in range(1000000)
    torch.testing.assert_close(dqn.online.state_dict(), ddqn.online.state_dict())
    initial = deepcopy(dqn.target.state_dict())
    dqn.advance(15)
    assert dqn.updates == 0
    dqn.advance(39)
    assert dqn.updates == 6
    torch.testing.assert_close(initial, dqn.target.state_dict())
    dqn.advance(40)
    torch.testing.assert_close(dqn.target.state_dict(), dqn.online.state_dict())


@pytest.mark.parametrize("algorithm", ["DQN", "DDQN"])
def test_resume_after_wrap_and_independent_greedy_evaluation(algorithm, config, tmp_path):
    trainer = Trainer(algorithm, 123, config, "cpu")
    trainer.advance(75)
    checkpoint = tmp_path / "saved.pt"
    trainer.save(checkpoint)
    rows, replay = evaluate(trainer, algorithm, range(1000000, 1000003))
    recording = tmp_path / "episode.json"
    replay.save(recording)
    with trainer.protocol.make_env() as env:
        (_, info), steps = Replay.load(recording).play(env)
        for _, _, _, _, info in steps:
            pass
    selected = next(row for row in rows if row["seed"] == replay.seed)
    assert all(info[k] == selected[k] for k in ("steps", "food_eaten", "end_reason", "survival_steps"))
    restored = Trainer(algorithm, 123, config, "cpu")
    restored.restore(checkpoint)
    assert restored.steps == 75
    assert trainer.advance(150) == restored.advance(150)
    assert restored.steps == trainer.steps == 150
    assert restored.updates == trainer.updates
    assert restored.actions == trainer.actions
    np.testing.assert_array_equal(trainer.buffer.data, restored.buffer.data)
    for model in ("online", "target", "optimizer"):
        torch.testing.assert_close(getattr(trainer, model).state_dict(), getattr(restored, model).state_dict(),
                                   rtol=0, atol=0)


def test_timeout_stores_last_observation_before_reset(config, monkeypatch):
    trainer = Trainer("DQN", 1729, config, "cpu")
    original = trainer.env.step
    final = []

    def timeout(action):
        obs, reward, terminated, _, info = original(action)
        final.append(obs.copy())
        return obs, reward, terminated, True, dict(info, end_reason="no_food_limit")

    monkeypatch.setattr(trainer.env, "step", timeout)
    trainer.advance(1)
    np.testing.assert_array_equal(trainer.buffer.data[0, 11:22], final[0])
    assert not np.array_equal(trainer.obs, final[0])
    assert tuple(trainer.buffer.data[0, 24:]) == (0, 1)


def test_run_resume_and_fixed_evaluation_guards(config, monkeypatch, tmp_path):
    monkeypatch.setattr("snake_learning_ai.training.settings", lambda: config)
    def small_evaluation(trainer, name, seeds):
        assert len(seeds) in (50, 100)
        return evaluate(trainer, name, range(1000000, 1000003))

    monkeypatch.setattr("snake_learning_ai.training.evaluate", small_evaluation)
    trainer = Trainer("DQN", 1729, config, "cpu")
    with pytest.raises(ValueError):
        assessment(trainer, "DQN-A", tmp_path, "comparison")
    with pytest.raises(ValueError):
        assessment(trainer, "DQN-A", tmp_path, "final")
    run_trial(tmp_path, "DQN", "A", "cpu")
    folder = tmp_path / "DQN-A"
    checkpoints = sorted(folder.glob("step-*.pt"))
    assert len(checkpoints) == 3
    timestamp = checkpoints[-1].stat().st_mtime_ns
    run_trial(tmp_path, "DQN", "A", "cpu")
    assert checkpoints[-1].stat().st_mtime_ns == timestamp
    rows = json.loads((folder / "comparison-120" / "episodes.json").read_text())
    assert [row["seed"] for row in rows] == list(range(1000000, 1000003))
