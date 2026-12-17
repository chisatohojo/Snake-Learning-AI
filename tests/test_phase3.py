import gymnasium as gym
import numpy as np
import pytest
import torch

from snake_learning_ai import ENV_ID
from snake_learning_ai.cnn import CNNTrainer, PackedReplay, cnn_network, cnn_settings
from snake_learning_ai.game import GameConfig
from snake_learning_ai.observations import BoardObservation
from snake_learning_ai.phase3 import (
    Agent, assess, evaluate, experiment, load_state, new_trials, save_model, verified_checkpoint,
)
from snake_learning_ai.protocol import load_protocol


def test_cnn_and_paired_trials():
    model = cnn_network(cnn_settings())
    assert model(torch.zeros(2, 7, 20, 20)).shape == (2, 3)
    assert sum(p.numel() for p in model.parameters()) == 235107
    assert new_trials() == ["DDQN-D", "DDQN-E", "CNN-A", "CNN-B", "CNN-C", "CNN-D", "CNN-E"]
    assert list(experiment()["seeds"].values()) == [1729, 2718, 3141, 5772, 7919]


@pytest.mark.parametrize("event", ["move", "growth", "wall", "self", "truncated", "clear"])
def test_codec_on_real_transitions(event):
    config, seed, actions = {
        "move": (GameConfig(), 1, [0]),
        "growth": (GameConfig(5, 5), 1, [0]),
        "wall": (GameConfig(3, 2), 0, [0]),
        "self": (GameConfig(5, 5), 907, [0, 2, 2, 2]),
        "truncated": (GameConfig(5, 5, 1), 1, [1]),
        "clear": (GameConfig(3, 2), 0, [1, 1, 0]),
    }[event]
    with BoardObservation(gym.make(ENV_ID, config=config)) as env:
        obs, _ = env.reset(seed=seed)
        for action in actions:
            before = obs
            obs, reward, terminated, truncated, info = env.step(action)
        assert (reward, terminated, truncated) == {
            "move": (0, False, False), "growth": (1, False, False),
            "wall": (-1, True, False), "self": (-1, True, False),
            "truncated": (0, False, True), "clear": (1, True, False)
        }[event]
        assert info["won"] == (event == "clear")

    def embed(state):
        # The production format is fixed at 20x20. Pad the small boundary fixtures.
        padded = np.zeros((7, 20, 20), dtype=np.float32)
        padded[:3, :config.height, :config.width] = state[:3]
        padded[3:] = state[3:, :1, :1]
        return padded

    buffer = PackedReplay(2)
    for _ in range(3):
        buffer.add(embed(before), action, reward, embed(obs), terminated, truncated)
    assert buffer.total == 3 and buffer.data.shape == (2, 206)
    batch = buffer.sample(np.random.default_rng(0), 2, "cpu")
    old, new, choices, rewards, ends = buffer.tensors(batch)
    assert torch.all(choices == action) and torch.all(rewards == reward)
    assert torch.all(ends == terminated) and torch.all(batch[:, 205] == truncated)
    for source, decoded in ((before, old), (obs, new)):
        assert decoded.dtype == torch.float32
        np.testing.assert_array_equal(decoded[0].numpy(), embed(source))


def test_cnn_resume_evaluation_and_rotation(tmp_path):
    torch.set_num_threads(1)
    config = dict(cnn_settings(), capacity=16, learning_starts=8, batch_size=4, target_interval=12)
    trainer = CNNTrainer("DDQN", 5772, config, "cpu")
    for step in (10, 20, 30):
        trainer.advance(step)
        verified_checkpoint(trainer, tmp_path, {"transition": step})
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == ["step-0000020.pt", "step-0000030.pt"]
    restored = CNNTrainer("DDQN", 5772, config, "cpu")
    restored.restore(tmp_path / "step-0000030.pt")
    model = save_model(tmp_path / "models", "CNN-D", 30, 5772, config, trainer.online)
    seeds = load_protocol().seeds("development")[:2]
    rows, replay = evaluate(trainer, "CNN-D", seeds)
    _, standalone = evaluate(Agent(model, "cpu"), "CNN-D", seeds)
    assert standalone == replay
    with trainer.protocol.make_env() as env:
        (_, info), steps = replay.play(env)
        for _, _, _, _, info in steps:
            pass
        row = next(row for row in rows if row["seed"] == replay.seed)
        assert all(row[k] == info[k] for k in ("steps", "food_eaten", "end_reason"))
    with pytest.raises(ValueError):
        assess(model, tmp_path, "comparison", "cpu")
    with pytest.raises(ValueError):
        assess(model, tmp_path, "final", "cpu")
    assert trainer.advance(50) == restored.advance(50)
    torch.testing.assert_close(trainer.online.state_dict(), restored.online.state_dict(), rtol=0, atol=0)
    np.testing.assert_array_equal(trainer.buffer.data, restored.buffer.data)


def test_packed_buffer_preserves_orientation_and_replaces_only_oldest():
    buffer = PackedReplay(4)
    rng = np.random.default_rng(5772)
    states = []
    for index in range(6):
        cells = rng.integers(0, 4, size=(20, 20))
        planes = np.zeros((7, 20, 20), dtype=np.float32)
        for cell in (1, 2, 3):
            planes[cell - 1] = cells == cell
        planes[3 + index % 4].fill(1)
        states.append(planes)
    for index in range(5):
        buffer.add(states[index], index % 3, 0, states[index + 1], False, False)
    batch = torch.from_numpy(buffer.data[[1, 2, 3, 0]])
    current, following, *_ = buffer.tensors(batch)
    np.testing.assert_array_equal(current.numpy(), states[1:5])
    np.testing.assert_array_equal(following.numpy(), states[2:6])


def test_failed_checkpoint_verification_keeps_both_generations(tmp_path, monkeypatch):
    config = dict(cnn_settings(), capacity=20)
    trainer = CNNTrainer("DDQN", 7919, config, "cpu")
    for step in (5, 10):
        trainer.advance(step)
        verified_checkpoint(trainer, tmp_path, {"transition": step})
    trainer.advance(15)

    def corrupt_snapshot(path):
        state = load_state(path)
        state["buffer"][0, 0] ^= 1
        return state

    monkeypatch.setattr("snake_learning_ai.phase3.load_state", corrupt_snapshot)
    with pytest.raises(ValueError, match="replay data mismatch"):
        verified_checkpoint(trainer, tmp_path, {"transition": 15})
    assert sorted(path.stem for path in tmp_path.glob("*.json")) == ["step-0000005", "step-0000010"]
    trainer.restore(tmp_path / "step-0000010.pt")
    assert trainer.steps == 10
