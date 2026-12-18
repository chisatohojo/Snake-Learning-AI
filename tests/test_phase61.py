import numpy as np
import pytest
import torch

from snake_learning_ai.cnn import CNNTrainer, PackedReplay, cnn_network
from snake_learning_ai.dqn import td_target
from snake_learning_ai.phase3 import verified_checkpoint
from snake_learning_ai.phase4 import SEEDS, config_for
from snake_learning_ai.phase61 import DESIGN, GROUPS, STEPS, TRIALS, gamma_config
from snake_learning_ai.progress import Progress, read_status


def test_experiment_budget_and_baseline():
    assert GROUPS["G0"] == [f"Wide-{k}" for k in "ABCDE"]
    assert TRIALS == [f"G{i}-{k}" for i in (1, 2) for k in "ABCDE"]
    assert len(TRIALS)*STEPS == 10_000_000
    assert list(SEEDS.values()) == [1729, 2718, 3141, 5772, 7919]
    assert DESIGN["primary"] == DESIGN["development"] == "M0"
    assert DESIGN["evaluation"] == ["M0", "M1", "M2"]
    assert not DESIGN["training_mask"]


@pytest.mark.parametrize("key,gamma", [("G0", .990), ("G1", .995), ("G2", .999)])
def test_only_discount_changes(key, gamma):
    cfg = gamma_config(key)
    assert cfg == dict(config_for("C"), gamma=gamma)
    assert sum(p.numel() for p in cnn_network(cfg).parameters()) == 244355
    assert cfg["observation"] == "O2"
    assert cfg["architecture"]["linear"] == [1600, 128, 3]
    rewards = torch.tensor([1., -1., 0.])
    terminated = torch.tensor([False, True, False])
    online = torch.tensor([[1., 8., 2.]]).repeat(3, 1)
    target = torch.tensor([[9., 2., 7.]]).repeat(3, 1)
    actual = td_target(rewards, terminated, target, cfg["gamma"], online)
    torch.testing.assert_close(actual, torch.tensor([1+2*gamma, -1., 2*gamma]))


@pytest.mark.parametrize("method", ["G1", "G2"])
def test_resume_and_gamma_guard(tmp_path, method):
    torch.set_num_threads(1)
    cfg = dict(gamma_config(method), batch_size=4, learning_starts=8, capacity=16, target_interval=16)
    trainer = CNNTrainer("DDQN", 1729, cfg, "cpu")
    assert type(trainer.buffer) is PackedReplay and trainer.buffer.data.shape == (16, 206)
    for step in (16, 32, 48):
        trainer.advance(step)
        verified_checkpoint(trainer, tmp_path, {"transition": step})
    files = sorted(tmp_path.glob("*.pt"))
    assert len(files) == 2
    wrong = CNNTrainer("DDQN", 1729, dict(cfg, gamma=.99), "cpu")
    with pytest.raises(ValueError):
        wrong.restore(files[-1])
    resumed = CNNTrainer("DDQN", 1729, cfg, "cpu")
    resumed.restore(files[-1])
    with Progress(tmp_path, "6.1", outputs=tmp_path, total_transitions=144) as p:
        p.training(method+"-A", 1729, completed_steps=72, steps=resumed.steps, budget=72)
        assert read_status(tmp_path)["transitions"] == 120
        assert trainer.advance(72) == resumed.advance(72, progress=p)
        p.stage("trained")
        assert read_status(tmp_path)["transitions"] == 144
    torch.testing.assert_close(trainer.online.state_dict(), resumed.online.state_dict(), rtol=0, atol=0)
    np.testing.assert_array_equal(trainer.buffer.data, resumed.buffer.data)


def test_stability_uses_last_twenty_equal_windows():
    from snake_learning_ai.phase61_report import stability
    logs = [dict(train_seconds=1., updates=i, mean_q=i, gradient_norm=i*2, loss=i*3, clipped=i,
                 max_norm=10+i, max_loss=30+i, max_abs_mean_q=i+1, rss_mib=100, available_mib=80,
                 vram_used_mib=120, commit_free_mib=200) for i in range(100)]
    summary = stability("G2", "G2-A", logs)
    assert summary["late_mean_q"] == 89.5
    assert summary["late_loss"] == 268.5 and summary["late_gradient_norm"] == 179
    assert summary["peak_interval_mean_q"] == 99 and summary["max_abs_mean_q"] == 100
    assert summary["clipped"] == 4950
    assert stability("G0", "Wide-A", logs)["clipped"] is None


def test_gamma_pairing_preserves_environment_seed():
    from snake_learning_ai.phase61_report import MODES, paired
    scores = {(method, mode, key): np.array([1+i, 4, 8-i*2])
              for i, method in enumerate(GROUPS) for mode in MODES for key in SEEDS}
    pairs = paired(scores)
    assert len(pairs) == 9
    for row in pairs:
        assert row["wins"] == row["ties"] == row["losses"] == 5
        assert row["delta"] == pytest.approx((-2 if row["difference"] == "G2-G0" else -1) / 3)


@pytest.mark.parametrize("method", ["G1", "G2"])
def test_gamma_model_identity_and_unmasked_inference(method, tmp_path, monkeypatch):
    from snake_learning_ai import phase61
    from snake_learning_ai.cnn import CNNInference
    from snake_learning_ai.phase3 import save_model
    from snake_learning_ai.phase52_analysis import CachedInference, describe, play
    torch.set_num_threads(1)
    name = method+"-A"
    cfg = gamma_config(method)
    path = save_model(tmp_path, name, STEPS, 1729, cfg, cnn_network(cfg))
    monkeypatch.setattr(phase61, "weights", lambda *args: path)
    with pytest.raises(ValueError):
        phase61.load_agent(name, "cpu", step=900_000)
    agent = phase61.load_agent(name, "cpu")
    assert type(agent.greedy) is CNNInference
    seed = agent.protocol.seeds("development")[0]
    with agent.wrapper(agent.protocol.make_env()) as env:
        original = play(agent, env, seed, "M0")
        agent.greedy = CachedInference(agent.online, "cpu")
        for mode in ("M1", "M2", "M0"):
            row = play(agent, env, seed, mode)
            summary = describe(row, method)
            if mode == "M0":
                assert original == row and summary["changed"] == 0
            if mode == "M2":
                assert not summary["avoidable"]
