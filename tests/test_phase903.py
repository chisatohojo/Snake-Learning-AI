import numpy as np
import pytest
import torch

from snake_learning_ai.collision_risk import RiskReplay, RiskTrainer, heads, selected_bce
from snake_learning_ai.phase4 import config_for
from snake_learning_ai.phase3 import load_state
from snake_learning_ai.phase90 import same_state
from snake_learning_ai.observations import BoardObservation
from snake_learning_ai.protocol import load_protocol


def collect(capacity, count):
    buf = RiskReplay(capacity)
    episodes = 0
    with BoardObservation(load_protocol().make_env()) as env:
        obs, _ = env.reset(seed=42)
        for _ in range(count):
            nxt, reward, term, trunc, _ = env.step(0)
            buf.add(obs, 0, reward, nxt, term, trunc)
            obs = nxt
            if term or trunc:
                episodes += 1
                obs, _ = env.reset(seed=42+episodes)
    return buf, episodes


@pytest.mark.parametrize("horizon", [10, 50])
def test_inclusive_collision_and_safe_endpoints(horizon):
    obs = np.zeros((7, 20, 20), np.float32)
    for outcome in (-1, 0, 1):
        buf = RiskReplay(64)
        for _ in range(horizon):
            buf.add(obs, 0, 0, obs, False, False)
        buf.add(obs, 1, outcome, obs, outcome != 0, outcome == 0)
        j = int(horizon == 50)
        assert tuple(buf.labels[0, [j, j+2]]) == (0, 1)
        assert tuple(buf.labels[1, [j, j+2]]) == (outcome == -1, 1)
        assert tuple(buf.labels[2, [j, j+2]]) == (outcome == -1, outcome != 0)
        assert not buf.pending
        frozen = buf.labels.copy()
        buf.add(obs, 0, -1, obs, True, False)
        np.testing.assert_array_equal(frozen[:horizon+1], buf.labels[:horizon+1])


def test_partial_labels_do_not_cross_episode():
    obs = np.zeros((7, 20, 20), np.float32)
    b = RiskReplay(100)
    for _ in range(24):
        b.add(obs, 1, 0, obs, False, False)
    assert b.labels[0].tolist() == [0, 0, 1, 0]
    b.add(obs, 0, -1, obs, True, False)
    assert b.labels[0].tolist() == [0, 1, 1, 1]
    assert b.labels[15].tolist() == [1, 1, 1, 1]
    b.add(obs, 0, 0, obs, False, False)
    assert not b.labels[25].any()


@pytest.mark.parametrize("capacity", [5, 21, 256])
def test_reconstruction_order_and_wrap(capacity):
    b, episodes = collect(capacity, 117)
    restored = RiskReplay(capacity)
    restored.data[:] = b.data
    restored.total = b.total
    restored.reconstruct(episodes)
    for k in ("serial", "episode", "labels"):
        np.testing.assert_array_equal(getattr(b, k), getattr(restored, k))
    assert b.pending == restored.pending
    if capacity < b.total:
        with pytest.raises(ValueError):
            b._mark(1, 0, True)
    restored.data[0, 203] = 8
    with pytest.raises(ValueError):
        restored.reconstruct(episodes)


def test_heads_rng_and_masked_loss():
    saved = torch.get_rng_state()
    model = heads(42, "cpu")
    assert torch.equal(saved, torch.get_rng_state())
    assert sum(p.numel() for p in model.parameters()) == 774
    x = torch.zeros((2, 2, 3), requires_grad=True)
    loss, counts, hits = selected_bce(x, torch.tensor([[1], [0]]), torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0]]))
    assert loss.tolist() == pytest.approx([np.log(2), 0])
    assert counts.tolist() == hits.tolist() == [1, 0]
    loss.sum().backward()
    assert torch.nonzero(x.grad).tolist() == [[0, 0, 1]]


def test_auxiliary_gradient_reaches_shared_layer():
    h = torch.randn(3, 128, requires_grad=True)
    z = torch.stack([head(h) for head in heads(19, "cpu")], dim=1)
    loss, *_ = selected_bce(z, torch.tensor([[0], [1], [2]]), torch.ones(3, 4))
    loss.sum().backward()
    assert h.grad.abs().sum() > 0


def test_resume_risk_buffer_and_heads(tmp_path):
    torch.set_num_threads(1)
    cfg = dict(config_for("C"), capacity=73, learning_starts=16, target_interval=40, batch_size=4)
    a, b = [RiskTrainer("DDQN", 1729, cfg, "cpu") for _ in range(2)]
    try:
        a.advance(153)
        a.save(tmp_path/"start.pt")
        expected = a.advance(207)
        a.save(tmp_path/"end.pt")
        b.restore(tmp_path/"start.pt")
        assert b.advance(207) == expected
        b.save(tmp_path/"copy.pt")
        same_state(load_state(tmp_path/"end.pt"), load_state(tmp_path/"copy.pt"))
        state = load_state(tmp_path/"start.pt")
        state["risk"]["serial"][0] += 1
        torch.save(state, tmp_path/"invalid.pt")
        with pytest.raises(ValueError):
            b.restore(tmp_path/"invalid.pt")
    finally:
        a.env.close()
        b.env.close()


def test_forecast_metrics_ties_and_missing_values():
    from snake_learning_ai.phase903_metrics import metrics

    exact = metrics([1, 0, 0, 1], [1., .1, .4, .5])
    assert exact["precision"] == exact["recall"] == exact["f1"] == 1.
    assert exact["roc_auc"] == exact["pr_auc"] == 1.
    tie = metrics([1, 0, 0], [0., 0., 0.])
    assert tie["precision"] is None and tie["recall"] == tie["f1"] == 0
    assert tie["roc_auc"] == .5 and tie["pr_auc"] == pytest.approx(1/3)
    assert tie["brier"] == pytest.approx(1/3)
    absent = metrics([0, 0], [.2, .1])
    assert absent["roc_auc"] is absent["pr_auc"] is absent["recall"] is None
    assert absent["f1"] is None


def test_diagnostic_censoring():
    from snake_learning_ai.phase903_eval import target

    assert target(10, "self_collision", 10) == 1
    assert target(11, "wall_collision", 10) == 0
    assert target(50, "no_food_limit", 50) == 0
    assert target(49, "no_food_limit", 50) is None
    assert target(2, "board_filled", 10) == 0
    assert target(100, "horizon", 50) == 0
