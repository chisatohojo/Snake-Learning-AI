from copy import deepcopy

import numpy as np
import pytest
import torch

from snake_learning_ai.cnn import CNNTrainer, cnn_network, cnn_settings
from snake_learning_ai.diagnostics import GRID, inspect_state, source_for, trace
from snake_learning_ai.failure_report import cycle_period, metrics
from snake_learning_ai.game import FOOD
from snake_learning_ai.observations import FeatureObservation
from snake_learning_ai.phase3 import Agent, evaluate, save_model, verified_checkpoint
from snake_learning_ai.phase4 import config_for, select_candidate
from snake_learning_ai.planning import SnakeState, grid_geometry
from snake_learning_ai.protocol import load_protocol
from snake_learning_ai.replay import Replay


@pytest.mark.parametrize(("method", "count", "field"), [("A", 235107, 9), ("B", 234835, None), ("C", 244355, 17)])
def test_o2_models(method, count, field):
    config = config_for(method)
    assert config["observation"] == "O2" and config["capacity"] == 200_000
    if method == "A":
        assert config == cnn_settings()
    model = cnn_network(config)
    assert sum(p.numel() for p in model.parameters()) == count
    assert model(torch.zeros(2, 7, 20, 20)).shape == (2, 3)
    size = jump = 1
    for layer in model:
        if isinstance(layer, torch.nn.Conv2d):
            size += jump * (layer.kernel_size[0] - 1) * layer.dilation[0]
            jump *= layer.stride[0]
    assert (size if size > 1 else None) == field


def test_dilated_conv_outputs_and_gradients():
    config = config_for("C")
    ordinary = cnn_network(dict(config, parity=False)).double()
    parity = cnn_network(config).double()
    parity.load_state_dict(ordinary.state_dict())
    x = torch.randn(3, 7, 20, 20, dtype=torch.float64, requires_grad=True)
    a, b = ordinary(x), parity(x)
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
    ref = torch.autograd.grad(a.square().sum(), [x, *ordinary.parameters()])
    actual = torch.autograd.grad(b.square().sum(), [x, *parity.parameters()])
    torch.testing.assert_close(ref, actual, rtol=1e-10, atol=1e-12)


def test_forced_and_tail_exception():
    grid = grid_geometry(4, 4)
    # Corner, facing north. The only possible exit is east into the moving tail.
    state = SnakeState((0, 4, 5, 1), 0)
    report = inspect_state(grid, state, 15)
    assert report["safe"] == [2] and report["tail"] and report["free"] == 0
    closed = inspect_state(grid, SnakeState(state.body + (2,), 0), 15)
    assert not closed["safe"] and not closed["tail"]
    assert closed["post_food_tail"] is None


def test_static_exit_lost_after_food():
    state = SnakeState((8, 9, 10, 11, 7, 3, 2, 1, 0), 3)
    snap = inspect_state(grid_geometry(4, 4), state, 12)
    assert snap["tail"] and snap["free"] == 7
    assert snap["food_steps"] == 1 and snap["food_first"] == 1
    assert snap["post_food_tail"] is False and snap["safe"] == [1, 2]


def test_read_only_diagnostics_agree_with_environment():
    with load_protocol().make_env() as env:
        env.reset(seed=1000002)
        game = env.unwrapped._game
        for action in [0, 1, 0, 2, 0]:
            body = tuple(game.snake)
            direction = game.direction
            board = game.board.copy()
            rng = deepcopy(game.rng.bit_generator.state)
            state = SnakeState(tuple(map(GRID.index, body)), direction)
            snap = inspect_state(GRID, state, int(np.flatnonzero(board.ravel() == FOOD)[0]))
            expected = [a for a in range(3) if deepcopy(game).advance(a) != "collision"]
            assert snap["safe"] == expected
            assert body == tuple(game.snake) and direction == game.direction
            np.testing.assert_array_equal(board, game.board)
            assert rng == game.rng.bit_generator.state
            env.step(action)


def test_windows_and_protected_split():
    class Straight:
        device = "cpu"
        name = "straight"

        def greedy(self, obs):
            return 0

        def online(self, obs):
            return torch.tensor([1.0, 0.0, -1.0])

    with FeatureObservation(load_protocol().make_env()) as env:
        row = trace(Straight(), env, 1000000)
    assert row["end_reason"] == "wall_collision" and row["steps"] == 10
    assert [s["lag"] for s in row["windows"]] == [1, 5, 10]
    assert [s["body"][0] for s in row["windows"]] == [219, 215, 210]
    assert row["windows"][0]["safe"] == [1, 2]
    summary, bands, windows = metrics([row], "test", "all")
    assert summary["safe_rate"] == 1 and summary["forced"] == 0
    assert bands[0]["wall_collision_per_1000"] == 100
    assert windows[-1]["n"] == 0 and windows[-1]["mean_free"] is None
    with pytest.raises(ValueError):
        source_for("MLP-A", "final")


def test_cycles_do_not_count_as_avoided_collisions():
    row = dict(end_reason="no_food_limit", actions=[2] * 400, steps=400, moves=[400, 0, 0, 0, 0],
               seed=1000000, length=3, windows=[])
    row["period"] = cycle_period(row)
    summary, bands, _ = metrics([row], "test", "all")
    assert summary["median_period"] == 4 and summary["repeats"] == 1
    assert summary["safe_rate"] is None and summary["forced_rate"] is None
    assert bands[0]["self_collision_per_1000"] == 0
    assert bands[1]["self_collision_per_1000"] is None


@pytest.mark.parametrize("method", ["B", "C"])
def test_packed_resume_decisions_and_replay(tmp_path, method):
    torch.set_num_threads(1)
    config = dict(config_for(method), capacity=16, learning_starts=8, batch_size=4, target_interval=12)
    before = CNNTrainer("DDQN", 1729, config, "cpu")
    before.advance(27)
    verified_checkpoint(before, tmp_path, {"transition": 27})
    after = CNNTrainer("DDQN", 1729, config, "cpu")
    after.restore(tmp_path / "step-0000027.pt")
    assert before.advance(48) == after.advance(48)
    torch.testing.assert_close(before.online.state_dict(), after.online.state_dict(), rtol=0, atol=0)
    np.testing.assert_array_equal(before.buffer.data, after.buffer.data)
    path = save_model(tmp_path, method, 48, 1729, config, after.online)
    agent = Agent(path, "cpu")
    rows, replay = evaluate(after, method, [1000000])
    with agent.wrapper(agent.protocol.make_env()) as env:
        diagnosed = trace(agent, env, 1000000)
    assert Replay(1000000, agent.protocol.config, tuple(diagnosed["actions"])) == replay
    assert rows[0]["food_eaten"] == diagnosed["food_eaten"]
    assert np.argmax(diagnosed["q"], axis=1).tolist() == diagnosed["actions"]


def test_selection_uses_only_three_development_points(tmp_path, monkeypatch):
    from snake_learning_ai import phase4
    from snake_learning_ai.training import write_json

    monkeypatch.setattr(phase4, "ROOT", tmp_path)
    monkeypatch.setattr(phase4, "ARCHIVE", tmp_path)
    for method in phase4.METHODS:
        for name in phase4.trials(method):
            path = phase4.model_path(name)
            path.parent.mkdir(parents=True)
            path.touch()
            write_json(phase4.location(name) / "finished.json", {"steps": 1_000_000})
            for step in (800000, 900000, 1000000):
                folder = phase4.location(name) / f"development-{step}"
                folder.mkdir()
                score = {"A": 2, "B": 4, "C": 9 if step == 1000000 else 0}[method]
                write_json(folder / "summary.json", dict(policy=name, transition=step, episodes=50, score_mean=score))
    assert select_candidate() == {"scores": {"A": 2, "B": 4, "C": 3}, "candidate": "B"}
