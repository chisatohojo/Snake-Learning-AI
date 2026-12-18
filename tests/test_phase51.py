from collections import deque

import numpy as np
import pytest
import torch

from snake_learning_ai.env import SnakeGridEnv
from snake_learning_ai.game import BODY, EAST, EMPTY, FOOD, HEAD, GameConfig
from snake_learning_ai.hybrid import (
    BOARD, HybridAgent, HybridNetwork, HybridObservation, HybridReplay, HybridTrainer, hybrid_config,
)
from snake_learning_ai.phase3 import evaluate, save_model, verified_checkpoint
from snake_learning_ai.phase51 import STEPS, TRIALS
from snake_learning_ai.progress import Progress, read_status


@pytest.mark.parametrize("method,width,count", [("H1", 3, 244739), ("H2", 11, 245763)])
def test_hybrid_network_and_budget(method, width, count):
    assert len(TRIALS) * STEPS == 10_000_000
    cfg = hybrid_config(method)
    model = HybridNetwork(cfg)
    assert sum(p.numel() for p in model.parameters()) == count
    assert model.head[0].in_features == 1600 + width
    x = torch.rand(2, BOARD + width)
    assert model(x).shape == (2, 3)
    encoded = model.encoder(x[:, :BOARD].reshape(-1, 7, 20, 20))
    torch.testing.assert_close(model(x), model.head(torch.cat((encoded, x[:, BOARD:]), 1)))
    assert HybridReplay(200_000, width).data.nbytes == 41_200_000 + width * 1_600_000


@pytest.mark.parametrize("width", [3, 11])
@pytest.mark.parametrize("case", ["move", "growth", "tail", "wall", "self", "timeout", "clear"])
def test_hybrid_transition(case, width):
    env = HybridObservation(SnakeGridEnv(GameConfig(20, 20, 1 if case == "timeout" else 400)), width)
    env.reset(seed=42)
    base = env.unwrapped
    game = base._game
    food = (19, 19)
    snake = [(2, 0), (1, 0), (0, 0)]
    action = 0
    if case == "growth":
        food = (3, 0)
    if case == "wall":
        action = 1
    if case in ("self", "tail"):
        snake += [(0, 1), (1, 1), (2, 1)]
        if case == "self":
            snake.append((3, 1))
        action = 2
    if case == "clear":
        snake = [(x, y) for y in range(20) for x in (range(19, -1, -1) if y % 2 == 0 else range(20))]
        food = snake.pop(0)
    game.snake = deque(snake)
    game.direction = EAST
    game.board.fill(EMPTY)
    for x, y in snake:
        game.board[y, x] = BODY
    game.board[snake[0][1], snake[0][0]] = HEAD
    game.board[food[1], food[0]] = FOOD
    raw = base._observation(game)
    obs = env.observation(raw)
    assert env.observation_space.contains(obs)
    np.testing.assert_array_equal(obs[:BOARD], env.board.observation(raw).ravel())
    np.testing.assert_array_equal(obs[BOARD:], env.o1.observation(raw)[:width])
    assert obs[BOARD + action] == int(case in ("self", "wall"))
    nxt, reward, term, trunc, info = env.step(action)
    assert term == (case in ("self", "wall", "clear"))
    assert trunc == (case == "timeout")
    assert info["won"] == (case == "clear")
    assert reward == (1 if case in ("clear", "growth") else -1 if term else 0)
    replay = HybridReplay(2, width)
    replay.add(nxt, 0, 0, nxt, False, False)
    for _ in range(2):
        replay.add(obs, action, reward, nxt, term, trunc)
    for n in (1, 2):
        batch = torch.from_numpy(replay.data[:n])
        a, b, acts, rewards, ends = replay.tensors(batch)
        assert (acts == action).all() and (rewards == reward).all()
        assert (ends == term).all() and (batch[:, 205] == trunc).all()
        for ref, got in ((obs, a), (nxt, b)):
            assert got.dtype == torch.float32
            np.testing.assert_array_equal(got.numpy(), np.stack([ref] * n))


@pytest.mark.parametrize("method", ["H1", "H2"])
def test_hybrid_restart_and_progress(tmp_path, method):
    torch.set_num_threads(1)
    cfg = dict(hybrid_config(method), capacity=32, learning_starts=8, batch_size=4, target_interval=12)
    first = HybridTrainer("DDQN", 1729, cfg, "cpu")
    first.advance(48)
    verified_checkpoint(first, tmp_path, {"transition": 48})
    restored = HybridTrainer("DDQN", 1729, cfg, "cpu")
    restored.restore(tmp_path / "step-0000048.pt")
    with Progress(tmp_path, "5.1", outputs=tmp_path, total_transitions=160) as p:
        p.training(method+"-A", 1729, completed_steps=80, steps=restored.steps, budget=80)
        assert read_status(tmp_path)["transitions"] == 128
        assert first.advance(80) == restored.advance(80, progress=p)
        torch.testing.assert_close(first.online.state_dict(), restored.online.state_dict(), rtol=0, atol=0)
        np.testing.assert_array_equal(first.buffer.data, restored.buffer.data)
        p.stage("trained")
        assert read_status(tmp_path)["transitions"] == 160
        p.stage("evaluation")
        name = method+"-A"
        path = save_model(tmp_path, name, 80, 1729, hybrid_config(method), restored.online)
        agent = HybridAgent(path, "cpu")
        seeds = agent.protocol.seeds("development")[:3]
        _, replay = evaluate(agent, name, seeds, progress=p)
        assert evaluate(first, name, seeds)[1] == replay
        p.stage("done")
    assert read_status(tmp_path)["evaluated"] == 3


def test_fixed_endpoint_and_viewer(tmp_path, monkeypatch):
    from snake_learning_ai import phase51_analysis as analysis
    from snake_learning_ai.phase4_media import save_clip
    from snake_learning_ai.phase51_media import annotate, capture
    from snake_learning_ai.replay import Replay

    torch.set_num_threads(1)
    cfg = hybrid_config("H2")
    model = HybridNetwork(cfg)
    name = "H2-A"
    path = save_model(tmp_path, name, 900000, 1729, cfg, model)
    monkeypatch.setattr(analysis, "weights", lambda _: path)
    with pytest.raises(ValueError, match="Unexpected comparison model"):
        analysis.endpoint(name, "cpu")
    path = save_model(tmp_path, name, STEPS, 1729, cfg, model)
    agent = analysis.endpoint(name, "cpu")
    seed = agent.protocol.seeds("development")[0]
    row, features = capture(agent, seed)
    repeated, _ = capture(analysis.endpoint(name, "cpu"), seed)
    analysis.same_trace(row, repeated)
    clip = save_clip(tmp_path, row, "inputs")
    annotate(clip, features)
    assert all(len(frame[11]) == 11 for frame in clip["frames"])
    assert [frame[4] for frame in clip["frames"]] == np.argmax(row["q"], axis=1).tolist()
    assert list(Replay.load(tmp_path / clip["file"]).actions) == row["actions"]
    outcome = analysis.outcomes(row, "H2")
    assert outcome["avoidable"] + outcome["forced"] == int(row["end_reason"] in analysis.COLLISIONS)


def test_paired_metrics_and_failure_classes():
    from snake_learning_ai.phase51_analysis import metrics, outcomes
    rows = []
    for letter, safe, score in (("A", [0], 0), ("B", [], 30)):
        row = dict(policy="H1-" + letter, seed=1000000, food_eaten=score, length=score+3,
                   occupancy=(score+3)/400, steps=100, survival_steps=99, end_reason="self_collision",
                   won=False, windows=[{"safe": safe}])
        rows.append(outcomes(row, "H1"))
    summary = metrics("H1", rows, STEPS)
    assert summary["avoidable"] == summary["forced"] == 1
    assert summary["score_mean"] == summary["trial_sd"] == 15
    assert summary["self_per_1000"] == 10 and summary["reach_30"] == 0.5
    assert summary["steps_per_food"] == 100/30
