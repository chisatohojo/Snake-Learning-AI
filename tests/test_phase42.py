import hashlib

import numpy as np
import pytest
import torch

from snake_learning_ai.cnn import CNNTrainer
from snake_learning_ai.dqn import epsilon
from snake_learning_ai.phase3 import Agent, evaluate, read, save_model, train_one
from snake_learning_ai.phase4 import SEEDS, config_for
from snake_learning_ai.phase42 import END, START
from snake_learning_ai.phase43 import Decisions, board_mask, episode, exact_mask, pick
from snake_learning_ai.observations import BoardObservation
from snake_learning_ai.protocol import load_protocol


def test_wide_schedule_unchanged():
    config = config_for("C")
    assert config["steps"] == START
    assert [epsilon(n, config) for n in (START, START + 1, END)] == [0.05] * 3
    assert (END - START) // config["update_interval"] == 250000
    assert (END - START) * len(SEEDS) == 5000000


def test_extension_from_old_and_new_boundaries(tmp_path):
    torch.set_num_threads(1)
    config = dict(config_for("C"), steps=20, capacity=16, checkpoint_interval=10,
                  learning_starts=8, target_interval=12, development_interval=100,
                  batch_size=4, decay_steps=12)
    name = "Wide-A"
    ref = CNNTrainer("DDQN", SEEDS["A"], config, "cpu")
    ref.advance(20)
    original = tmp_path / "original.pt"
    ref.save(original)
    digest = hashlib.sha256(original.read_bytes()).digest()
    extended = tmp_path / "extension"
    train_one(extended, name, "cpu", board_config=config, initial_checkpoint=original, until=40)
    train_one(extended, name, "cpu", board_config=config, initial_checkpoint=original, until=60)
    assert hashlib.sha256(original.read_bytes()).digest() == digest
    expected, _ = ref.advance(60)
    folder = extended / name
    logs = [read(folder / f"step-{step:07d}.episodes") for step in (30, 40, 50, 60)]
    assert sum(logs, []) == expected
    assert not (folder / "step-0000020.json").exists()
    assert len(list((folder / "checkpoints").glob("*.pt"))) == 2
    restored = CNNTrainer("DDQN", SEEDS["A"], config, "cpu")
    restored.restore(folder / "checkpoints" / "step-0000060.pt")
    assert restored.updates == ref.updates and restored.steps == 60
    assert restored.actions == ref.actions and restored.episode_seed == ref.episode_seed
    np.testing.assert_array_equal(restored.buffer.data, ref.buffer.data)
    np.testing.assert_array_equal(restored.obs, ref.obs)
    for key in ("online", "target", "optimizer"):
        torch.testing.assert_close(getattr(restored, key).state_dict(), getattr(ref, key).state_dict(),
                                   rtol=0, atol=0)
    assert restored.advance(80) == ref.advance(80)
    with pytest.raises(ValueError):
        train_one(extended, name, "cpu", board_config=config, initial_checkpoint=original, until=50)


@pytest.mark.parametrize(("mask", "expected"), [(0, 1), (1, 0), (2, 1), (4, 2), (5, 0), (7, 1)])
def test_candidate_argmax_and_empty_fallback(mask, expected):
    assert pick([1, 2, 1], mask) == expected


def corner(tail, blocked=True):
    from collections import deque
    from snake_learning_ai.game import BODY, FOOD, HEAD, GameConfig, SnakeGame

    game = SnakeGame(GameConfig(), np.random.default_rng(1))
    game.board.fill(0)
    body = [(0, 0), (0, 1), (1, 1), (1, 0)]
    if not tail:
        body.append((2, 0))
    if not blocked:
        body = [(1, 0), (1, 1), (2, 1), (2, 0)]
    game.snake = deque(body)
    game.direction = 0
    for x, y in body:
        game.board[y, x] = BODY
    game.board[0, body[0][0]] = HEAD
    game.board[9, 9] = FOOD
    with BoardObservation(load_protocol().make_env()) as wrapper:
        obs = wrapper.observation(dict(board=game.board, direction=game.direction))
    return game, obs


def test_tail_only_fallback_and_privilege():
    game, obs = corner(True)
    assert board_mask(obs) == 0 and exact_mask(game) == 4
    original = obs.copy()
    m1, m2 = Decisions("M1"), Decisions("M2")
    assert m1(obs, 0, [9, 4, 1], game) == 0
    assert m1.counts["fallback"] == m1.counts["tail_only"] == m1.counts["avoidable"] == 1
    assert m2(obs, 0, [9, 4, 1], game) == 2
    assert m2.counts["changed"] == m2.counts["prevented"] == 1
    np.testing.assert_array_equal(obs, original)
    assert game.advance(2) == "move"


def test_m1_rejects_safe_q_winner():
    game, obs = corner(True, blocked=False)
    assert board_mask(obs) == 2 and exact_mask(game) == 6
    m1 = Decisions("M1")
    assert m1(obs, 2, [-1, 1, 2], game) == 1
    assert m1.counts["tail_top"] == m1.counts["safe_redirect"] == 1
    assert m1.counts["prevented"] == 0
    assert Decisions("M2")(obs, 2, [-1, 1, 2], game) == 2


@pytest.mark.parametrize("mode", ["M0", "M1", "M2"])
def test_all_directions_blocked(mode):
    game, obs = corner(False)
    selector = Decisions(mode)
    assert selector(obs, 1, [1, 2, 0], game) == 1
    assert selector.counts["forced"] == 1 and selector.counts["changed"] == 0
    assert selector.counts["fallback"] == int(mode != "M0")


def test_assistance_independent_and_development_only(tmp_path):
    torch.set_num_threads(1)
    config = dict(config_for("C"), capacity=16)
    trainer = CNNTrainer("DDQN", 1729, config, "cpu")
    path = save_model(tmp_path, "Wide-A", END, 1729, config, trainer.online)
    agent = Agent(path, "cpu")
    seed = 1000000
    _, ref = evaluate(agent, agent.name, [seed])
    with agent.wrapper(agent.protocol.make_env()) as env:
        for mode in ("M0", "M1", "M2"):
            row = episode(agent, env, seed, mode)
            assert row == episode(agent, env, seed, mode)
            if mode == "M0":
                assert tuple(row["actions"]) == ref.actions
            if mode == "M2":
                assert row["counts"].get("avoidable", 0) == 0
        with pytest.raises(ValueError):
            episode(agent, env, 2000000, "M1")
    torch.testing.assert_close(agent.online.state_dict(), trainer.online.state_dict(), atol=0, rtol=0)
