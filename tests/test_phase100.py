from collections import deque

import numpy as np
import pytest
import torch

from snake_learning_ai.cnn import PackedReplay, ParityConv2d, cnn_network
from snake_learning_ai.game import BODY, EAST, FOOD, HEAD
from snake_learning_ai.observations import BoardObservation
from snake_learning_ai.order import OrderObservation, OrderReplay, OrderTrainer, initialized, settings
from snake_learning_ai.phase3 import load_state, save_model, verified_checkpoint
from snake_learning_ai.phase4 import SEEDS, config_for
from snake_learning_ai.phase90 import same_state
from snake_learning_ai.phase100_eval import exposure, variants
from snake_learning_ai.progress import Progress
from snake_learning_ai.protocol import load_protocol


@pytest.mark.parametrize("seed", SEEDS.values())
def test_paired_initialization(seed):
    torch.manual_seed(seed)
    reference = cnn_network(config_for("C"))
    rng = torch.get_rng_state()
    torch.manual_seed(seed)
    model = initialized(settings())
    assert torch.equal(torch.get_rng_state(), rng)
    assert sum(v.numel() for v in model.parameters()) == 244643
    assert isinstance(model[4], ParityConv2d)
    assert not model[0].weight[:, 7].count_nonzero()
    for i, (a, b) in enumerate(zip(reference.parameters(), model.parameters(), strict=True)):
        assert torch.equal(a, b if i else b[:, :7])
    x = torch.rand(4, 8, 20, 20)
    q = model(x)
    torch.testing.assert_close(q, reference(x[:, :7]), atol=1e-6, rtol=1e-5)
    q.sum().backward()
    assert model[0].weight.grad[:, 7].norm() > 0


@pytest.mark.parametrize("event", ["move", "food", "tail", "self_collision", "wall_collision",
                                   "no_food_limit", "board_filled"])
def test_order_codec(event):
    with OrderObservation(load_protocol().make_env()) as env:
        env.reset(seed=0)
        game = env.unwrapped._game
        snake = [(10, 10), (9, 10), (8, 10)]
        food = (11, 10) if event == "food" else (0, 0)
        if event in ("tail", "self_collision"):
            snake = [(10, 10), (9, 10), (9, 11), (10, 11)]
            if event == "self_collision":
                snake.append((11, 11))
        if event == "wall_collision":
            snake = [(19, 10), (18, 10), (17, 10)]
        if event == "no_food_limit":
            game.steps_without_food = 399
        if event == "board_filled":
            snake = [(x if y % 2 == 0 else 19-x, y) for y in range(20) for x in range(20)]
            food = snake.pop(19)
            snake[:19] = snake[:19][::-1]
            # Connect x=0 to the next row by reversing its traversal.
            snake[19:] = [(x if y % 2 else 19-x, y) for y in range(1, 20) for x in range(20)]
        game.snake = deque(snake)
        game.direction = EAST
        game.board.fill(0)
        for i, (x, y) in enumerate(snake):
            game.board[y, x] = BODY if i else HEAD
        game.board[food[1], food[0]] = FOOD
        raw = env.unwrapped._observation(game)
        before = env.observation(raw)
        with BoardObservation(load_protocol().make_env()) as base:
            np.testing.assert_array_equal(before[:7], base.observation(raw))
        assert before.dtype == np.float32 and env.observation_space.contains(before)
        for i, (x, y) in enumerate(snake):
            assert before[7, y, x] == np.float32((len(snake)-i)/400)
        assert not before[7, food[1], food[0]]
        action = 2 if event in ("tail", "self_collision") else 0
        after, reward, term, trunc, info = env.step(action)
        assert info["end_reason"] == (None if event in ("food", "move", "tail") else event)
        if event == "tail":
            assert game.snake[0] == snake[-1]
        if event == "board_filled":
            assert after[7].max() == 1 and after[7].min() == np.float32(1/400)
        replay = OrderReplay(1)
        replay.add(before, 1, 0, before, False, False)
        replay.add(before, action, reward, after, term, trunc)
        assert replay.total == 2 and replay.data.nbytes == 406
        a, b, act, rew, ends = replay.tensors(replay.snapshot())
        np.testing.assert_array_equal(a[0], before)
        np.testing.assert_array_equal(b[0], after)
        assert (act.item(), rew.item(), ends.item(), bool(replay.data[0, 205])) == (action, reward, term, trunc)
        old = PackedReplay(1)
        old.add(before[:7], action, reward, after[:7], term, trunc)
        np.testing.assert_array_equal(old.data, replay.data[:, :206])


def test_order_resume_and_progress(tmp_path):
    cfg = dict(settings(), capacity=17, learning_starts=8, batch_size=4, target_interval=12)
    t = OrderTrainer(101, "cpu", cfg)
    t.advance(32)
    assert t.online[0].weight[:, 7].norm() > 0
    verified_checkpoint(t, tmp_path, {})
    expected = t.advance(68)
    t.save(tmp_path/"continuous.pt")
    trainer = OrderTrainer(101, "cpu", cfg)
    trainer.restore(tmp_path/"step-0000032.pt")
    with Progress(tmp_path/"trial", "10.0", outputs=tmp_path) as p:
        p.training("check", 101, completed_steps=0, steps=32, budget=68)
        assert expected == trainer.advance(68, progress=p)
        assert p.state["transitions"] == 68
    trainer.save(tmp_path/"restored.pt")
    same_state(load_state(tmp_path/"continuous.pt"), load_state(tmp_path/"restored.pt"))
    np.testing.assert_array_equal(t.obs, trainer.obs)
    path = save_model(tmp_path, "test", 68, 101, cfg, trainer.online)
    model = cnn_network(cfg)
    model.load_state_dict(load_state(path)["online"])
    x = torch.from_numpy(t.obs[None])
    assert torch.equal(model(x), trainer.online(x))


def test_ood_keeps_masks_and_original():
    with OrderObservation(load_protocol().make_env()) as env:
        sample = torch.from_numpy(env.reset(seed=0)[0][None])
    copy = sample.clone()
    zero, reverse = variants(sample)
    assert not zero[:, 7].count_nonzero()
    assert torch.equal(zero[:, :7], reverse[:, :7])
    assert torch.equal(sample, copy)
    assert reverse[0, 7, 10, 10] == 1/400
    assert reverse[0, 7, 10, 8] == 3/400
    assert torch.equal(list(variants(reverse))[1], sample)


def test_loss_bands_and_censoring():
    state = dict(length=29, tail=True, safe=2, hunger=12, split=False, free=371)
    rows = [state, dict(state, length=30, tail=False, hunger=0, safe=0)]
    counts = exposure(rows, "self_collision")
    assert counts[20]["lost"] == 0 and counts[30]["lost"] == 1
    assert counts[30]["eat_trap"] == counts[30]["forced"] == counts[30]["hit10"] == 1
    censored = exposure(rows, "no_food_limit")[30]
    assert censored["valid50"] == 0 and not censored["forced"]


def test_memory_resume_with_save_margin(tmp_path, monkeypatch):
    from snake_learning_ai import phase100

    readings = iter([4863, 4750, 4864])
    waits = []
    monkeypatch.setattr(phase100, "memory", lambda: {"commit_free_mib": next(readings)})
    monkeypatch.setattr(phase100, "sleep", waits.append)
    with Progress(tmp_path/"trial", "10.0", outputs=tmp_path) as p:
        p.stage("saving", detail="test", transitions=123)
        phase100.guard(p)
        assert p.state["stage"] == "saving" and p.state["transitions"] == 123
        assert waits == [5]


def test_repeated_pairs_and_empty_band():
    from snake_learning_ai.phase100_report import bootstrap, spatial

    assert bootstrap([2]*5) == [2, 2]
    assert bootstrap([1, 0, -1, 3, 4]) == bootstrap([1, 0, -1, 3, 4])
    rows = [dict(name="A", seed=7, length=i, steps=10, lost=1) for i in (30, 40)]
    both = spatial(rows, "30+")
    assert both["episodes"] == 1 and both["steps"] == 20 and both["lost_1k"] == 100
    assert spatial(rows, 60)["tail_rate"] is None


def test_replay_roundtrip_mixed_lengths():
    buffer = OrderReplay(3)
    with OrderObservation(load_protocol().make_env()) as env:
        rows = []
        for seed in range(6):
            before = env.reset(seed=seed)[0]
            game = env.unwrapped._game
            game.board[game.board == FOOD] = 0
            game.board[10, 11] = FOOD
            before = env.observation(env.unwrapped._observation(game))
            after, reward, term, trunc, _ = env.step(0 if seed % 2 else 1)
            rows.append((before, after))
            buffer.add(before, seed % 2 == 0, reward, after, term, trunc)
        assert buffer.total == 6
        x, y, *_ = buffer.tensors(buffer.snapshot())
        np.testing.assert_array_equal(x, np.stack([a for a, b in rows[-3:]]))
        np.testing.assert_array_equal(y, np.stack([b for a, b in rows[-3:]]))
