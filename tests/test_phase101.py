from collections import deque
from copy import deepcopy

import numpy as np
import pytest
import torch

from snake_learning_ai.afterstate import (
    AfterReplay, AfterTrainer, OrderObservation, Scorer, candidates, evaluate_branches,
    initialized, scores, select_next, settings, teacher, value_loss,
)
from snake_learning_ai.game import Action, FOOD, BODY, HEAD
from snake_learning_ai.phase3 import load_state, verified_checkpoint
from snake_learning_ai.phase90 import same_state
from snake_learning_ai.progress import Progress
from snake_learning_ai.protocol import load_protocol


def reference(game, a):
    """Independent oracle using the original simulator and stopping it at the draw."""
    clone = deepcopy(game)
    clone._place_food = lambda: None
    event = clone.advance(Action(a))
    x = np.zeros((8, 20, 20), np.float32)
    for i, (u, v) in enumerate(clone.snake):
        x[int(i != 0), v, u] = 1
        x[7, v, u] = (len(clone.snake)-i)/400
    x[2] = clone.board == FOOD
    x[3+clone.direction] = 1
    return x, {"food": 1, "move": 0, "collision": -1}[event], clone


def prepare(env, event):
    env.reset(seed=12)
    g = env.unwrapped._game
    body, food, action = list(g.snake), (1, 1), 0
    if event == "food":
        food = (11, 10)
    if event == "wall_collision":
        body = [(19, 10), (18, 10), (17, 10)]
    if event in ("tail", "self_collision"):
        body = [(10, 10), (9, 10), (9, 11), (10, 11)]
        if event == "self_collision":
            body.append((11, 11))
        action = 2
    if event == "no_food_limit":
        g.steps_without_food = 399
    if event == "board_filled":
        food = (19, 0)
        body = [(x, 0) for x in reversed(range(19))]
        body += [(x if y % 2 else 19-x, y) for y in range(1, 20) for x in range(20)]
    g.snake = deque(body)
    g.board.fill(0)
    for i, (x, y) in enumerate(body):
        g.board[y, x] = BODY if i else HEAD
    g.board[food[1], food[0]] = FOOD
    return env.observation(env.unwrapped._observation(g)), action


def check_oracle(g, obs):
    state = deepcopy(g.rng.bit_generator.state), list(g.snake), g.direction, g.info()
    original = obs.copy()
    before = g.board.copy()
    branches = candidates(obs, g.steps_without_food)
    reverse = candidates(obs, g.steps_without_food, [2, 1, 0])
    for i, b in enumerate(branches):
        expected, reward, clone = reference(g, i)
        np.testing.assert_array_equal(b.planes, expected)
        np.testing.assert_array_equal(reverse[2-i].planes, expected)
        assert (b.hunger, b.reward, b.reason) == (clone.steps_without_food, reward, clone.end_reason)
    assert state == (g.rng.bit_generator.state, list(g.snake), g.direction, g.info())
    np.testing.assert_array_equal(g.board, before)
    np.testing.assert_array_equal(original, obs)
    return branches


@pytest.mark.parametrize("event", ["move", "wall_collision", "self_collision", "tail", "food",
                                   "board_filled", "no_food_limit"])
def test_draw_boundary_and_replay(event):
    with OrderObservation(load_protocol().make_env()) as env:
        obs, action = prepare(env, event)
        b = check_oracle(env.unwrapped._game, obs)[action]
        after, reward, end, cut, info = env.step(action)
        assert (reward, end, cut, info["end_reason"]) == (b.reward, b.terminated, b.truncated, b.reason)
        assert b.reason == (None if event in ("move", "tail", "food") else event)
        assert b.hunger == info["steps_without_food"]
        if event == "food":
            assert not b.planes[2].any() and after[2].sum() == 1
        if event == "board_filled":
            assert end and b.planes[7].max() == 1 and b.reward == 1
        replay = AfterReplay(1)
        for _ in range(2):
            replay.add(after, b.hunger, action, reward, end, cut)
        assert replay.total == 2 and replay.data.nbytes == 209
        batch = replay.snapshot()
        assert int.from_bytes(replay.data[0, 203:205], "little") == b.hunger
        assert replay.data[0, 205:].tolist() == [action, int(reward)&255, end, cut]
        z, branches, r, d = replay.tensors(batch)
        np.testing.assert_array_equal(z[0], b.planes)
        if not end:
            for i, expected in enumerate(candidates(after, b.hunger)):
                np.testing.assert_array_equal(branches[0, i], expected.planes)
                assert r[0, i] == expected.reward and d[0, i] == expected.terminated
        if event == "food":
            other = batch.clone()
            other[0, 101:103] = torch.tensor([212, 0])
            z2, branches2, *_ = replay.tensors(other)
            assert torch.equal(z, z2) and not torch.equal(branches, branches2)


def test_randomized_afterstates_and_vectorized_transitions():
    rng = np.random.default_rng(92001)
    replay = AfterReplay(128)
    expected = []
    with OrderObservation(load_protocol().make_env()) as env:
        obs = env.reset(seed=92100)[0]
        for j in range(128):
            g = env.unwrapped._game
            # Vary current food while still using actual simulator dynamics.
            if j % 3 == 0:
                choices = [(x, y) for x, y in [(g.snake[0][0]+dx, g.snake[0][1]+dy)
                           for dx, dy in ((0,1),(0,-1),(1,0),(-1,0))]
                           if 0 <= x < 20 and 0 <= y < 20 and g.board[y,x] == 0]
                if choices:
                    g.board[g.board == FOOD] = 0
                    x, y = choices[int(rng.integers(len(choices)))]
                    g.board[y,x] = FOOD
                    obs = env.observation(env.unwrapped._observation(g))
            branches = check_oracle(g, obs)
            expected.append(branches)
            replay.add(obs, g.steps_without_food, 0, 0, False, False)
            valid = [i for i,b in enumerate(branches) if not b.terminated]
            if not valid:
                obs = env.reset(seed=92101+j)[0]
            else:
                obs = env.step(int(rng.choice(valid)))[0]
        for channels in (7, 8):
            _, z, r, d = replay.tensors(replay.snapshot(), channels)
            for i, row in enumerate(expected):
                for a, b in enumerate(row):
                    np.testing.assert_array_equal(z[i, a], b.planes[:channels])
                    assert (r[i,a].item(), d[i,a].item()) == (b.reward, b.terminated)


def test_selection_and_teacher_exclude_current_reward():
    reward = torch.tensor([[1., 0., -1.], [0., 1., -1.]])
    end = torch.tensor([[False, False, True], [False, True, True]])
    online = torch.tensor([[0., 2., 10.], [0., 0., 10.]])
    chosen = select_next(reward, end, online)
    assert chosen.flatten().tolist() == [1, 1]
    target = torch.tensor([[4.], [-7.]], requires_grad=True)
    y = teacher(reward, end, chosen, target)
    torch.testing.assert_close(y, torch.tensor([3.96, 1.]))
    pred = torch.zeros(2, requires_grad=True)
    loss = value_loss(pred, y, torch.tensor([True, False]))
    assert loss.item() == pytest.approx(3.46)
    loss.backward()
    assert target.grad is None and pred.grad.tolist() == [-1., 0.]
    assert scores(reward, end, online)[0,2].item() == -1


def test_collision_allowed_and_stable_tie():
    with OrderObservation(load_protocol().make_env()) as env:
        obs, _ = prepare(env, "wall_collision")
        b = candidates(obs, 0)
        assert evaluate_branches(b, [40., -5., -3.]).argmax() == 0
        assert evaluate_branches(b, [0., 0., 0.]).argmax() == 1


def test_paired_weights_and_scalar_vs_batch():
    networks = []
    for method, n in (("AS1",244097), ("AS2",244385)):
        torch.manual_seed(90101)
        model = initialized(settings(method,90101))
        networks.append(model)
        assert sum(p.numel() for p in model.parameters()) == n
        with OrderObservation(load_protocol().make_env()) as env:
            obs, _ = prepare(env, "food")
            bs = candidates(obs, 0)
            scorer = Scorer(model, "cpu")
            np.testing.assert_allclose(scorer.infer(bs), [scorer.infer([b])[0] for b in bs], atol=1e-6)
    for i,(a,b) in enumerate(zip(*[n.parameters() for n in networks], strict=True)):
        assert torch.equal(a,b if i else b[:, :7])
    assert networks[1][0].weight[:, 7].count_nonzero() == 0


def test_all_terminal_skips_adam():
    t = AfterTrainer("AS1", 103, "cpu", dict(settings("AS1",103),capacity=4,batch_size=4))
    t.buffer.add(t.obs, 0, 1, -1, True, False)
    before = deepcopy(t.online.state_dict())
    assert t._update() is None and t.skipped == 1 and t.updates == 0
    assert not t.optimizer.state
    torch.testing.assert_close(t.online.state_dict(), before, atol=0, rtol=0)


def test_next_food_only_affects_next_candidates():
    with OrderObservation(load_protocol().make_env()) as env:
        obs, action = prepare(env, "food")
        game = env.unwrapped._game
        before = candidates(obs, 0)
        game.rng = np.random.default_rng(93333)
        after = candidates(obs, 0)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a.planes, b.planes)
        actual, reward, term, trunc, _ = env.step(action)
        replay = AfterReplay(2)
        for food in (212, 12):
            following = actual.copy()
            following[2].fill(0)
            following[2].flat[food] = 1
            replay.add(following, 0, action, reward, term, trunc)
        z, _, next_r, _ = replay.tensors(replay.snapshot())
        assert torch.equal(z[0], z[1])
        assert not z[:, 2].count_nonzero()
        assert next_r[:, 0].tolist() == [1., 0.]


def test_zero_contribution_on_true_end_but_not_truncation():
    with OrderObservation(load_protocol().make_env()) as env:
        for event, action, expected in [("board_filled", 0, 1.), ("wall_collision", 0, -1.),
                                         ("no_food_limit", 0, 4.95)]:
            obs, _ = prepare(env, event)
            choices = candidates(obs, env.unwrapped._game.steps_without_food)
            assert evaluate_branches(choices, [5.]*3)[action] == pytest.approx(expected)


@pytest.mark.parametrize("method", ["AS1", "AS2"])
def test_full_resume_and_progress(tmp_path, method):
    cfg = dict(settings(method,102), learning_starts=12,capacity=19,batch_size=8,target_interval=16)
    t = AfterTrainer(method,102,"cpu",cfg)
    t.advance(32)
    verified_checkpoint(t,tmp_path,{})
    rows = t.advance(68)
    t.save(tmp_path/"direct.pt")
    other = AfterTrainer(method,102,"cpu",cfg)
    other.restore(tmp_path/"step-0000032.pt")
    with Progress(tmp_path/"status","10.1",outputs=tmp_path) as p:
        p.training(method,102,completed_steps=0,steps=32,budget=68)
        assert rows == other.advance(68,progress=p)
    other.save(tmp_path/"resume.pt")
    same_state(load_state(tmp_path/"direct.pt"),load_state(tmp_path/"resume.pt"))
    assert t.env.unwrapped._game.rng.bit_generator.state == other.env.unwrapped._game.rng.bit_generator.state
    np.testing.assert_array_equal(t.obs,other.obs)
