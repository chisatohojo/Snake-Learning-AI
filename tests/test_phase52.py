from collections import deque

import numpy as np
import pytest
import torch

from snake_learning_ai.dqn import td_target
from snake_learning_ai.env import SnakeGridEnv
from snake_learning_ai.game import BODY, FOOD, HEAD, GameConfig
from snake_learning_ai.masked import (
    ACTIONS, MaskedInference, MaskedObservation, MaskedReplay, MaskedTrainer, masked_config,
)
from snake_learning_ai.phase3 import verified_checkpoint
from snake_learning_ai.phase4 import config_for
from snake_learning_ai.phase52 import GROUPS, STEPS, TRIALS


def test_phase52_budget():
    assert len(TRIALS) * STEPS == 10_000_000 and len(GROUPS["T0"]) == 5
    for key in ("T1", "T2"):
        cfg = masked_config(key)
        previous = config_for("C")
        assert all(v == cfg[k] for k, v in previous.items() if k != "seeds")
        assert cfg["training_mask"] == "M" + key[-1]


@pytest.mark.parametrize("mode,mask", [("M1", 1), ("M2", 5)])
def test_tail_distinction(mode, mask):
    env = MaskedObservation(SnakeGridEnv(), mode)
    env.reset(seed=0)
    base = env.unwrapped
    game = base._game
    game.snake = deque([(2, 0), (1, 0), (0, 0), (0, 1), (1, 1), (2, 1)])
    game.board.fill(0)
    for x, y in game.snake:
        game.board[y, x] = BODY
    game.board[0, 2] = HEAD
    game.board[10, 10] = FOOD
    obs = env.observation(base._observation(game))
    assert env.observation_space.contains(obs)
    assert obs[1] == mask and not env.step(2)[2]


@pytest.mark.parametrize("mask", range(8))
def test_selection_exploration_and_bootstrap(mask):
    q = torch.tensor([[2., 9., 5.]])
    legal = [a for a in range(3) if mask & (1 << a)] or [0, 1, 2]
    chosen = max(legal, key=lambda a: q[0, a])
    policy = MaskedInference(lambda _: q, "cpu")
    assert policy((np.zeros((7, 20, 20), np.float32), mask)) == chosen
    trainer = object.__new__(MaskedTrainer)
    trainer.explore = np.random.default_rng(5)
    trainer.obs = (None, mask)
    assert {trainer._random_action() for _ in range(100)} == set(legal)
    trainer.online = lambda _: q
    batch = torch.zeros((1, 208), dtype=torch.uint8)
    batch[0, 206:] = torch.tensor([7-mask, mask])
    online = trainer._next_online(None, batch)
    target = torch.tensor([[10., 5., 1.]])
    assert td_target(torch.zeros(1), torch.tensor([False]), target, 1, online).item() == target[0, chosen]
    assert td_target(torch.zeros(1), torch.tensor([True]), target, 1, online).item() == 0


@pytest.mark.parametrize("mode", ["M1", "M2"])
def test_acquisition_and_timeout(mode):
    env = MaskedObservation(SnakeGridEnv(GameConfig(20, 20, 1)), mode)
    obs, _ = env.reset(seed=42)
    nxt, r, term, trunc, _ = env.step(0)
    assert trunc and not term
    replay = MaskedReplay(1)
    replay.add(obs, 0, r, nxt, term, trunc)
    replay.add((obs[0], 0), 2, -1, (nxt[0], 1), True, False)
    assert replay.data[0, 204:].tolist() == [1, 0, 0, 1]
    replay.add(obs, 0, r, nxt, term, trunc)
    assert replay.data[0, 204:].tolist() == [0, 1, obs[1], nxt[1]]
    old, new, *_ = replay.tensors(torch.from_numpy(replay.data))
    np.testing.assert_array_equal(old[0], obs[0])
    np.testing.assert_array_equal(new[0], nxt[0])


@pytest.mark.parametrize("key", ["T1", "T2"])
def test_masked_resume(tmp_path, key):
    torch.set_num_threads(1)
    cfg = dict(masked_config(key), capacity=32, learning_starts=8, batch_size=4, target_interval=12)
    a = MaskedTrainer("DDQN", 1729, cfg, "cpu")
    a.advance(48)
    verified_checkpoint(a, tmp_path, {"transition": 48})
    b = MaskedTrainer("DDQN", 1729, cfg, "cpu")
    b.restore(tmp_path/"step-0000048.pt")
    assert a.obs[1] == b.obs[1]
    assert a.advance(80) == b.advance(80)
    np.testing.assert_array_equal(a.buffer.data, b.buffer.data)
    assert all(row[202] in ACTIONS[row[206]] for row in a.buffer.data)
    torch.testing.assert_close(a.online.state_dict(), b.online.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["M0", "M1", "M2"])
def test_trace_cache_and_replay(tmp_path, mode):
    from snake_learning_ai.phase3 import Agent, save_model
    from snake_learning_ai.phase4_media import save_clip
    from snake_learning_ai.phase52_analysis import CachedInference, describe, play
    from snake_learning_ai.phase52_media import annotate
    from snake_learning_ai.replay import Replay
    torch.set_num_threads(1)
    cfg = masked_config("T1")
    trainer = MaskedTrainer("DDQN", 1729, cfg, "cpu")
    agent = Agent(save_model(tmp_path, "T1-A", STEPS, 1729, cfg, trainer.online), "cpu")
    seed = agent.protocol.seeds("development")[0]
    with agent.wrapper(agent.protocol.make_env()) as env:
        reference = play(agent, env, seed, mode)
        agent.greedy = CachedInference(agent.online, "cpu")
        for _ in range(2):
            row = play(agent, env, seed, mode)
            assert row == reference
    summary = describe(row, "T1")
    assert summary["changed"] <= summary["restricted"]
    clip = save_clip(tmp_path, row, "mask-"+mode)
    annotate(clip, row, "T1")
    assert [f[9] for f in clip["frames"]] == row["masks"]
    assert list(Replay.load(tmp_path / clip["file"]).actions) == row["actions"]
    if mode == "M2":
        assert not summary["avoidable"]
    if mode == "M0":
        assert summary["changed"] == summary["restricted"] == 0


def test_split_and_contrasts():
    from snake_learning_ai.phase4 import SEEDS
    from snake_learning_ai.phase52_analysis import MODES, paired_effects, validate_rows
    means = {(method+"-"+mode, key): i*10+j for i, method in enumerate(GROUPS)
             for j, mode in enumerate(MODES) for key in SEEDS}
    effects = paired_effects(means)
    assert len(effects) == 18
    assert {r["delta"] for r in effects if r["vary"] == "training"} == {10, 20}
    assert {r["delta"] for r in effects if r["vary"] == "evaluation"} == {1, 2}
    with pytest.raises(ValueError):
        validate_rows([], "T1-A", [1000000])


def test_masks_preserved_across_collision():
    env = MaskedObservation(SnakeGridEnv(), "M2")
    obs, _ = env.reset(seed=42)
    base = env.unwrapped
    g = base._game
    g.snake = deque([(19, 0), (18, 0), (18, 1), (19, 1), (19, 2)])
    g.board.fill(0)
    for x, y in g.snake:
        g.board[y, x] = BODY
    g.board[0, 19] = HEAD
    g.board[10, 10] = FOOD
    obs = env.observation(base._observation(g))
    nxt, reward, term, trunc, _ = env.step(1)
    assert obs[1] == nxt[1] == 0 and term
    replay = MaskedReplay(1)
    replay.add(obs, 1, reward, nxt, term, trunc)
    assert replay.data[0, 204:].tolist() == [1, 0, 0, 0]
