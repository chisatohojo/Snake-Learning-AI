from base64 import b64decode
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from snake_learning_ai.cnn import CNNTrainer, PackedReplay, cnn_network
from snake_learning_ai.phase3 import load_state, verified_checkpoint
from snake_learning_ai.phase4 import config_for
from snake_learning_ai.phase52_analysis import describe, play
from snake_learning_ai.phase62 import reward_config
from snake_learning_ai.phase63 import (
    EARLY, GROUPS, LATE, NEW, OLD, SHORT, TRIALS, budget, config, seed_for,
)
from snake_learning_ai.phase63_media import encode, record
from snake_learning_ai.phase63_probe import classify, events, measure
from snake_learning_ai.phase63_report import flags
from snake_learning_ai.reward_ddqn import RewardTrainer


def test_precommitted_scope():
    assert set(OLD.values()).isdisjoint(NEW.values())
    assert list(NEW.values()) == [104729, 130363, 155921, 196613, 262147]
    assert len(TRIALS) == 14 and sum(map(budget, TRIALS)) == 10200000
    assert all(budget(n) == 50000 and seed_for(n) == 5772 for n in SHORT)
    assert EARLY == list(range(0, 50001, 1000))
    assert LATE == list(range(100000, 1000001, 100000))
    assert config("D0") == config_for("C")
    assert config("D1") == reward_config("R2")


@pytest.mark.parametrize("key", NEW)
def test_paired_reward_only(key):
    base = config("S0-"+key)
    shaped = config("S1-"+key)
    assert seed_for("S0-"+key) == seed_for("S1-"+key) == NEW[key]
    assert base.pop("reward_rule") == dict(move=0., revisit=0.)
    assert shaped.pop("reward_rule") == dict(move=0., revisit=-.05)
    assert base == shaped == config_for("C")


@pytest.mark.parametrize("a,b", [("D0", "D2"), ("D1", "D3")])
def test_activation_change_only(a, b):
    torch.manual_seed(5772)
    original = cnn_network(config(a))
    torch.manual_seed(5772)
    variant = cnn_network(config(b))
    torch.testing.assert_close(original.state_dict(), variant.state_dict(), rtol=0, atol=0)
    assert [i for i, (x, y) in enumerate(zip(original, variant)) if type(x) != type(y)] == [10]
    assert type(original[10]) is nn.ReLU
    assert type(variant[10]) is nn.LeakyReLU and variant[10].negative_slope == .01
    x = torch.full((128,), -2., requires_grad=True)
    variant[10](x).sum().backward()
    assert torch.all(x.grad == .01)


def tiny(name):
    torch.set_num_threads(1)
    cfg = dict(config(name), capacity=80, batch_size=4, learning_starts=8, target_interval=16)
    cls = RewardTrainer if "reward_rule" in cfg else CNNTrainer
    return cls("DDQN", seed_for(name), cfg, "cpu")


@pytest.mark.parametrize("name", [*SHORT, "S0-F", "S1-F"])
def test_monitor_does_not_change_training_or_recovery(name, tmp_path):
    trainer = tiny(name)
    trainer.advance(24)
    bank = torch.from_numpy(np.repeat(trainer.obs[None], 1000, axis=0))
    verified_checkpoint(trainer, tmp_path, {"transition": 24})
    path = tmp_path/"step-0000024.pt"
    state = load_state(path)
    obs = trainer.obs.copy()
    body = tuple(trainer.env.unwrapped._game.snake)
    rng = deepcopy(trainer.env.unwrapped._game.rng.bit_generator.state)
    result, previous = measure(trainer, bank, 0, None, [], unit_path=tmp_path/"units.npz")
    trainer.save(tmp_path/"check.pt")
    other = load_state(tmp_path/"check.pt")
    for k in ("torch_rng", "buffer", "online", "target", "optimizer"):
        torch.testing.assert_close(state.pop(k), other.pop(k), rtol=0, atol=0)
    assert state == other and len(previous) == 12
    np.testing.assert_array_equal(obs, trainer.obs)
    assert tuple(trainer.env.unwrapped._game.snake) == body
    assert trainer.env.unwrapped._game.rng.bit_generator.state == rng
    assert result["all"]["constant_q"] and sum(result["executed"]) == 24
    assert len(result["layers"]) == 6
    with np.load(tmp_path/"units.npz") as counts:
        assert counts["10"].shape == (128,)
    restored = tiny(name)
    restored.restore(path)
    assert restored.advance(48) == trainer.advance(48)
    torch.testing.assert_close(restored.online.state_dict(), trainer.online.state_dict(), atol=0, rtol=0)
    np.testing.assert_array_equal(restored.buffer.data, trainer.buffer.data)


def test_zero_constant_and_action_are_distinct():
    hidden = -torch.ones(2, 128)
    q = torch.tensor([[1., 0., 0.], [2., 0., 0.]])
    assert classify(hidden, q) == dict(zero=False, constant_q=False, single_action=True)
    assert classify(hidden, q*0) == dict(zero=False, constant_q=True, single_action=True)
    assert classify(hidden*0, q*0) == dict(zero=True, constant_q=True, single_action=True)


@pytest.mark.parametrize("bits,temp,persistent", [("0100", True, False), ("0111", False, True),
                                                   ("0001", False, False), ("10111", True, True)])
def test_duration_flags(bits, temp, persistent):
    rows = [dict(step=i, all=dict(zero=b=="1", constant_q=True, single_action=True))
            for i, b in enumerate(bits)]
    stats = flags(rows)
    assert stats["zero_temporary"] == temp and stats["zero_persistent"] == persistent
    assert stats["zero_first"] == bits.index("1")


def test_replay_interval_revisit_counts():
    replay = PackedReplay(8)
    # Packed state labels 0 -> 1 -> 0, then eat and repeat, collide and reset.
    for i, (a, b, r) in enumerate([(0, 1, 0), (1, 0, 0), (0, 2, 1), (2, 1, 0),
                                   (1, 2, 0), (2, 2, -1), (0, 1, 0)]):
        replay.data[i, [0, 101, 203, 204]] = a, b, r+1, r == -1
    replay.total = 7
    assert events(replay, 1) == dict(executed=[6, 0, 0], food=1, collisions=1, revisits=2)
    assert events(replay, 2)["revisits"] == 1


def test_hidden_export_does_not_change_policy():
    agent = tiny("S1-G")
    agent.name = GROUPS["S1"][1]
    seed = agent.protocol.seeds("development")[0]
    with agent.wrapper(agent.protocol.make_env()) as env:
        plain = play(agent, env, seed, "M0")
    replayed, values = record(agent, seed)
    assert replayed == plain and values.shape == (plain["steps"], 128)
    assert describe(plain, "S1", seeds=NEW)["train_seed"] == NEW["G"]
    codes = np.frombuffer(b64decode(encode(np.array([0., -.001, .5, -1.]))), dtype="u1")
    assert codes[0] == 0 and codes[1] >= 128 and 0 < codes[2] < 128 and codes[3] >= 128
