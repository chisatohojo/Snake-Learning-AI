from base64 import b64decode

import numpy as np
import pytest
import torch
from torch import nn

from snake_learning_ai.cnn import CNNTrainer, cnn_network
from snake_learning_ai.phase3 import Agent, load_state, save_model
from snake_learning_ai.phase52_analysis import play
from snake_learning_ai.phase63_probe import classify, measure, responses
from snake_learning_ai.phase64 import ARCHIVE, DESIGN, LIMIT, SEEDS, TRIALS, baseline, config
from snake_learning_ai.phase64_media import clip_for
from snake_learning_ai.phase64_report import interval
from snake_learning_ai.reward_ddqn import RewardTrainer


def test_design_and_seed_pairs():
    assert DESIGN["seeds"] == SEEDS
    assert list(SEEDS.values()) == [1729, 2718, 3141, 5772, 7919, 104729, 130363, 155921, 196613, 262147]
    assert LIMIT * len(TRIALS) == 10_000_000 and len(ARCHIVE) == 10
    assert DESIGN["bootstrap"]["seed"] == 64001 and DESIGN["primary"] == "M0"


@pytest.mark.parametrize("name", TRIALS)
def test_initial_pair(name):
    cfg = config(name)
    assert cfg.pop("final_activation") == "leaky_relu"
    assert cfg.pop("final_negative_slope") == .01
    assert cfg == baseline(name) and cfg["gamma"] == .99
    assert not any(cfg.get("reward_rule", {}).values())
    torch.manual_seed(SEEDS[name[-1]])
    base = cnn_network(cfg)
    torch.manual_seed(SEEDS[name[-1]])
    model = cnn_network(config(name))
    torch.testing.assert_close(base.state_dict(), model.state_dict(), rtol=0, atol=0)
    assert sum(p.numel() for p in model.parameters()) == 244355
    assert [i for i, x in enumerate(model) if type(x) != type(base[i])] == [10]
    assert isinstance(base[-2], nn.ReLU) and model[-2].negative_slope == .01


def test_signed_distribution_counts_exact_zero():
    model = nn.Sequential(nn.Linear(3, 3, bias=False), nn.LeakyReLU(.01), nn.Linear(3, 3))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(3))
    (hidden,), q, layers = responses(model, torch.tensor([[-1., 0., 1.], [-2., 0., 0.]]),
                                    details=True, signed=True)
    assert [layers[0][k] for k in ("negative", "positive", "zero_rate")] == pytest.approx([2/6, 1/6, .5])
    assert layers[0]["inactive_units"] == pytest.approx(1/3)
    assert layers[0]["post"][0] == pytest.approx(-.02)
    assert not classify(hidden[1:], q[1:])["zero"]


def tiny(name):
    torch.set_num_threads(1)
    cfg = dict(config(name), capacity=64, learning_starts=8, batch_size=4, target_interval=16)
    cls = RewardTrainer if "reward_rule" in cfg else CNNTrainer
    return cls("DDQN", SEEDS[name[-1]], cfg, "cpu")


@pytest.mark.parametrize("name", ["A1-A", "A1-F"])
def test_signed_probe_recovery_and_model(name, tmp_path):
    trainer = tiny(name)
    _, losses = trainer.advance(24)
    path = tmp_path/"state.pt"
    trainer.save(path)
    assert load_state(path)["identity"][2] == trainer.config
    restored = tiny(name)
    restored.restore(path)
    bank = torch.from_numpy(np.repeat(trainer.obs[None], 1000, axis=0))
    stats, _ = measure(trainer, bank, 0, None, losses, unit_path=tmp_path/"units.npz", signed=True)
    with np.load(tmp_path/"units.npz") as units:
        assert np.all(units["hidden_negative"] + units["10"] <= 1000)
    for layer in stats["layers"]:
        assert layer["positive"] + layer["negative"] + layer["zero_rate"] == pytest.approx(1)
        assert layer["grad_norm"] is not None and len(layer["post"]) == 4
    assert trainer.advance(96) == restored.advance(96)
    torch.testing.assert_close(restored.online.state_dict(), trainer.online.state_dict(), atol=0, rtol=0)
    np.testing.assert_array_equal(restored.buffer.data, trainer.buffer.data)
    for cfg, act in [(trainer.config, nn.LeakyReLU), (baseline(name), nn.ReLU)]:
        agent = Agent(save_model(tmp_path/act.__name__, name, 96, trainer.seed, cfg, trainer.online), "cpu")
        assert type(agent.online[-2]) == act
        torch.testing.assert_close(agent.online.state_dict(), trainer.online.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["M0", "M1", "M2"])
def test_signed_replay_matches_decisions(tmp_path, mode):
    agent = tiny("A1-F")
    agent.name = "A1-F"
    seed = agent.protocol.seeds("development")[0]
    with agent.wrapper(agent.protocol.make_env()) as env:
        expected = play(agent, env, seed, mode)
    clip = clip_for(tmp_path, agent, seed, mode)
    assert clip["category"] == mode
    assert [f[4] for f in clip["frames"]] == expected["actions"]
    for frame in clip["frames"]:
        codes = b64decode(frame[15])
        assert len(codes) == 128
        assert sum(v >= 128 for v in codes) == frame[17]
        assert sum(0 < v < 128 for v in codes) == frame[16]


def test_paired_bootstrap_fixed_unit():
    constant = interval([2]*10)
    assert constant["lower"] == constant["upper"] == constant["delta"] == 2
    assert interval(range(10)) == interval(range(10))
    with pytest.raises(ValueError):
        interval([2]*1000)
