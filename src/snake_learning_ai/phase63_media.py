"""Fixed development playback, capturing 128 true pre-decision activations."""
from base64 import b64encode
from pathlib import Path

import numpy as np

from .cnn import CNNInference
from .phase3 import Agent, model_steps, read
from .phase4 import location
from .phase4_media import export, save_clip
from .phase51_analysis import check_reference
from .phase52_analysis import play
from .phase52_media import annotate, archive
from .phase62 import ROOT as PRIOR
from .phase62_analysis import analyze
from .phase63 import (BASE, EARLY, LATE, LIMIT, OLD, PUBLIC, ROOT, SHORT, TRIALS,
                      condition, load_agent, prior_weights, seed_for)
from .replay import Replay


class Capture(CNNInference):
    """The graph reuses the final linear input address. Copy before the next replay."""

    def __init__(self, model, device):
        super().__init__(model, device)
        self.values = []
        self.handle = model[-1].register_forward_pre_hook(self.remember)

    def remember(self, layer, args):
        self.vector = args[0]

    def __call__(self, obs):
        action = super().__call__(obs)
        self.values.append(self.vector[0].detach().cpu().numpy().copy())
        return action


def encode(vector):
    # Preserve sign and exact zero. Log-scale brightness is relative to this frame.
    peak = np.abs(vector).max()
    levels = np.rint(np.log1p(99*np.abs(vector)/(peak or 1))/np.log(100)*126).astype(np.uint8)
    code = np.where(vector == 0, 0, np.where(vector > 0, 1, 128)+levels).astype(np.uint8)
    return b64encode(code).decode("ascii")


def record(agent, seed, mode="M0"):
    agent.greedy = Capture(agent.online, agent.device)
    try:
        with agent.wrapper(agent.protocol.make_env()) as env:
            row = play(agent, env, seed, mode)
    finally:
        agent.greedy.handle.remove()
    values = np.stack(agent.greedy.values)
    linear = agent.online[-1]
    expected = values @ linear.weight.detach().cpu().numpy().T + linear.bias.detach().cpu().numpy()
    np.testing.assert_allclose(expected, row["q"], atol=2e-5, rtol=1e-5)
    return row, values


def public_example(name, step):
    if name in SHORT:
        return step in (0, 10000, 11000, 12000, 13000, 14000, 15000, 20000, 50000)
    return step == LIMIT or (name[-1] in "DF" and step in (10000, 50000, 500000))


def publish(p):
    # A post-hoc illustration from the verified matrix. No new scores are counted.
    example = next((r["seed"] for f in sorted((ROOT/"fixed").glob("S1-?/episodes.json"))
                    for r in read(f) if r["evaluation"] == "M0" and not r["food_eaten"] and r["cycle_period"]), None)
    library = ROOT/"video"
    full, featured = [], []
    for name in TRIALS + [prefix+k for k in OLD for prefix in ("Wide-", "R2-")]:
        legacy = name not in TRIALS
        reward, activation = (("R0" if name.startswith("Wide") else "R2", "relu") if legacy else condition(name))
        group = "old" if legacy else "probe" if name in SHORT else "new"
        training_seed = OLD[name[-1]] if legacy else seed_for(name)
        p.stage("replay", trial=name, seed=training_seed, method=f"{reward} / {activation}",
                detail=f"{name} / 128 ユニットと Q 値")
        steps = sorted(model_steps()) if legacy else EARLY if name in SHORT else EARLY+LATE
        targets = [(step, BASE["replay_seed"]) for step in reversed(steps)]
        if name not in SHORT and example is not None:
            targets.append((LIMIT, example))
        for step, seed in targets:
            agent = Agent(prior_weights(name, step), "cuda") if legacy else load_agent(name, "cuda", step)
            split = "comparison" if seed == example else "development"
            if seed not in agent.protocol.seeds(split):
                raise ValueError("Unexpected playback seed")
            row, values = record(agent, seed)
            if split == "comparison":
                data = read((PRIOR if legacy else ROOT)/"fixed"/name/"episodes.json")
                check_reference(row, next(r for r in data if r["seed"] == seed and r["evaluation"] == "M0"))
            elif step in LATE:
                root = location(name) if name.startswith("Wide") else (PRIOR if legacy else ROOT)/name
                data = read(root/f"development-{step}"/"episodes.json")
                check_reference(row, next(r for r in data if r["seed"] == seed))
            clip = save_clip(library, row, f"activation-{seed}", step)
            annotate(clip, row, reward)
            events = analyze(row, BASE["rewards"][reward], clip["frames"])
            clip.update(revisits=events["o2_revisits"], period=events["cycle_period"])
            for frame, vector in zip(clip["frames"], values, strict=True):
                frame.extend([encode(vector), int((vector > 0).sum())])
            label = {"old": "旧", "new": "新規", "probe": "診断"}[group]
            act = "ReLU" if activation == "relu" else "Leaky ReLU"
            if split == "comparison":
                label += f" 循環例 {seed}"
            clip.update(series=f"activation-{name}-{step}-{seed}", example=f"{label} {reward} {act}",
                        group=group, reward=reward, activation=act, training_seed=training_seed)
            full.append(clip)
            if public_example(name, step):
                Replay.load(library/clip["file"]).save(PUBLIC/clip["file"])
                featured.append(clip)
        print(name, len(full), flush=True)
    export(library, full + archive(Path("outputs/phase6_2/video"), library, public=PUBLIC))
    export(PUBLIC, featured + archive(Path("docs/phase6_2-results"), PUBLIC, public=PUBLIC))
    p.wait("動画素材生成完了", "テスト・Git 反映")
