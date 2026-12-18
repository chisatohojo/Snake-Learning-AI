"""Portable v1 replays, plus O1 values actually supplied to the network."""
import json
from pathlib import Path

from .diagnostics import trace
from .hybrid import BOARD, DESIGN, HybridAgent
from .phase3 import Agent, model_steps, read
from .phase4 import SEEDS, location, model_path
from .phase4_media import export, save_clip
from .phase51 import ROOT, STEPS, weights
from .phase51_analysis import GROUPS, PUBLIC, check_reference, require_trained
from .replay import Replay


def capture(agent, seed):
    features = []

    def inspect(obs, raw, q, game):
        x = obs.ravel()
        features.append(x[BOARD:].tolist())
        return raw

    with agent.wrapper(agent.protocol.make_env()) as env:
        row = trace(agent, env, seed, decision=inspect)
    return row, features


def annotate(clip, features):
    for frame, vector in zip(clip["frames"], features, strict=True):
        if vector:
            flags = [int(not frame[5] & (1 << i)) for i in range(3)]
            if vector[:3] != flags:
                raise ValueError("O1 and legal moves disagree")
        frame.extend([7, frame[4], vector])
    clip.update(series="hybrid-" + clip["trial"], example="入力比較", focus=0)


def archive(source):
    html = (source / "viewer.html").read_text(encoding="utf-8")
    clips = json.loads(html.split('id="data">')[1].split("</script>")[0])
    for clip in clips:
        if source.is_relative_to("docs"):
            if not clip["file"].startswith("../"):
                clip["file"] = "../phase4_2-results/" + clip["file"]
        else:
            Replay.load(source / clip["file"]).save(ROOT / "video" / clip["file"])
    return clips


def publish(p, device):
    p.stage("replay", detail="同一開発 seed でモデルを再生")
    require_trained(device)
    seed = DESIGN["replay_seed"]
    full, featured = [], []
    library = ROOT / "video"
    for method in ("H2", "H1", "H0"):
        for name in GROUPS[method]:
            p.stage("replay", detail=f"{name} / O1・O2 と Q 値", trial=name, seed=SEEDS[name[-1]],
                    method=f"{method} DDQN")
            for step in reversed(model_steps()):
                if method == "H0":
                    agent = Agent(model_path(name, step), device)
                    base = location(name)
                else:
                    agent = HybridAgent(weights(name, step), device)
                    base = ROOT / name
                if agent.name != name or agent.steps != step or seed not in agent.protocol.seeds("development"):
                    raise ValueError("Unexpected replay source")
                row, features = capture(agent, seed)
                if step % 100_000 == 0:
                    saved = read(base / f"development-{step}" / "episodes.json")
                    check_reference(row, next(r for r in saved if r["seed"] == seed))
                clip = save_clip(library, row, "inputs", step)
                clip["category"] = "stage"
                annotate(clip, features)
                full.append(clip)
                if step == STEPS or (name.endswith("-A") and step in (10_000, 500_000)):
                    Replay.load(library / clip["file"]).save(PUBLIC / clip["file"])
                    featured.append(clip)
            print(name, "12 models verified", flush=True)
    export(library, full + archive(Path("outputs/phase4_2/video")))
    export(PUBLIC, featured + archive(Path("docs/phase4_2-results")))
    p.wait("再生素材を作成済み", "最終検証と Git 反映")
