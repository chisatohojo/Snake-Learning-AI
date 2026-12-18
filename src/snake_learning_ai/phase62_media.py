"""Annotated O2 replays for one development seed and a matched fixed cycle example."""
from pathlib import Path

from .phase3 import model_steps, read
from .phase4 import SEEDS, location
from .phase4_media import export, save_clip
from .phase43 import MODES
from .phase51_analysis import check_reference
from .phase52_analysis import CachedInference, describe, play
from .phase52_media import annotate, archive
from .phase62 import DESIGN, GROUPS, PUBLIC, ROOT, STEPS, check_run, load_agent
from .phase62_analysis import analyze
from .replay import Replay

LABELS = {"R0": "元の報酬", "R1": "時間", "R2": "再訪"}


def publish(p):
    check_run()
    library = ROOT / "video"
    full, featured = [], []
    examples = {}
    for names in GROUPS.values():
        first = next((r for name in names for r in read(ROOT / "fixed" / name / "episodes.json")
                      if r["evaluation"] == "M0" and r["cycle_period"]), None)
        if first:
            examples[first["policy"][-1], first["seed"]] = None
    for method, names in GROUPS.items():
        for name in names:
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], method=f"{method} DDQN",
                    detail=f"{name} / 報酬・再訪・循環の可視化")
            folder = location(name) if method == "R0" else ROOT/name
            targets = [(step, DESIGN["replay_seed"], "development") for step in reversed(model_steps())]
            targets.extend((STEPS, seed, "comparison") for suffix, seed in examples if name[-1] == suffix)
            for step, seed, split in targets:
                agent = load_agent(name, "cuda", step)
                if seed not in agent.protocol.seeds(split):
                    raise ValueError("Replay seed outside split")
                agent.greedy = CachedInference(agent.online, agent.device)
                fixed = split == "comparison"
                with agent.wrapper(agent.protocol.make_env()) as env:
                    for mode in MODES:
                        row = play(agent, env, seed, mode)
                        if fixed:
                            data = read(ROOT / "fixed" / name / "episodes.json")
                            ref = next(r for r in data if r["seed"] == seed and r["evaluation"] == mode)
                            if describe(row, method)["digest"] != ref["digest"]:
                                raise ValueError("Different fixed example")
                        elif mode == "M0" and step % 100_000 == 0:
                            data = read(folder / f"development-{step}" / "episodes.json")
                            check_reference(row, next(r for r in data if r["seed"] == seed))
                        clip = save_clip(library, row, f"reward-{seed}-{mode}", step)
                        annotate(clip, row, method)
                        events = analyze(row, DESIGN["rewards"][method], clip["frames"])
                        title = f"循環例 {seed}" if fixed else LABELS[method]
                        clip.update(series=f"reward-{name}-{seed}-{step}", example=f"{method} {title}",
                                    period=events["cycle_period"], revisits=events["o2_revisits"])
                        full.append(clip)
                        if step == STEPS or (name.endswith("-A") and step in (10_000, 200_000, 500_000)):
                            Replay.load(library / clip["file"]).save(PUBLIC / clip["file"])
                            featured.append(clip)
            print(name, len(full), flush=True)
    export(library, full + archive(Path("outputs/phase6_1/video"), library, public=PUBLIC))
    export(PUBLIC, featured + archive(Path("docs/phase6_1-results"), PUBLIC, public=PUBLIC))
    p.wait("リプレイ生成完了", "最終検証と Git 反映")
