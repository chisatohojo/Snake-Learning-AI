"""Review gamma, inference rule and transition budget at a shared development seed."""
from pathlib import Path

from .phase3 import model_steps, read
from .phase4 import SEEDS, location
from .phase4_media import export, save_clip
from .phase43 import MODES
from .phase51_analysis import check_reference
from .phase52_analysis import CachedInference, play
from .phase52_media import annotate, archive
from .phase61 import DESIGN, GAMMAS, GROUPS, PUBLIC, ROOT, STEPS, check_run, load_agent
from .replay import Replay


def publish(p):
    check_run()
    library = ROOT / "video"
    seed = DESIGN["replay_seed"]
    full, featured = [], []
    for method, names in GROUPS.items():
        for name in names:
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], method=f"{method} DDQN",
                    detail=f"{name} / γ={GAMMAS[method]:.3f} / 12 時点")
            folder = location(name) if method == "G0" else ROOT / name
            for step in reversed(model_steps()):
                agent = load_agent(name, "cuda", step)
                if seed not in agent.protocol.seeds("development"):
                    raise ValueError("Replay requires a development seed")
                agent.greedy = CachedInference(agent.online, agent.device)
                with agent.wrapper(agent.protocol.make_env()) as env:
                    for mode in MODES:
                        row = play(agent, env, seed, mode)
                        if mode == "M0" and step % 100_000 == 0:
                            data = read(folder / f"development-{step}" / "episodes.json")
                            check_reference(row, next(r for r in data if r["seed"] == seed))
                        clip = save_clip(library, row, "gamma-"+mode, step)
                        annotate(clip, row, method)
                        clip.update(series=f"gamma-{name}-{step}", example=f"{method} γ={GAMMAS[method]:.3f}")
                        full.append(clip)
                        if step == STEPS or (name.endswith("-A") and step in (10_000, 500_000)):
                            Replay.load(library / clip["file"]).save(PUBLIC / clip["file"])
                            featured.append(clip)
            print(name, "36 clips", flush=True)
    export(library, full + archive(Path("outputs/phase5_2/video"), library, public=PUBLIC))
    export(PUBLIC, featured + archive(Path("docs/phase5_2-results"), PUBLIC, public=PUBLIC))
    p.wait("リプレイ生成完了", "最終検証と Git 反映")
