"""Paired, same-board playback. Only use the designated development example."""
from .phase3 import model_steps
from .phase4_media import export, save_clip
from .phase43 import MODES
from .phase51_analysis import check_reference
from .phase52_media import annotate, archive
from .phase62_analysis import analyze
from .phase63_media import encode, record
from .phase64 import ARCHIVE, LATE, LIMIT, PUBLIC, ROOT, SEEDS, TRIALS, development, load_agent, prev
from .replay import Replay


def clip_for(library, agent, seed, mode):
    name, step = agent.name, agent.steps
    row, values = record(agent, seed, mode)
    if step in LATE and mode == "M0":
        check_reference(row, next(r for r in development(name, step) if r["seed"] == seed))
    clip = save_clip(library, row, "final-"+mode, step)
    annotate(clip, row, "R0")
    events = analyze(row, prev.BASE["rewards"]["R0"], clip["frames"])
    for frame, vector in zip(clip["frames"], values, strict=True):
        frame.extend([encode(vector), int((vector > 0).sum()), int((vector < 0).sum())])
    group, act = ("A1", "Leaky ReLU") if name in TRIALS else ("A0", "ReLU")
    clip.update(series=f"activation-{group}-{name}-{step}", example=f"{group} {act}",
                group="long", reward="R0", activation=act, training_seed=SEEDS[name[-1]],
                revisits=events["o2_revisits"], period=events["cycle_period"])
    return clip


def publish(p):
    library = ROOT/"video"
    seed = prev.BASE["replay_seed"]
    full, featured = [], []
    common = model_steps()
    for name in TRIALS + list(ARCHIVE.values()):
        p.stage("replay", trial=name, seed=SEEDS[name[-1]], method="R0 / A0・A1",
                detail=f"{name} / 出力符号・行動・Q 値の比較")
        steps = common if name.startswith("Wide-") else prev.EARLY+LATE
        for step in reversed(steps):
            agent = load_agent(name, "cuda", step)
            if seed not in agent.protocol.seeds("development"):
                raise ValueError("Unexpected replay seed")
            for mode in MODES if step in common else ("M0",):
                clip = clip_for(library, agent, seed, mode)
                full.append(clip)
                if step == LIMIT or (name[-1] in "DF" and step in (10000, 50000, 500000)):
                    Replay.load(library/clip["file"]).save(PUBLIC/clip["file"])
                    featured.append(clip)
        print(name, len(full), flush=True)
    export(PUBLIC, featured + archive(prev.PUBLIC, PUBLIC, public=PUBLIC))
    export(library, full + archive(prev.PUBLIC, library, public=PUBLIC))
    p.wait("新旧比較の再生素材を保存", "テスト・Git 反映")
