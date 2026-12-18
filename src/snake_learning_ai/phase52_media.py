"""Offline nine-condition comparisons at a shared development seed."""
import json
from pathlib import Path

import numpy as np

from .masked import DESIGN
from .phase3 import model_steps, read
from .phase4 import SEEDS, location
from .phase4_media import export, save_clip
from .phase43 import MODES
from .phase51_analysis import check_reference
from .phase52 import GROUPS, ROOT, STEPS
from .phase52_analysis import PUBLIC, CachedInference, check_run, load_agent, play
from .replay import Replay


def archive(source, folder, *, public=PUBLIC):
    text = (source / "viewer.html").read_text(encoding="utf-8")
    clips = json.loads(text.split('id="data">')[1].split("</script>")[0])
    for clip in clips:
        if folder == public:
            if not clip["file"].startswith("../"):
                clip["file"] = f"../{source.name}/" + clip["file"]
        else:
            Replay.load(source / clip["file"]).save(folder / clip["file"])
    return clips


def annotate(clip, row, method):
    changes = []
    for i, (frame, mask, q) in enumerate(zip(clip["frames"], row["masks"], row["q"], strict=True)):
        raw = int(np.argmax(q))
        frame.extend([mask, raw])
        if raw != frame[4]:
            changes.append(i)
    if len(changes) != row["counts"]["changed"]:
        raise ValueError("Intervention annotation mismatch")
    clip.update(category=row["mode"], series=f"mask-{clip['trial']}-{clip['transition']}",
                example=f"{method} 学習 / {clip['transition']//10000}万", focus=0)


def publish(p, device):
    check_run(device)
    library = ROOT / "video"
    seed = DESIGN["replay_seed"]
    full, public = [], []
    for method, names in GROUPS.items():
        for name in names:
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], method=f"{method} DDQN",
                    detail=f"{name} / 同一 seed の M0・M1・M2 比較")
            for step in reversed(model_steps()):
                agent = load_agent(name, device, step)
                if seed not in agent.protocol.seeds("development"):
                    raise ValueError("Replay library requires a development seed")
                agent.greedy = CachedInference(agent.online, device)
                with agent.wrapper(agent.protocol.make_env()) as env:
                    for mode in MODES:
                        row = play(agent, env, seed, mode)
                        if step % 100_000 == 0 and mode == DESIGN["training_masks"].get(method, "M0"):
                            folder = location(name) if method == "T0" else ROOT / name
                            ref = read(folder / f"development-{step}" / "episodes.json")
                            check_reference(row, next(r for r in ref if r["seed"] == seed))
                        clip = save_clip(library, row, "mask-"+mode, step)
                        annotate(clip, row, method)
                        full.append(clip)
                        if step == STEPS or (name.endswith("-A") and step in (10_000, 500_000)):
                            Replay.load(library / clip["file"]).save(PUBLIC / clip["file"])
                            public.append(clip)
            print(name, "36 clips", flush=True)
    export(library, full + archive(Path("outputs/phase5_1/video"), library))
    export(PUBLIC, public + archive(Path("docs/phase5_1-results"), PUBLIC))
    p.wait("動画素材生成済み", "テストと Git 反映")
