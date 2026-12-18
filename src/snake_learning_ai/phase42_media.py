"""Extend both offline libraries while preserving the Phase 4.1 exports."""
import json
from pathlib import Path

import numpy as np

from .diagnostics import trace
from .phase3 import Agent, configure, read
from .phase4 import DESIGN
from .phase4_media import export, save_clip
from .phase42 import END, NAMES, ROOT, START, weights
from .phase42_report import PUBLIC
from .phase43 import ASSIST, GROUPS, MODES, rows
from .replay import Replay


def examples():
    data = read(ASSIST / "episodes.json")
    for group in GROUPS:
        options = [r for r in data if r["group"] == group and r["mode"] == "M2"]
        yield "gain", "M2 の得点増加が最大", max(options, key=lambda r: r["delta"])
    for code, label, predicate, criterion in (
        ("tail", "尻尾への移動を除外", lambda r: r["mode"] == "M1" and r["tail_top"],
         lambda r: r["safe_redirect"]),
        ("loop", "無餌の循環", lambda r: r["group"] == "Wide-2M" and r["mode"] == "M0" and r["period"],
         lambda r: r["period"]),
        ("fallback", "尻尾だけが退路", lambda r: r["mode"] == "M1" and r["avoidable"],
         lambda r: r["score"]),
        ("forced", "全方向が衝突", lambda r: r["mode"] == "M0" and r["forced"],
         lambda r: r["score"]),
        ("loss", "介入後の得点低下", lambda r: r["mode"] != "M0" and r["delta"] < 0,
         lambda r: -r["delta"]),
    ):
        candidates = [r for r in data if predicate(r)]
        if candidates:
            yield code, label, max(candidates, key=criterion)


def selected_clips(folder):
    clips = []
    for code, label, item in examples():
        group, name, seed = item["group"], item["trial"], item["seed"]
        step = GROUPS[group][1]
        series = f"{group}-{code}"
        for mode in MODES:
            row = next(r for r in rows(group, name, mode) if r["seed"] == seed)
            clip = save_clip(folder, row, f"{code}-{mode}", step)
            changes = []
            tails = []
            for i, (frame, mask, q) in enumerate(zip(clip["frames"], row["masks"], row["q"], strict=True)):
                raw = int(np.argmax(q))
                frame.extend([mask, raw])
                if raw != frame[4]:
                    changes.append(i)
                if mask != 7 and (frame[5] & ~mask & (1 << raw)):
                    tails.append(i)
            focus = (tails if code == "tail" and tails else changes) or [row["steps"]-1]
            clip.update(category=mode, series=series, example=label, focus=focus[0])
            if code == "fallback" and mode == "M1":
                clip["focus"] = row["steps"] - 1
            clips.append(clip)
    seed = DESIGN["replay_seed"]
    for name in NAMES:
        for step in (START, 1500000, END):
            if step == 1500000:
                agent = Agent(weights(name, step), "cuda")
                with agent.wrapper(agent.protocol.make_env()) as env:
                    row = trace(agent, env, seed)
                expected = read(ROOT / name / "development-1500000" / "episodes.json")[0]
                if any(row[k] != expected[k] for k in row.keys() & expected.keys()):
                    raise ValueError("Intermediate trajectory mismatch")
            else:
                group = "Wide-1M" if step == START else "Wide-2M"
                row = next(r for r in rows(group, name, "M0") if r["seed"] == seed)
            clip = save_clip(folder, row, "extension", step)
            clip.update(category="stage", series=name, example="延長学習", focus=0)
            clips.append(clip)
    return clips


def add_archive(source, folder, new):
    text = (source / "viewer.html").read_text(encoding="utf-8")
    legacy = json.loads(text.split('id="data">')[1].split("</script>")[0])
    for clip in legacy:
        clip.update(series="", example="", focus=None)
        if folder == PUBLIC:
            clip["file"] = "../phase4-results/" + clip["file"]
        else:
            Replay.load(source / clip["file"]).save(folder / clip["file"])
    export(folder, new + legacy)


def publish():
    new = selected_clips(PUBLIC)
    library = ROOT / "video"
    for clip in new:
        Replay.load(PUBLIC / clip["file"]).save(library / clip["file"])
    add_archive(Path("docs/phase4-results"), PUBLIC, new)
    add_archive(Path("outputs/phase4/video"), library, new)
    print("Added", len(new), "clips to both libraries")


if __name__ == "__main__":
    with configure("cuda", 1):
        publish()
