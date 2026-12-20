"""Side-by-side matched M0 replays. Never change a model input for display."""
from base64 import b64encode

import numpy as np

from .phase3 import read
from .phase4 import location
from .phase4_media import save_clip
from .phase52_analysis import describe
from .phase90_media import viewer
from .phase100 import LIMIT, ROOT, PUBLIC, SEEDS, guard
from .phase100_eval import load, play
from .phase906_space import BITS, FULL, flood, neighbors


def annotate(clip):
    body = [210, 209, 208]
    previous = True
    for i, frame in enumerate(clip["frames"]):
        head, _, _, score, _, mask = frame[:6]
        if i:
            body = [head]+body[:score+2]
        assert len(set(body)) == score+3
        empty = FULL ^ sum(BITS[k] for k in body)
        area = flood(BITS[head], empty)
        free = area & empty
        tail = bool(neighbors(area) & BITS[body[-1]])
        packed = np.packbits(np.array([bool(free & b) for b in BITS]))
        ate = i > 0 and score > clip["frames"][i-1][3]
        frame.extend([body, b64encode(packed).decode(), free.bit_count(), tail,
                      previous and not tail, ate, ate and not mask])
        previous = tail
    return clip


def examples():
    rows = [r for r in read(PUBLIC/"fixed.json") if r["evaluation"] == "M0"]
    for group in ("Base", "Order"):
        subset = [r for r in rows if r["group"] == group]
        for label, choices in [
            ("最高得点", subset),
            ("長身体の全方向衝突", [r for r in subset if r["forced"] and r["length"]>=30]),
            ("餌直後に安全手なし", [r for r in subset if r["forced"] and
                              immediate_trap(r)])]:
            if choices:
                best = max(choices, key=lambda r: r["length"])
                yield group+" "+label, best["policy"][-1], LIMIT, best["seed"]


def immediate_trap(r):
    from .protocol import load_protocol
    actions = read(ROOT/"fixed"/r["policy"]/"actions.json")[str(r["seed"])]
    with load_protocol().make_env() as env:
        env.reset(seed=r["seed"])
        for a in actions[:-1]:
            env.step(a)
        return env.unwrapped._game.steps_without_food == 0 and r["length"] > 3


def capture(label, step, seed, group):
    base = group == "Base"
    name = ("Wide-" if base else "Order-")+label
    model = load(name, step)
    with model.wrapper(model.protocol.make_env()) as env:
        trace = play(model, env, seed, "M0")
    if seed in model.protocol.seeds("development"):
        path = (location(name)/f"development-{step}"/"episodes.json" if base
                else ROOT/name/f"development-{step}.json")
        ref = next(r for r in read(path) if r["seed"] == seed)
        assert all(trace[k] == ref[k] for k in ("steps", "food_eaten", "end_reason"))
    else:
        assert seed in model.protocol.seeds("comparison")
        ref = next(r for r in read(ROOT/"fixed"/name/"episodes.json")
                   if r["seed"] == seed and r["evaluation"]=="M0")
        assert ref["digest"] == describe(trace, "R0")["digest"]
    return annotate(save_clip(PUBLIC, trace, f"m0-{seed}", step))


def publish(p):
    p.stage("replay", detail="同一環境 seed・左右同期再生")
    tasks = [("開発", k, n*10000, 1000000) for k in SEEDS for n in (10, 30, 50, 70, 100)]
    tasks.extend(examples())
    with viewer(PUBLIC) as add:
        for i, (label, key, step, seed) in enumerate(tasks, 1):
            guard(p, 384)
            p.update(detail=f"並列再生 {i}/{len(tasks)} · {label} {key}")
            a, b = (capture(key, step, seed, group) for group in ("Base", "Order"))
            add(dict(condition="Order comparison", example=label, trial=key, seed=seed, transition=step,
                     base=a["file"], order=b["file"], left=a["score"], right=b["score"],
                     steps=max(a["steps"], b["steps"]), frames=[a,b]))
    p.wait("並列リプレイ生成完了", "テストと報告書へ")
