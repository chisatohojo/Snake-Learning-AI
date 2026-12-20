"""Public examples and local all-checkpoint viewer. No NN calls in branch playback."""
from base64 import b64encode
from copy import deepcopy
import json

import numpy as np

from .game import Action, SnakeGame
from .phase3 import read
from .phase43 import MODES
from .phase90 import PERIOD
from .phase90_media import make_clip, viewer
from .phase901 import NAMES, SEEDS, END, FIXED, PUBLIC, ROOT, agent, available, weights
from .phase902 import frame, snapshot, stream
from .phase902_report import longer
from .replay import Replay
from .training_report import write_csv


def examples(rows):
    """Select after evaluation, never feed a choice back into the policy."""
    chosen = {}
    labels = ("即時衝突を回避", "直前は全方向衝突", "安全な一手の後に閉じ込め", "高体長で延命")
    for ep in stream():
        if not ep["points"]:
            continue
        forced = ep["points"][0]["safe"] == 0
        for point in ep["points"]:
            k = point["lag"]
            for alt in point["branches"]:
                if alt["actual"] or alt["immediate"]:
                    continue
                cases = (
                    k == 0 and alt["beyond"],
                    forced and 1 <= k <= 10 and longer(alt, k, 10),
                    alt["trapped"] and alt["steps"] <= 10 and not alt["beyond"],
                    point["length"] >= 70 and longer(alt, k, 10))
                for i, qualifies in enumerate(cases):
                    if not qualifies:
                        continue
                    key = (ep["step"] == END, alt["delta"], alt["gain"], -k, point["length"])
                    if i not in chosen or key > chosen[i][0]:
                        chosen[i] = key, ep, k, alt["action"]
    for i, label in enumerate(labels):
        if i not in chosen:
            yield label, None, None, None
            continue
        _, ep, lag, action = chosen[i]
        yield label, (ep["name"], ep["step"], ep["seed"], "M0"), ep, (lag, action)
    ordinary = [r for r in rows if r["transition"] == END and r["evaluation"] == "M0"]
    for label, subset in (("500万 M0 最高点", ordinary), ("全条件最高点", rows),
                          ("無餌循環", [r for r in rows if r["cycle_period"]])):
        r = max(subset, key=lambda r: r["food_eaten"], default=None)
        key = (r["policy"], r["transition"], r["seed"], r["evaluation"]) if r else None
        yield label, key, None, None


def compact(game):
    f = frame(game)
    bits = np.zeros(400, dtype=np.uint8)
    bits[f.pop("cells")] = 1
    f["mask"] = b64encode(np.packbits(bits)).decode("ascii")
    return f


def parallel(replay, ep, selected):
    """Rebuild the exact saved fork, including apple RNG, from the ordinary replay."""
    game = SnakeGame(replay.config, np.random.default_rng(replay.seed))
    points = {p["steps"]: p for p in ep["points"]}
    result = []
    for index, action in enumerate(replay.actions):
        if index in points:
            p = points[index]
            if any(p[k] != v for k, v in json.loads(json.dumps(snapshot(game))).items()):
                raise ValueError("Different playback state")
            options = []
            for row in p["branches"]:
                clone = deepcopy(game)
                frames = [compact(clone)]
                for a in row["actions"]:
                    clone.advance(Action(a))
                    frames.append(compact(clone))
                if ((clone.end_reason or "horizon") != row["end"]
                        or len(clone.snake)-len(game.snake) != row["food"]
                        or (row["actual"] and tuple(row["actions"]) != replay.actions[index:])):
                    raise ValueError("Divergent branch playback")
                options.append(dict(frames=frames, **{k: row[k] for k in
                                    ("action", "actions", "rank", "q", "delta", "gain", "end")}))
            result.append(dict(index=index, lag=p["lag"], raw=p["raw"], options=options))
        game.advance(Action(action))
    if len(result) != len(points) or game.end_reason != ep["end"]:
        raise ValueError("Wrong collision episode")
    return dict(lag=selected[0], action=selected[1], points=result[::-1])


def publish(p):
    seed = 1000000
    library = ROOT/"video"
    rows = read(ROOT/"episodes.json")
    fixed = {(r["policy"], r["transition"], r["seed"], r["evaluation"]): r for r in rows}
    selected = []
    with viewer(library) as full, viewer(PUBLIC) as public:
        def add(clip, show):
            full(clip)
            if show:
                Replay.load(library/clip["file"]).save(PUBLIC/clip["file"])
                public(clip)

        for name in NAMES:
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], method="Wide DDQN / 10万刻み")
            for step in range(END, 0, -PERIOD):
                if not available(p):
                    return
                p.update(detail=f"{name} · {step:,} · 同一盤面の3方式を照合")
                model = agent(name, "cuda", step)
                development = weights(name, step).parents[1]/f"development-{step}"/"episodes.json"
                expected = next(r for r in read(development) if r["seed"] == seed)
                for mode in MODES:
                    clip = make_clip(library, model, seed, mode, "共通盤面", expected if mode == "M0" else None)
                    add(clip, step in FIXED or (name == NAMES[0] and mode == "M0"))
                del model
            print(name, flush=True)
        for label, key, ep, selected_pair in examples(rows):
            if not key:
                selected.append(dict(example=label, trial="該当なし", step=None, seed=None, mode=None,
                                     score=None, lag=None, action=None))
                continue
            if not available(p):
                return
            name, step, seed, chosen_mode = key
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], detail=f"{label} / {name} / {step:,}")
            model = agent(name, "cuda", step)
            for mode in MODES:
                clip = make_clip(library, model, seed, mode, label, fixed[name, step, seed, mode])
                if ep and mode == "M0":
                    clip["counterfactual"] = parallel(Replay.load(library/clip["file"]), ep, selected_pair)
                add(clip, True)
            del model
            lag, action = selected_pair or (None, None)
            selected.append(dict(example=label, trial=name, step=step, seed=seed, mode=chosen_mode,
                                 score=fixed[key]["food_eaten"], lag=lag, action=action))
    write_csv(PUBLIC/"examples.csv", selected)
    p.wait("全時点と分岐のリプレイ作成完了", "テスト・Git 反映へ")
