"""Paired P0/P1/P2 clips. Predictions are annotated only after the model acts."""
import numpy as np

from .phase3 import read
from .phase90_media import make_clip, viewer
from .phase901_media import parallel
from .phase902 import stream as prior_stream
from .phase903 import (ROOT, PUBLIC, NAMES, SEEDS, MODES, START, END, THRESHOLD, agent,
                       available, weights, standard, prior)
from .phase903_eval import risks, stream, target
from .replay import Replay
from .training_report import write_csv

CONDITIONS = ("P0", "P1", "P2")


def examples():
    chosen = {}
    labels = ("予測成功", "予測失敗", "Qと予測の矛盾")
    for ep in stream():
        for pt in ep["points"]:
            raw = pt["raw"]
            prob = pt["risk"][0]
            other = min((a for a in range(3) if a != raw), key=lambda a: prob[a])
            if pt["lag"] >= 10 or not pt["branches"][other]["alive_10"]:
                continue
            diff = prob[raw]-prob[other]
            candidates = (prob[raw] >= THRESHOLD and prob[other] < THRESHOLD,
                          prob[raw] < THRESHOLD, diff > 0)
            for i, flag in enumerate(candidates):
                if flag:
                    score = (prob[raw], -prob[raw], diff)[i]
                    if i not in chosen or score > chosen[i][0]:
                        chosen[i] = score, ep, pt, other
    for i, label in enumerate(labels):
        if i in chosen:
            _, ep, pt, other = chosen[i]
            yield label, ep, pt, other


def branches(episode, replay, lag, action):
    pick = next((r for r in episode["points"] if r["lag"] == lag), episode["points"][0])
    if action == pick["raw"]:
        action = (action+1) % 3
    data = parallel(replay, episode, (pick["lag"], action))
    for view, pt in zip(data["points"], episode["points"], strict=True):
        for alt, row in zip(view["options"], pt["branches"], strict=True):
            alt.update(actual_hits=[target(row["steps"], row["end"], h) for h in (10, 50)],
                       survival=row["survival"], food=row["food"])
    return data


def publish(p):
    library = ROOT/"video"
    fixed = {(r["condition"], r["policy"], r["seed"], r["evaluation"]): r
             for r in read(ROOT/"episodes.json")}
    featured = list(examples())
    keys = {(ep["name"], ep["seed"]) for _, ep, _, _ in featured}
    old = {(ep["name"], ep["seed"], ep["step"]): ep for ep in prior_stream()
           if (ep["name"], ep["seed"]) in keys}
    metadata = []
    with viewer(library) as full, viewer(PUBLIC) as public:
        def save(condition, model, seed, mode, label, reference, expose, branch=None):
            clip = make_clip(library/condition, model, seed, mode, label, reference)
            clip["file"] = condition+"/"+clip["file"]
            clip["condition"] = condition
            if condition == "P2":
                values = np.stack(model.greedy.values)
                for f, pred in zip(clip["frames"], risks(model, values), strict=True):
                    f.append(pred.astype(float).round(6).tolist())
            replay = Replay.load(library/clip["file"])
            if branch:
                clip["counterfactual"] = branches(branch[0], replay, *branch[1:])
            full(clip)
            if expose:
                replay.save(PUBLIC/clip["file"])
                public(clip)

        for name in NAMES:
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], method="P0 / P1 / P2 · 同一開発盤面")
            for condition in reversed(CONDITIONS):
                stages = [START] if condition == "P0" else range(END, START, -prior.PERIOD)
                for step in stages:
                    if not available(p):
                        return
                    p.update(detail=f"{name} · {condition} · {step:,} · 3方式を検証")
                    model = (agent if condition == "P2" else standard.agent)(name, "cuda", step)
                    path = (weights if condition == "P2" else standard.weights)(name, step)
                    reference = read(path.parents[1]/f"development-{step}"/"episodes.json")[0]
                    if reference["seed"] != 1000000:
                        raise ValueError("Wrong common seed")
                    for mode in MODES:
                        save(condition, model, reference["seed"], mode, "共通盤面",
                             reference if mode == "M0" else None, step in (START, END) or name == NAMES[0])
                    del model
            print(name, flush=True)
        for label, ep, pt, other in featured:
            name, seed = ep["name"], ep["seed"]
            metadata.append(dict(example=label, name=name, seed=seed, lag=pt["lag"], selected=pt["raw"],
                                 alternative=other, selected_p10=pt["risk"][0][pt["raw"]],
                                 other_p10=pt["risk"][0][other], delta=pt["branches"][other]["delta"]))
            for condition in reversed(CONDITIONS):
                if not available(p):
                    return
                p.stage("replay", trial=name, seed=SEEDS[name[-1]], detail=f"{label} / {condition} / {seed}")
                step = START if condition == "P0" else END
                model = (agent if condition == "P2" else standard.agent)(name, "cuda", step)
                item = ep if condition == "P2" else old[name, seed, step]
                for mode in MODES:
                    fork = (item, pt["lag"], other) if mode == "M0" and item["points"] else None
                    save(condition, model, seed, mode, label, fixed[condition, name, seed, mode], True, fork)
                del model
    if metadata:
        write_csv(PUBLIC/"examples.csv", metadata)
    p.wait("予測と実測のリプレイ作成完了", "検証と Git 反映へ")
