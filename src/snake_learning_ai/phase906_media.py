"""Synchronized body-order and release-time overlays for post-hoc forks."""

from .phase90_media import make_clip, viewer
from .phase903_eval import risks
from .phase904_media import package
from .phase905 import ready
from .phase906 import merged_episodes, load_model, PUBLIC
from .phase906_analysis import widest
from .phase906_space import components, BITS, FULL
from .training_report import write_csv

import numpy as np


def examples():
    best = {}
    for ep in merged_episodes():
        for pt in ep["points"]:
            raw = pt["branches"][pt["raw"]]
            wide = widest(pt)
            r = ep["rows"][pt["steps"]]
            choices = [("循環", "loop" in pt["tags"]), ("全方向衝突", not r["safe"]),
                       ("退路喪失", "loss" in pt["tags"]), ("退路喪失の一手前", "entry" in pt["tags"])]
            if wide and wide is not raw and not raw["immediate"]:
                choices.extend([("広い手で延命", wide["survival"] > raw["survival"]),
                                ("広い手で悪化", wide["survival"] < raw["survival"])])
            for label, match in choices:
                key = ep["condition"], label
                if match:
                    merit = (r["length"], abs(wide["survival"]-raw["survival"]) if wide else 0)
                    if key not in best or merit > best[key][0]:
                        best[key] = merit, ep, pt
    return best


def publish(p):
    p.stage("replay", detail="3 行動の移動後盤面と身体順序を照合")
    best = examples()
    table = []
    with viewer(PUBLIC) as add:
        for j, ((condition, label), (_, ep, pt)) in enumerate(sorted(best.items())):
            ready(p, j == 0)
            name, seed = ep["name"], ep["seed"]
            model = load_model(condition, name)
            title = f"{condition} · {label}"
            clip = make_clip(PUBLIC/condition, model, seed, "M0", title, None)
            clip["file"] = condition+"/"+clip["file"]
            if [f[4] for f in clip["frames"]] != [r["action"] for r in ep["rows"]]:
                raise ValueError("Representative action sequence changed")
            if condition == "P2":
                for f, pred in zip(clip["frames"], risks(model, np.stack(model.greedy.values)), strict=True):
                    f.append(pred.tolist())
            options = package(dict(actions=[r["action"] for r in ep["rows"]]), pt, pt["raw"])
            for alt in options["points"][0]["options"]:
                for frame in alt["frames"]:
                    empty = FULL ^ sum(BITS[i] for i in frame["body"])
                    frame["components"] = len(components(empty, 0))
            note = f"{title} ｜ 体長 {pt['length']}。"
            if label == "循環":
                note += f"空間状態の周期は {ep['space_first'][1]} 手。"
            note += "初手を指定した後は同じ M0。衝突した側は移動前の状態で停止します。"
            clip.update(condition=condition, audit=True, escape=True, note=note, counterfactual=options)
            add(clip)
            table.append(dict(condition=condition, label=label, name=name, seed=seed, index=pt["steps"],
                              length=pt["length"], file=clip["file"]))
            del model
            p.update(detail=f"再生例 {j+1}/{len(best)} · {title}")
    write_csv(PUBLIC/"examples.csv", table)
    p.wait("リプレイ生成完了", "検証・レポートへ")
