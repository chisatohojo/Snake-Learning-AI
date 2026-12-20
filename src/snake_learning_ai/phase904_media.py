"""Illustrative cases from the periodic sample. Outcomes never enter inference."""
from copy import deepcopy

import numpy as np

from .phase90_media import make_clip, viewer
from .phase901_media import compact
from .phase903_eval import risks
from .phase904 import (PUBLIC, ROOT, END, LIMIT, Action, agent, available, normal, rebuild,
                       SEEDS, THRESHOLD)
from .training_report import write_csv

TURNS = ("直進", "左折", "右折")
LABELS = ("即時のみ正解", "数手先の衝突を検出", "安全手の誤警報", "Qと危険度の矛盾",
          "低リスク手で改善", "低リスク手で悪化")


def examples():
    best = {}
    for ep in normal():
        for pt in ep["points"]:
            rows = pt["branches"]
            prob = pt["risk"][0]
            valid = [i for i, r in enumerate(rows) if not r["immediate"] and r["y10"] is not None]
            raw = pt["raw"]
            if len(valid) < 2 or raw not in valid:
                continue
            low = min(valid, key=prob.__getitem__)
            for i, r in enumerate(rows):
                cp = prob[i]
                missed = any(rows[j]["y10"] and prob[j] < THRESHOLD for j in valid)
                changed = low == i and raw != low and len(valid) == sum(not x["immediate"] for x in rows)
                different = changed and prob[raw] > cp
                improve = different and rows[raw]["y10"] == 1 and r["y10"] == 0
                worse = different and rows[raw]["y10"] == 0 and r["y10"] == 1
                candidates = (
                    (r["immediate"] and cp >= THRESHOLD and missed, cp),
                    (r["collision"] is not None and 3 <= r["collision"] <= 10 and cp >= THRESHOLD, cp),
                    (r["y50"] == 0 and cp >= THRESHOLD, cp),
                    (different and prob[raw] >= THRESHOLD > cp, prob[raw]-cp),
                    (improve, r["survival"]-rows[raw]["survival"]),
                    (worse, rows[raw]["survival"]-r["survival"]))
                for j, (ok, merit) in enumerate(candidates):
                    if ok and (j not in best or merit > best[j][0]):
                        best[j] = merit, ep, pt, i
    return best


def package(ep, pt, focus):
    state = rebuild(pt)
    options = []
    raw = pt["raw"]
    order = sorted(range(3), key=lambda i: -pt["q"][i])
    for r in pt["branches"]:
        g = deepcopy(state)
        frames = [compact(g)]
        for a in r["actions"]:
            g.advance(Action(a))
            frames.append(compact(g))
        a = r["action"]
        if ((g.end_reason or "horizon") != r["end"] or len(g.snake)-len(state.snake) != r["food"]
                or (a == raw and r["actions"] != ep["actions"][pt["steps"]:pt["steps"]+LIMIT])):
            raise ValueError("Example mismatch")
        options.append(dict(**r, q=pt["q"][a], frames=frames, rank=order.index(a)+1,
                            actual_hits=[r["y10"], r["y50"]]))
    other = focus if focus != raw else (focus+1)%3
    return dict(lag=0, action=other, points=[dict(lag=0, raw=raw, options=options, index=pt["steps"])])


def publish(p):
    p.stage("replay", detail="開発盤面の3行動を同時再生する事例を照合")
    chosen = examples()
    rows = []
    with viewer(PUBLIC) as add:
        for k, label in enumerate(LABELS):
            meta = dict(example=label, trial=None, seed=None, step=None, action=None, risk10=None, collision=None)
            rows.append(meta)
            if k not in chosen:
                meta["trial"] = "該当なし"
                continue
            if not available(p):
                return
            _, ep, pt, i = chosen[k]
            name = ep["name"]
            p.update(trial=name, seed=SEEDS[name[-1]], detail=label)
            model = agent(name, "cuda", END)
            clip = make_clip(PUBLIC, model, ep["seed"], "M0", label, None)
            pred = risks(model, np.stack(model.greedy.values))
            np.testing.assert_allclose(pred[pt["steps"]], pt["risk"], rtol=0, atol=1e-6)
            if [f[4] for f in clip["frames"]] != ep["actions"]:
                raise ValueError("Original M0 replay mismatch")
            for f, v in zip(clip["frames"], pred, strict=True):
                f.append(v.tolist())
            r = pt["branches"][i]
            meta.update(trial=name, seed=ep["seed"], step=pt["steps"]+1, action=i,
                        risk10=pt["risk"][0][i], collision=r["collision"])
            note = f"{label}　注目する手は{TURNS[i]}。10手予測 {pt['risk'][0][i]:.1%}。"
            note += f"{r['collision']}手目に衝突。" if r["collision"] else "追跡中に衝突なし。"
            note += " 1手目のみ変更し、以後は元のM0。"
            clip.update(condition="P2", audit=True, note=note, counterfactual=package(ep, pt, i))
            add(clip)
            del model
    write_csv(PUBLIC/"examples.csv", rows)
    p.wait("事例検証完了", "テスト・報告へ")
