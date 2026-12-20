"""Three synchronized trajectories from the new, fixed-cutoff observations."""
import numpy as np

from .phase90_media import make_clip, viewer
from .phase903_eval import risks
from .phase904_media import TURNS, package
from .phase905 import PUBLIC, END, agent, episodes, gap, plan, ready
from .phase905_stats import choices
from .training_report import write_csv

LABELS = ("D で10手衝突を回避", "D で10手以内に衝突", "D で得点増", "D で得点減",
          "Q 上位2手への限定が有利", "Q 上位2手への限定が不利", "10手と50手の順位が逆転")


def examples(cuts):
    best = {}
    for ep in episodes():
        for pt in ep["points"]:
            if pt["previous"] or gap(pt["q"]) > cuts[ep["name"]]:
                continue
            pick = choices(pt, "three")
            a, b, _, d, e = [pt["branches"][pick[k]] for k in "ABCDE"]
            if a is d or any(r["y50"] is None for r in (a, b, d, e)):
                continue
            ds, df = d["survival"]-a["survival"], d["food"]-a["food"]
            candidates = [(a["y10"] > d["y10"], ds), (a["y10"] < d["y10"], -ds),
                          (df > 0, df), (df < 0, -df), (b["y10"] > d["y10"], ds),
                          (b["y10"] < d["y10"], -ds), (d is not e, abs(ds))]
            for j, (valid, merit) in enumerate(candidates):
                if valid and (j not in best or merit > best[j][0]):
                    best[j] = merit, ep, pt
    return best


def publish(p):
    p.stage("replay", detail="新規拮抗盤面から A〜E の並列再生例を検証")
    best = examples({r["name"]: r["fixed"] for r in plan()})
    rows = []
    with viewer(PUBLIC) as add:
        for i, label in enumerate(LABELS):
            meta = dict(example=label, name="該当なし", seed=None, step=None, gap=None,
                        A=None, B=None, C=None, D=None, E=None)
            rows.append(meta)
            if i not in best:
                continue
            _, ep, pt = best[i]
            name = ep["name"]
            ready(p, i == 0)
            model = agent(name, "cuda", END)
            clip = make_clip(PUBLIC, model, ep["seed"], "M0", label, None)
            pred = risks(model, np.stack(model.greedy.values))
            np.testing.assert_allclose(pred[pt["steps"]], pt["risk"], rtol=0, atol=1e-6)
            if [f[4] for f in clip["frames"]] != ep["actions"]:
                raise ValueError("Representative episode changed")
            for frame, risk in zip(clip["frames"], pred, strict=True):
                frame.append(risk.tolist())
            pick = choices(pt, "three")
            meta.update(name=name, seed=ep["seed"], step=pt["steps"]+1, gap=gap(pt["q"]), **pick)
            a, d = (pt["branches"][pick[k]] for k in "AD")
            note = (f"{label} ｜ Q差 {meta['gap']:.6f} ｜ A（実行）{TURNS[pick['A']]} → "
                    f"D {TURNS[pick['D']]} ｜ 生存 {d['survival']-a['survival']:+d} 手、"
                    f"餌 {d['food']-a['food']:+d} 個。初手のみ分岐。"
                    "A 最大Q、B/C 最低危険度、D/E Q上位2手の最低危険度（各10/50手）。")
            clip.update(condition="P2", audit=True, note=note, decisions=pick,
                        counterfactual=package(ep, pt, pick["D"]))
            add(clip)
            del model
    write_csv(PUBLIC/"examples.csv", rows)
    p.wait("並列再生例の照合完了", "テストと報告へ")
