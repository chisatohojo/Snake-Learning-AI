"""Publish the P2 forecast audit with matched horizons across both cohorts."""
from matplotlib.figure import Figure
import numpy as np

from .comparison import write_table
from .phase3 import read
from .phase904 import PUBLIC, ROOT, archive, normal, design, HORIZONS, NAMES
from .phase904_stats import analyze, flatten, SOURCES
from .phase903_metrics import rank_auc
from .training import write_json
from .training_report import style, write_csv


def attribution(states, h):
    rows = [a for s in states for a in s if not a["chosen"] and a[f"y{h}"] is not None]
    labels = np.array([r[f"y{h}"] for r in rows])
    prob = np.array([r[f"p{h}"] for r in rows])
    hit = np.array([r["immediate"] for r in rows])
    subset = hit | (labels == 0)
    instant = rank_auc(labels[subset], prob[subset])[0]
    delayed = rank_auc(labels[~hit], prob[~hit])[0]
    pooled = rank_auc(labels, prob)[0]
    w = float(hit.sum()/labels.sum())
    if not np.isclose(pooled, w*instant+(1-w)*delayed, atol=1e-12, rtol=0):
        raise ValueError("AUC decomposition mismatch")
    return dict(horizon=h, immediate_fraction=w, immediate_auc=instant, later_auc=delayed, combined=pooled,
                oracle_auc=.5+.5*w, immediate_excess=w*(instant-.5), later_excess=(1-w)*(delayed-.5))


def curves(scores, bins, pairs):
    colors = ("#087f73", "#c46b34", "#5173a4", "#835597")
    methods = ("P2", "instant", "zero", "negative_q")
    fig = Figure(figsize=(12, 8), layout="constrained")
    for ax, (source, h) in zip(fig.subplots(2, 2).ravel(), [(s,h) for s in SOURCES for h in HORIZONS]):
        style(ax, f"{source.title()} · unchosen actions · {h} steps")
        sub = [r for r in scores if r["source"] == source and r["group"] == "all"
               and r["horizon"] == h and r["choice"] == "other"]
        for j, (method, color) in enumerate(zip(methods, colors)):
            values = [r["roc_auc"] for r in sub if r["method"] == method]
            bars = ax.bar(np.arange(2)+(j-1.5)*.21, values, width=.2, color=color, label=method)
            ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set(xticks=[0,1], xticklabels=["All", "Excluding first-step hits"], ylim=(0,1.12), ylabel="ROC-AUC")
        ax.axhline(.5, color="#334d5e", linestyle="--", lw=.8)
    fig.axes[0].legend(ncol=4, fontsize=8, loc="lower center")
    fig.savefig(PUBLIC/"discrimination.png", dpi=145)

    fig = Figure(figsize=(12, 8), layout="constrained")
    for ax, (source, h) in zip(fig.subplots(2, 2).ravel(), [(s,h) for s in SOURCES for h in HORIZONS]):
        style(ax, f"{source.title()} · safe first action · {h} steps")
        ax.plot([0,1], [0,1], "--", color="#8694a0")
        for label, color in zip(("all","chosen","other"), colors):
            r = [v for v in bins if v["source"] == source and v["horizon"] == h and v["method"] == "P2"
                 and v["choice"] == label and v["first"] == "safe_first" and v["n"]]
            ax.plot([v["predicted"] for v in r], [v["observed"] for v in r], ".-", label=label, color=color)
        ax.set(xlabel="Mean predicted probability", ylabel="Observed collision rate", xlim=(0,1), ylim=(0,1.03))
        ax.legend(fontsize=8)
    fig.savefig(PUBLIC/"calibration.png", dpi=145)

    fig = Figure(figsize=(12, 8), layout="constrained")
    for ax, (source, h) in zip(fig.subplots(2, 2).ravel(), [(s,h) for s in SOURCES for h in HORIZONS]):
        style(ax, f"{source.title()} · unlike outcomes within a board · {h} steps")
        rows = [r for r in pairs if r["source"] == source and r["horizon"] == h and r["pool"] == "safe"
                and (r["group"] == "all" or r["group"] == "trial" and r["gap"] == "all")]
        for j, (label, key) in enumerate((("Maximum Q","q_accuracy"),("Minimum risk","risk_accuracy"))):
            ax.bar(np.arange(len(rows))+(j-.5)*.36, [np.nan if r[key] is None else r[key] for r in rows],
                   width=.35, label=label, color=colors[j])
        ax.set(xticks=range(7), xticklabels=["All","Close",*[s[-1] for s in NAMES]], ylim=(0,1.12),
               ylabel="Pair accuracy")
        ax.axhline(.5, color="#334d5e", linestyle="--", lw=.8)
    fig.axes[0].legend(ncol=2, fontsize=8, loc="upper right")
    fig.savefig(PUBLIC/"pairs.png", dpi=145)


def lead_times(source, states):
    """Can a head distinguish later hits after also removing near-term collisions?"""
    rows = [r for s in states for r in s if not r["chosen"]]
    for h in HORIZONS:
        for skip in (0, 1, 2, 3, 5, 10, 20, 30):
            if skip >= h:
                continue
            subset = [r for r in rows if r[f"y{h}"] is not None
                      and (r["collision"] is None or r["collision"] > skip)]
            y = np.array([r[f"y{h}"] for r in subset])
            p2 = np.array([r[f"p{h}"] for r in subset])
            q = -np.array([r["q"] for r in subset])
            yield dict(source=source, horizon=h, exclude_through=skip, valid=len(y), hits=int(y.sum()),
                       p2_auc=rank_auc(y, p2)[0], negative_q_auc=rank_auc(y, q)[0])


def publish(p):
    p.stage("aggregation", detail="同一盤面の行動ペア・即時衝突の寄与・校正を照合")
    if read(ROOT/"design.json") != design():
        raise ValueError("Input archive changed")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    write_json(PUBLIC/"design.json", design())
    scores, bins, pairs, cuts, parts, lead = [], [], [], [], [], []
    for source, episodes in zip(SOURCES, (archive(), normal())):
        states = [flatten(ep, pt) for ep in episodes for pt in ep["points"]]
        if source == "impact":
            if len(states) != 3353 or sum(r["immediate"] and not r["chosen"] for s in states for r in s) != 1718:
                raise ValueError("Previous comparison does not match")
        elif 3*len(states) != read(ROOT/"run.json")["total"]:
            raise ValueError("Missing development decisions")
        write_csv(ROOT/f"{source}-actions.csv", [a for state in states for a in state])
        values, calibration, choices, quantiles = analyze(source, states)
        lead.extend(lead_times(source, states))
        scores.extend(values)
        bins.extend(calibration)
        pairs.extend(choices)
        cuts.extend(dict(source=source, name=name, cutoff=v) for name, v in quantiles.items())
        for h in HORIZONS:
            parts.append(dict(source=source, **attribution(states, h)))
        print(source, len(states), parts[-2:], flush=True)
    for key, rows in (("metrics", scores), ("pairs", pairs), ("decomposition", parts),
                      ("cutoffs", cuts), ("calibration", bins), ("lead-times", lead)):
        write_table(PUBLIC/key, rows)
    curves(scores, bins, pairs)
    p.wait("判別・行動選択の集計完了", "再生例と回帰テストへ")
