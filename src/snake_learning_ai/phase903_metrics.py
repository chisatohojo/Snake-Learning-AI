"""Tied-score metrics and cohort-separated analysis of collision forecasts."""
from collections import Counter, defaultdict

import numpy as np

from .phase3 import read
from .phase902_report import summarize, tabulate
from .phase903 import ROOT, PUBLIC, NAMES, HORIZONS, THRESHOLD, standard
from .phase903_eval import stream, target
from .training_report import write_csv


def rank_auc(y, p):
    """Rank-only metrics, grouping exact ties, also valid for unbounded scores."""
    n, positives = len(y), int(y.sum())
    roc = ap = None
    if 0 < positives < n:
        idx = np.argsort(-p, kind="stable")
        ends = np.flatnonzero(np.r_[p[idx][1:] != p[idx][:-1], True])
        hits = y[idx].cumsum()[ends]
        recall = np.r_[0., hits/positives]
        fpr = np.r_[0., (ends+1-hits)/(n-positives)]
        roc = float(np.dot(np.diff(fpr), (recall[1:]+recall[:-1])*.5))
        ap = float(np.dot(np.diff(recall), hits/(ends+1)))
    return roc, ap


def metrics(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=float)
    if (y.shape != p.shape or np.any((y != 0) & (y != 1))
            or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1))):
        raise ValueError("Invalid probability or label")
    n, positives = len(y), int(y.sum())
    call = p >= THRESHOLD
    predicted = int(call.sum())
    tp = int(y[call].sum())
    fp, fn = predicted-tp, positives-tp
    roc, ap = rank_auc(y, p)
    return dict(n=n, positives=positives, rate=positives/n if n else None,
                predicted=predicted, tp=tp, fp=fp, fn=fn, tn=n-fp-positives,
                precision=tp/predicted if predicted else None,
                recall=tp/positives if positives else None,
                f1=2*tp/(predicted+positives) if predicted+positives else None,
                roc_auc=roc, pr_auc=ap, brier=float(np.mean((p-y)**2)) if n else None,
                mean_prediction=float(p.mean()) if n else None)


def development():
    trials = [np.load(ROOT/"diagnostics"/f"{name}.npz")["states"] for name in NAMES]
    scores, calibration, remaining = [], [], []
    for name, x in zip((*NAMES, "all"), [*trials, np.concatenate(trials)]):
        distance = x[:, 1]
        hit = x[:, 2].astype(bool)
        for j, h in enumerate(HORIZONS):
            valid = hit | (x[:, 3] == 1) | (distance >= h)
            y = (hit & (distance <= h))[valid]
            pred = x[valid, 5+j]
            for rule, vals in (("P2", pred), ("negative", np.zeros_like(pred))):
                scores.append(dict(name=name, horizon=h, rule=rule, missing=int((~valid).sum()),
                                   **metrics(y, vals)))
            if name != "all":
                continue
            bins = np.minimum(9, (pred*10).astype(int))
            for k in range(10):
                subset = bins == k
                calibration.append(dict(horizon=h, lower=k/10, n=int(subset.sum()),
                                        predicted=pred[subset].mean() if subset.any() else None,
                                        observed=y[subset].mean() if subset.any() else None))
            for t in range(1, 102):
                subset = hit & ((distance == t) if t <= 100 else (distance > 100))
                if subset.any():
                    remaining.append(dict(horizon=h, turns=t, n=int(subset.sum()),
                                          risk=x[subset, 5+j].mean(), q=x[subset, 7].mean(),
                                          agreement=x[subset, 8+j].mean()))
    write_csv(PUBLIC/"forecasts.csv", scores)
    write_csv(PUBLIC/"calibration.csv", calibration)
    write_csv(PUBLIC/"remaining.csv", remaining)
    return calibration, remaining


def branch_tables():
    risk_rank, agree = defaultdict(Counter), defaultdict(Counter)
    samples = defaultdict(list)
    for ep in stream():
        for point in ep["points"]:
            for h, probs in zip(HORIZONS, point["risk"], strict=True):
                order = sorted(range(3), key=lambda a: (probs[a], a))
                actual = point["raw"]
                lag = point["lag"]
                for k in (lag, -1):
                    agree[h, k].update(dict(n=1, same=int(order[0] == actual), selected_risk=probs[actual],
                                            lowest=probs[order[0]]))
                for r in point["branches"]:
                    a = r["action"]
                    y = target(r["steps"], r["end"], h)
                    if y is None:
                        continue
                    risk_rank[h, order.index(a)+1].update(dict(
                        n=1, probability=probs[a], survival=r["survival"], collision=y,
                        immediate=int(r["immediate"]), cap=int(r["censored"])))
                    samples[h, "chosen" if r["actual"] else "other"].append((y, probs[a]))
    scores = [dict(horizon=h, actions=which, **metrics(*zip(*values)))
              for (h, which), values in samples.items()]
    ranked = list(tabulate(risk_rank, ("horizon", "rank")))
    write_csv(PUBLIC/"risk-rank.csv", ranked)
    write_csv(PUBLIC/"branch-forecasts.csv", scores)
    write_csv(PUBLIC/"agreement.csv", list(tabulate(agree, ("horizon", "lag"))))
    p2 = summarize(stream())
    p2["alternatives"] = [r for r in p2["alternatives"] if r["episodes"]]
    if len(p2["nearest"]) != 500:
        raise ValueError("Missing P2 traces")
    for key in ("alternatives", "decisions", "ranks", "decision_trial", "decision_length"):
        prior = read(standard.PUBLIC/(key+".json")) if key in ("alternatives", "decisions") else None
        if prior is None:
            import csv
            with (standard.PUBLIC/(key+".csv")).open(encoding="utf-8-sig") as f:
                prior = list(csv.DictReader(f))
        old = [dict(condition="P0" if int(r["step"]) == standard.START else "P1", **r) for r in prior]
        write_csv(PUBLIC/(key+".csv"), old+[dict(condition="P2", **r) for r in p2[key]])
    write_csv(PUBLIC/"nearest.csv", p2["nearest"])
    return p2, ranked
