"""Conditional discrimination, paired decisions and descriptive strata."""
from itertools import combinations
from statistics import mean

import numpy as np

from .phase903_metrics import metrics, rank_auc
from .phase904 import HORIZONS, NAMES, NEAR, SEEDS

BANDS = (3, 10, 20, 30, 40, 50)
SOURCES = ("impact", "normal")


def band(length):
    return max(b for b in BANDS if b <= length)


def flatten(ep, pt):
    q = pt["q"]
    a, b, _ = sorted(q, reverse=True)
    result = []
    for i, branch in enumerate(pt["branches"]):
        if branch["action"] != i or pt["raw"] != int(np.argmax(q)):
            raise ValueError("Invalid ordering or Q choice")
        outcome = {k: branch[k] for k in ("immediate", "collision", "steps", "survival",
                                          "food", "end", "y10", "y50")}
        result.append(dict(name=ep["name"], train_seed=SEEDS[ep["name"][-1]], seed=ep["seed"],
                           index=pt["steps"], length=pt["length"], lower=band(pt["length"]),
                           gap=a-b, action=i, chosen=i == pt["raw"], q=q[i],
                           p10=pt["risk"][0][i], p50=pt["risk"][1][i], **outcome))
    return result


def safe(state):
    return [r for r in state if not r["immediate"]]


def cutoffs(states):
    return {name: float(np.quantile([s[0]["gap"] for s in states
                                     if s[0]["name"] == name and len(safe(s)) >= 2], NEAR))
            for name in NAMES}


def strata(states):
    yield "all", "all", states
    for name in NAMES:
        yield "trial", name, [s for s in states if s[0]["name"] == name]
    for low in BANDS:
        yield "length", low, [s for s in states if s[0]["lower"] == low]


def cohorts(states):
    rows = [a for state in states for a in state]
    for choice in ("all", "chosen", "other"):
        subset = rows if choice == "all" else [a for a in rows if a["chosen"] == (choice == "chosen")]
        yield choice, "all", subset
        yield choice, "safe_first", [r for r in subset if not r["immediate"]]


def measure(rows, h):
    valid = [r for r in rows if r[f"y{h}"] is not None]
    y = np.array([r[f"y{h}"] for r in valid], dtype=int)
    mask = np.array([r["immediate"] for r in valid], dtype=bool)
    prob = np.array([r[f"p{h}"] for r in valid])
    q = -np.array([r["q"] for r in valid])
    base = dict(total=len(rows), missing=len(rows)-len(valid), immediate=int(mask.sum()),
                later=int(y.sum()-mask.sum()), negatives=int(len(y)-y.sum()))
    results = []
    reliability = []
    for method, score in (("P2", prob), ("instant", mask.astype(float)), ("zero", np.zeros(len(y))),
                          ("negative_q", q)):
        if method == "negative_q":
            values = {k: None for k in results[0] if k not in base}
            roc, ap = rank_auc(y, q)
            values.update(n=len(y), positives=int(y.sum()), rate=float(y.mean()) if len(y) else None,
                          roc_auc=roc, pr_auc=ap)
        else:
            values = metrics(y, score)
            if method == "instant" and values["roc_auc"] is not None:
                check = .5+.5*base["immediate"]/values["positives"]
                if not np.isclose(values["roc_auc"], check, atol=1e-12, rtol=0):
                    raise ValueError("Incorrect instant AUC")
            bins = np.minimum(9, (score*10).astype(int))
            for k in range(10):
                sub = bins == k
                reliability.append(dict(method=method, bin=k, n=int(sub.sum()),
                                        predicted=float(score[sub].mean()) if sub.any() else None,
                                        observed=float(y[sub].mean()) if sub.any() else None))
        results.append({**base, **values, "method": method})
    return results, reliability


def credit(good, bad):
    return .5 if good == bad else float(good > bad)


def decisions(state, h, only_safe=True):
    """Score unlike-outcome pairs. Compare two post-hoc first moves separately."""
    actions = safe(state)
    if len(actions) < 2:
        return None
    key = f"y{h}"
    pk = f"p{h}"
    pairs = []
    for a, b in combinations(actions, 2):
        if None in (a[key], b[key]) or a[key] == b[key]:
            continue
        good, bad = (a, b) if b[key] else (b, a)
        pairs.append((credit(good["q"], bad["q"]), credit(bad[pk], good[pk])))
    options = actions if only_safe else state
    q = max(options, key=lambda r: r["q"])
    risk = min(options, key=lambda r: r[pk])
    observed = None not in (q[key], risk[key])
    return dict(pairs=len(pairs), right_q=sum(x for x, _ in pairs), right_p=sum(y for _, y in pairs),
                same=q["action"] == risk["action"], valid=observed,
                better=observed and q[key] > risk[key], worse=observed and q[key] < risk[key],
                survival=risk["survival"]-q["survival"], food=risk["food"]-q["food"])


def compare(states, h, only_safe=True):
    data = [item for state in states if (item := decisions(state, h, only_safe)) is not None]
    n = len(data)
    pairs = sum(r["pairs"] for r in data)
    def total(key):
        return sum(r[key] for r in data)
    changed = [r for r in data if not r["same"]]
    return dict(states=n, pair_states=sum(r["pairs"] > 0 for r in data), pairs=pairs,
                q_accuracy=total("right_q")/pairs if pairs else None,
                risk_accuracy=total("right_p")/pairs if pairs else None,
                same=total("same"), agreement=total("same")/n if n else None,
                valid=total("valid"), missing=n-total("valid"), better=total("better"), worse=total("worse"),
                changed=len(changed), survival_delta=total("survival")/n if n else None,
                food_delta=total("food")/n if n else None,
                changed_survival=mean(r["survival"] for r in changed) if changed else None,
                changed_food=mean(r["food"] for r in changed) if changed else None)


def analyze(source, states):
    thresholds = cutoffs(states)
    scores, calibration, pairs = [], [], []
    for group, label, subset in strata(states):
        meta = dict(source=source, group=group, label=label)
        for choice, first, rows in cohorts(subset):
            for h in HORIZONS:
                values, bins = measure(rows, h)
                key = dict(**meta, choice=choice, first=first, horizon=h)
                scores.extend(dict(**key, **r) for r in values)
                if group == "all":
                    calibration.extend(dict(**key, **r) for r in bins)
        close = [s for s in subset if s[0]["gap"] <= thresholds[s[0]["name"]]]
        for h in HORIZONS:
            for name, selected in (("all", subset), ("close", close)):
                for pool in ("safe", "three"):
                    pairs.append(dict(**meta, horizon=h, gap=name, pool=pool,
                                      **compare(selected, h, pool == "safe")))
    return scores, calibration, pairs, thresholds
