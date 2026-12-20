"""Board-matched, first-action-only comparisons. A is the within-pool reference."""
from itertools import combinations
from statistics import mean, stdev

from .phase904_stats import credit, band

METHODS = "ABCDE"
POOLS = ("three", "safe")
HORIZONS = (10, 50)


def choices(pt, pool):
    candidates = [i for i, b in enumerate(pt["branches"]) if pool == "three" or not b["immediate"]]
    if len(candidates) < 2:
        return None
    top = sorted(candidates, key=lambda i: (-pt["q"][i], i))[:2]

    def minimum(options, risk):
        return min(options, key=lambda i: (risk[i], i))

    short, long = pt["risk"]
    return dict(A=top[0], B=minimum(candidates, short), C=minimum(candidates, long),
                D=minimum(top, short), E=minimum(top, long))


def pairs(pt, pool, h, top_two):
    ids = [i for i, b in enumerate(pt["branches"]) if pool == "three" or not b["immediate"]]
    if top_two:
        ids = sorted(ids, key=lambda i: (-pt["q"][i], i))[:2]
    risk = pt["risk"][HORIZONS.index(h)]
    q = pt["q"]
    n = right_q = right_p = 0
    for a, b in combinations(ids, 2):
        x, y = (pt["branches"][i][f"y{h}"] for i in (a, b))
        if x is None or y is None or x == y:
            continue
        good, bad = (a, b) if y else (b, a)
        n += 1
        right_q += credit(q[good], q[bad])
        right_p += credit(risk[bad], risk[good])
    return n, right_q, right_p


def rate(x, n):
    return x/n if n else None


class Outcome:
    def __init__(self):
        self.n = self.changed = self.instant = self.later = 0
        self.survival = self.food = self.ds = self.df = 0
        self.scored = self.hits = self.valid = self.better = self.worse = 0
        self.episodes = set()
        self.events = set()

    def update(self, episode, a, b, h):
        self.n += 1
        self.episodes.add(episode)
        self.changed += a["action"] != b["action"]
        self.instant += b["immediate"]
        self.survival += b["survival"]
        self.food += b["food"]
        self.ds += b["survival"]-a["survival"]
        self.df += b["food"]-a["food"]
        x, y = a[f"y{h}"], b[f"y{h}"]
        if y is not None:
            self.scored += 1
            self.hits += y
            self.later += y and not b["immediate"]
        if x is not None and y is not None:
            self.valid += 1
            self.better += x > y
            self.worse += x < y
            if x != y:
                self.events.add(episode)

    def row(self):
        n, v = self.n, self.valid
        net = self.better-self.worse
        return dict(boards=n, episodes=len(self.episodes), changed=self.changed,
                    change_rate=rate(self.changed, n), immediate=rate(self.instant, n),
                    valid=self.scored, missing=n-self.scored, hits=self.hits,
                    collision=rate(self.hits, self.scored), later=rate(self.later, self.scored),
                    paired=v, better=self.better, worse=self.worse, net=net,
                    better_rate=rate(self.better, v), worse_rate=rate(self.worse, v),
                    net_rate=rate(net, v), event_episodes=len(self.events),
                    survival=rate(self.survival, n), survival_delta=rate(self.ds, n),
                    food=rate(self.food, n), food_delta=rate(self.df, n))


def equal_weight(rows, keys):
    """Summarize one paired effect per training seed. Do not pool episode counts."""
    result = {}
    for key in keys:
        vals = [r[key] for r in rows if r[key] is not None]
        result[key+"_n"] = len(vals)
        result[key] = mean(vals) if vals else None
        result[key+"_sd"] = stdev(vals) if len(vals) > 1 else None
    return result


def strata(t, pt, diff):
    """Fixed and nested thresholds are separate; previous/new refers to sampled indices."""
    part = "previous" if pt["previous"] else "new"
    for threshold in ("fixed", "p5", "p10", "p20", "p30", "p50"):
        if diff > t[threshold]:
            continue
        for source in (part, "combined"):
            yield threshold, source, "all"
            yield threshold, source, t["name"]
        if threshold == "fixed":
            yield threshold, part, str(band(pt["length"]))
            yield threshold, "combined", str(band(pt["length"]))
