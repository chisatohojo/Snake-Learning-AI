"""Descriptive analyses of repeated states, escape and paired single-turn outcomes."""
from array import array
from collections import Counter, defaultdict
from statistics import mean

from .diagnostics import COLLISIONS
from .phase903_eval import target
from .phase905 import gap
from .phase905_stats import Outcome, choices
from .phase906_space import BANDS, LAGS, keys, timed


def average(rows):
    vals = [x for x in rows if x is not None]
    return mean(vals) if vals else None


def reasons(ep):
    rows = ep["rows"]
    last = rows[-1]
    hit = ep["end"] in COLLISIONS
    return dict(collision=hit, wall_hit=ep["end"] == "wall_collision",
                self_hit=ep["end"] == "self_collision", timeout=ep["end"] == "no_food_limit",
                loop=bool(ep["space_first"]), avoidable=hit and last["safe"] > 0,
                forced=hit and not last["safe"],
                lost3=hit and len(rows) >= 4 and all(not r["tail"] for r in rows[-4:]),
                food_trap=hit and not last["safe"] and any(r["event"] == "food" for r in rows[-6:-1]),
                edge_trap=hit and not last["safe"] and last["wall"], split_hit=hit and last["split"],
                lost10=hit and any(r["lost"] for r in rows[-11:]))


def loop_record(ep):
    if not ep["space_first"]:
        return None
    i, period = ep["space_first"]
    rows = ep["rows"][i:i+period]
    cells = sorted({r["body"][0] for r in rows})
    return dict(start=i, period=period, length=rows[0]["length"], duration=ep["steps"]-i,
                until_timeout=ep["steps"]-i if ep["end"] == "no_food_limit" else None,
                area=len(cells), cells=cells, distance=[r["distance"] for r in rows],
                min_distance=min(r["distance"] for r in rows), q=[r["q"] for r in rows],
                actions=[r["action"] for r in rows], alternatives=[r["safe"]-1 for r in rows],
                escape_choice=any(r["safe"] > 1 for r in rows))


def spatial_key(r):
    return r["direction"], tuple(r["body"]), r["apple"]


class Aliases:
    """Group exact O2 values across all models. Count each ambiguous key once per property."""
    fields = ("order", "tail", "release", "mask", "hunger", "area10", "area50")

    def __init__(self):
        self.seen = {}
        self.counts = Counter()
        self.examples = {}

    def visit(self, ep, r):
        o2, _ = keys(r["body"], r["direction"], r["apple"])
        packed = array("H", r["body"]).tobytes()
        here = (ep["condition"], ep["name"], ep["seed"], r["i"])
        if o2 not in self.seen:
            self.seen[o2] = (packed, r["hunger"], r["mask"], here, 0)
            return
        body, hunger, mask, first, flags = self.seen[o2]
        if not flags:
            self.counts["repeated"] += 1
        self.counts["extra"] += 1
        diff = body != packed
        old = array("H", body)
        changes = [diff, old[-1] != r["body"][-1], diff, mask != r["mask"], hunger != r["hunger"]]
        if diff:
            first_area = timed(old, r["direction"], r["apple"], masks=True)
            other_area = timed(r["body"], r["direction"], r["apple"], masks=True)
            changes.extend(first_area[k] != other_area[k] for k in (10, 50))
        flags |= 1
        for j, (key, changed) in enumerate(zip(self.fields, changes)):
            bit = 2 << j
            if changed and not flags & bit:
                self.counts[key] += 1
                flags |= bit
                self.examples.setdefault(key, dict(first=first, other=here, body1=list(old),
                    body2=r["body"], mask1=mask, mask2=r["mask"], direction=r["direction"],
                    apple=r["apple"], hunger1=hunger, hunger2=r["hunger"]))
        self.seen[o2] = (body, hunger, mask, first, flags)

    def summary(self):
        return dict(distinct=len(self.seen), repeated=self.counts["repeated"], extra=self.counts["extra"],
                    **{k:self.counts[k] for k in self.fields})


def artificial():
    """Legal 4x3 Hamiltonian paths with a common head and neck, different movable tails."""
    bodies = [[210, 211, 212, 213, 233, 253, 252, 232, 231, 230, 250, 251],
              [210, 211, 212, 213, 233, 253, 252, 232, 231, 251, 250, 230]]
    from .phase906_space import static
    rows = []
    from .game import SnakeGame, GameConfig, Action, FOOD, EMPTY
    from .phase906_space import cell

    class Example(SnakeGame):
        def _place_food(self):
            index = next(self.schedule)
            assert self.board.flat[index] == EMPTY
            self.board.flat[index] = FOOD

    for b, prefix in zip(bodies, ([0, 0, 2, 0, 2, 0, 2], [2, 0, 1]), strict=True):
        schedule = b[:-3][::-1]+[105]
        Example.schedule = iter(schedule)
        g = Example(GameConfig(), None)
        moves = list(prefix)
        for move in prefix:
            event = g.advance(Action(move))
            if event != "move":
                raise ValueError("Invalid synthetic trajectory")
        for index in schedule[:-1]:
            delta = index-cell(g.snake[0])
            direction = (-20, 1, 20, -1).index(delta)
            move = (0, 1, -1).index((g.direction-direction+1) % 4-1)
            moves.append(move)
            event = g.advance(Action(move))
            if event != "food":
                raise ValueError("Invalid synthetic trajectory")
        assert [cell(p) for p in g.snake] == b and g.direction == 3
        for x, y in zip(b, b[1:]):
            assert abs(x//20-y//20)+abs(x%20-y%20) == 1
        assert len(set(b)) == len(b)
        rows.append(dict(body=b, direction=3, apple=105, release=list(range(len(b), 0, -1)),
                         moves=moves, schedule=schedule,
                         **static(b, 3, 105), **timed(b, 3, 105)))
    return rows


def widest(pt):
    """Use no future food positions. Resolve equal free counts by Q, then action ID."""
    candidates = [b for b in pt["branches"] if b["post"] is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda b: (b["post"]["free"], pt["q"][b["action"]], -b["action"]))


class Results:
    def __init__(self):
        self.samples = defaultdict(Counter)
        self.ad = defaultdict(Outcome)
        self.cf = defaultdict(Outcome)
        self.post = defaultdict(Counter)
        self.events = []
        self.timeline = []
        self.loops = []
        self.deltas = []
        self.aliases = Aliases()
        self.forks = Counter()
        self.cover = Counter()
        self.diagnostics = defaultdict(Counter)

    def track(self, ep, write):
        key = ep["condition"]
        meta = dict(condition=key, trial=ep["name"], seed=ep["seed"])
        rows = ep["rows"]
        self.events.append(dict(**meta, score=ep["score"], steps=len(rows), end=ep["end"],
                                length=rows[-1]["length"], **reasons(ep),
                                **{k:ep[k+"_revisits"] for k in ("o2", "space", "full")}))
        loop = loop_record(ep)
        if loop:
            self.loops.append(dict(**meta, **loop))
        for i, r in enumerate(rows):
            self.aliases.visit(ep, r)
            lag = r["lag"]
            h = target(len(rows)-i, ep["end"], 50)
            rec = dict(**meta, **{k:v for k,v in r.items() if k not in ("body", "rng")}, y50=h)
            if i == len(rows)-1 and ep["end"] == "no_food_limit" and ep["space_first"]:
                # The game did advance on the truncating move. Use its exact periodic successor.
                rec["delta_free"] = rows[len(rows)-ep["space_first"][1]]["free"]-r["free"]
            write(rec)
            if lag in LAGS:
                self.timeline.append(rec)
            values = dict(n=1, free=r["free"], ratio=r["ratio"], split=r["split"], safe=r["safe"],
                          no_exit=r["safe"] == 0, single=r["single"], food=r["food"], tail=r["tail"],
                          lost=r["lost"], trapped=not r["tail"], components=r["components"],
                          reach10=r["reach10"], reach50=r["reach50"], tail10=r["tail10"],
                          tail50=r["tail50"], food10=r["food10"], food50=r["food50"],
                          valid=h is not None, alive=h == 0)
            groups = [("length", r["band"]), ("length", "all"),
                      ("tail", f"{r['band']}-{int(r['tail'])}"), ("tail", int(r["tail"]))]
            if not r["tail"]:
                groups.append(("lost", r["band"]))
            if lag is None or lag > 50:
                groups.append(("normal", (ep["name"], r["length"])))
            if r["event"] == "food" and i+1 < len(rows):
                after = rows[i+1]
                self.deltas.append(dict(**meta, i=i, length=r["length"], band=r["band"],
                                        before=not r["tail"], after=not after["tail"],
                                        loss=after["lost"], forced=not after["safe"],
                                        safe_before=r["safe"], safe_after=after["safe"],
                                        hit10=target(len(rows)-i-1, ep["end"], 10)))
            for group in groups:
                self.samples[(key, *group)].update(values)

    def actions(self, ep, write):
        for pt in ep["points"]:
            i = pt["steps"]
            meta = dict(condition=ep["condition"], trial=ep["name"], seed=ep["seed"], i=i,
                        length=pt["length"], tags="|".join(pt["tags"]), source=pt["source"])
            a = pt["branches"][pt["raw"]]
            b = widest(pt)
            self.forks[pt["source"]] += 3
            for r in pt["branches"]:
                post = r["post"]
                write(dict(**meta, action=r["action"], actual=r is a, widest=r is b, q=pt["q"][r["action"]],
                           free=post["free"] if post else None, tail=post["tail"] if post else None,
                           safe=post["safe"] if post else None, **{k:r[k] for k in
                                ("immediate", "y10", "y50", "food", "survival", "end")}))
            tags = pt["tags"] + (["last"] if "impact" in pt["tags"] and a["immediate"] else [])
            for tag in tags:
                self.forks[ep["condition"], tag] += 1
                counts = self.diagnostics[ep["condition"], tag]
                candidates = [alt for alt in pt["branches"] if alt is not a and alt["post"]]
                counts.update(n=1, alternatives=bool(candidates),
                              tail_alternative=any(alt["post"]["tail"] for alt in candidates),
                              space_alternative=any(alt["post"]["free"] > a["post"]["free"]
                                                    for alt in candidates if a["post"]),
                              food_alternative=any(alt["food"] > a["food"] for alt in candidates),
                              hit10=a["y10"] == 1, hit50=a["y50"] == 1,
                              avoid10=a["y10"] == 1 and any(alt["y10"] == 0 for alt in candidates),
                              avoid50=a["y50"] == 1 and any(alt["y50"] == 0 for alt in candidates))
                if b is None:
                    continue
                pools = ["possible"]
                if a["post"]:
                    pools.append("both_safe")
                    if a is not b:
                        pools.append("wider")
                for pool in pools:
                    for mode, branch in (("Q", a), ("area", b)):
                        post = branch["post"]
                        counts = self.post[ep["condition"], tag, pool, mode]
                        counts.update(n=1, valid=int(post is not None), food=branch["food"],
                                      survival=branch["survival"], immediate=branch["immediate"])
                        if post:
                            counts.update(free=post["free"], tail=post["tail"], safe=post["safe"])
                        for h in (10, 50):
                            y = branch[f"y{h}"]
                            counts[f"n{h}"] += y is not None
                            counts[f"hits{h}"] += y == 1
                    for h in (10, 50):
                        self.cf[ep["condition"], tag, pool, h].update((ep["name"], ep["seed"]), a, b, h)

    def audit(self, ep, saved, threshold):
        seen = set()
        start = ep["space_first"][0] if ep["space_first"] else len(ep["rows"])
        end = {10:0, 50:0}
        for pt in saved["points"]:
            if gap(pt["q"]) > threshold:
                continue
            i = pt["steps"]
            state = spatial_key(ep["rows"][i])
            pick = choices(pt, "three")
            a, d = (pt["branches"][pick[m]] for m in "AD")
            source = "previous" if pt["previous"] else "new"
            if source == "new":
                for h in (10, 50):
                    right = min(i+h, ep["steps"])
                    self.cover[h, "steps"] += right-i
                    self.cover[h, "distinct"] += max(0, right-max(end[h], i))
                    self.cover[h, "overlap"] += i < end[h]
                    end[h] = right
            for cohort in (source, "combined"):
                unique = (cohort, state) not in seen
                seen.add((cohort, state))
                filters = dict(all=True, unique=unique, before_cycle=i < start,
                               no_timeout=ep["end"] != "no_food_limit")
                for h in (10, 50):
                    for group, use in filters.items():
                        if use:
                            for label in ("all", ep["name"]):
                                self.ad[cohort, group, label, h, ep["name"], ep["seed"]].update(
                                    ep["seed"], a, d, h)
