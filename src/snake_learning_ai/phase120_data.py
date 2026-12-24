"""Compact B2 demonstration archive. Old B2 trajectories are only audited."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from .game import GameConfig, SnakeGame
from .phase113 import play, folder, read, save, guarded, SPLITS
from .phase113_search import START, moves, spatial, spaces, BITS
from .progress import Progress

ROOT = Path("outputs/phase12_0")
PUBLIC = Path("docs/phase12_0-results")
TRAIN = range(810000, 810256)
VALID = range(820000, 820032)
DEV = range(1000000, 1000050)
FIXED = SPLITS["fixed"]
NEW = range(2400000, 2400100)
SEEDS = [1729, 2718, 3141]
BANDS = [3, 30, 50, 100, 150, 200, 250, 300, 350, 390, 397, 400]
PLANS = ["P0", "beam", "exact3", "exact2"]
FIELDS = np.dtype([(k, "u2") for k in "head food length hunger tail start offset".split()] +
                  [(k, "u1") for k in "face act legal p0 diff plan ate".split()] +
                  [("key", "i8")])


def table(name, rows):
    from .comparison import write_table
    from .phase103 import replace_result
    PUBLIC.mkdir(exist_ok=True, parents=True)
    write_table(ROOT/name, rows)
    for ext in (".csv", ".json"):
        replace_result(ROOT/(name+ext), PUBLIC/(name+ext))


def path(seed):
    if seed not in TRAIN and seed not in VALID:
        raise ValueError("Only demonstration seeds can be stored")
    return ROOT/"demo"/f"{seed}.npz"


def p0(body, d, food, free, repeat):
    legal = 0
    best = (3, 65535, 0)
    for a, x, _, left, eat in moves(body, d, free, food):
        legal |= 1 << a
        distance, tail = spatial(x, body[-1 if eat else -2], left, food)
        forced = eat and (len(body) == 399 or repeat)
        best = min(best, (-1 if forced else 0 if tail else 1, distance if tail else 65535, a))
    return best[2], legal


def reconstruct(row):
    g = SnakeGame(GameConfig(), np.random.default_rng(row["seed"]))
    body = START
    free = spaces(body)
    seen = set()
    segments = {e["start"]: PLANS.index(e["kind"]) for e in row["logs"]
                if e["status"] in ("found", "solved", "guaranteed")}
    values = np.empty(row["steps"], FIELDS)
    for i, char in enumerate(row["actions"]):
        h, d = g.steps_without_food, g.direction
        food = row["apples"][len(body)-3]
        if not h:
            seen.clear()
            if i in segments or not i or plan != 3:
                start, plan = i, segments.get(i, 0)
            assert g.board.argmax() == food
        move, legal = p0(body, d, food, free, body in seen)
        seen.add(body)
        a = int(char)
        event = g.advance(a)
        ate = event == "food"
        values[i] = (body[0], food, len(body), h, body[-1], start, i-start,
                     d, a, legal, move, move != a, plan, ate, hash((body, d, food)))
        if event in ("move", "food"):
            x, y = g.snake[0]
            head = y*20+x
            if not ate:
                free |= BITS[body[-1]]
                body = body[:-1]
            free &= ~BITS[head]
            body = (head,) + body
    assert all(row[k] == v for k, v in g.info().items())
    return values


def verify(rows):
    # Independent sliding-window decoding of all ordered coordinates after loading.
    heads = np.r_[np.zeros(400, dtype="u2"), 208, 209, rows["head"]]
    for i, (length, food, face, expected) in enumerate(zip(
            rows["length"].tolist(), rows["food"].tolist(), rows["face"].tolist(), rows["key"].tolist())):
        b = tuple(heads[402+i:402+i-length:-1].tolist())
        assert hash((b, face, food)) == expected and b[-1] == rows["tail"][i]


def job(seed):
    demo = seed in TRAIN or seed in VALID
    begin = perf_counter()
    if demo and path(seed).exists():
        with np.load(path(seed)) as f:
            rows, reason = f["rows"], str(f["reason"])
    else:
        if demo:
            row = play("B2", seed)
        else:
            split = next(k for k, seeds in SPLITS.items() if seed in seeds)
            row = read(folder(split, "B2", seed))
        rows, reason = reconstruct(row), row["end_reason"]
        if demo:
            dst = path(seed)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, rows=rows, reason=reason)
            with np.load(tmp) as f:
                assert np.array_equal(f["rows"], rows)
            tmp.replace(dst)
    if demo:
        verify(rows)
    a = rows["act"]
    diff = rows["diff"] == 1
    return dict(seed=seed, steps=len(a), straight=int(sum(a == 0)), left=int(sum(a == 1)),
                right=int(sum(a == 2)), diff=int(diff.sum()),
                long_diff=int((diff & (rows["length"] >= 350)).sum()),
                multi=int(np.isin(rows["legal"], [3, 5, 6, 7]).sum()),
                end=reason, score=int(rows["ate"].sum()), seconds=perf_counter()-begin)


def dataset(seeds):
    if seeds not in (TRAIN, VALID):
        raise ValueError("Only the two locked demo partitions are readable")
    rows = []
    for seed in seeds:
        with np.load(path(seed)) as f:
            rows.append(f["rows"])
    return np.concatenate(rows), np.cumsum([0]+[len(r) for r in rows])


def duplicates(rows, offsets):
    # Hashes are only an index. Compare full ordered coordinates before counting.
    keys = rows["key"].copy()
    ids = np.argsort(keys)
    idx = np.flatnonzero(np.diff(keys[ids]) == 0)
    hist = np.r_[np.zeros(400, dtype="u2"), rows["head"]]
    spatial_seen, inputs = {}, {}
    space = exact = conflicts = changed_plan = 0
    for i in np.unique(ids[np.union1d(idx, idx+1)]):
        r = rows[i]
        lo = offsets[np.searchsorted(offsets, i, side="right")-1]
        body = hist[400+i:400+max(lo, i-int(r["length"])+1)-1:-1].tolist()
        b = tuple((body + [209, 208])[:r["length"]])
        key = (b, int(r["face"]), int(r["food"]))
        assert hash(key) == r["key"]
        space += key in spatial_seen
        spatial_seen[key] = True
        state = key + (int(r["hunger"]),)
        if state in inputs:
            exact += 1
            prev = rows[inputs[state]]
            conflicts += int(prev["act"] != r["act"])
            changed_plan += int(prev["plan"] != r["plan"] or prev["offset"] != r["offset"])
        else:
            inputs[state] = i
    return dict(repeated_spatial=space, repeated_input=exact, different_action=conflicts,
                changed_plan=changed_plan)


def generate():
    (ROOT/"demo").mkdir(exist_ok=True, parents=True)
    totals = []
    bands = []
    with Progress(ROOT, "12.0", resume=True) as p:
        for group, seeds in [("audit", tuple(s for v in SPLITS.values() for s in v)),
                             ("teacher", TRAIN), ("validation", VALID)]:
            p.stage("aggregation", detail=f"B2 {group} 教師軌跡・P0照合", total_evaluations=len(seeds),
                    evaluated=0, method="B2", unit="局")
            guarded(p, 2048)
            start = perf_counter()
            results = []
            with ProcessPoolExecutor(5) as pool:
                for r in pool.map(job, seeds):
                    guarded(p)
                    results.append(r)
                    n = len(results)
                    dt = perf_counter()-start
                    p.update(evaluated=n, speed=sum(t["steps"] for t in results)/dt,
                             remaining_s=dt*(len(seeds)-n)/n,
                             detail=f"B2 {group} {n}/{len(seeds)}局")
            table(group, results)
            total = dict(group=group, n=n, wins=sum(t["score"]==397 for t in results),
                         episodes_diff=sum(t["diff"]>0 for t in results),
                         **{k:sum(r[k] for r in results) for k in
                            ("steps", "straight", "left", "right", "diff", "long_diff", "multi")})
            total.update(bytes=None, repeated_spatial=None, repeated_input=None,
                         different_action=None, changed_plan=None)
            if group != "audit":
                p.update(detail=f"{group} 身体順序・入力の重複を検査")
                rows, offsets = dataset(seeds)
                total.update(bytes=sum(path(s).stat().st_size for s in seeds), **duplicates(rows, offsets))
                for low, high in zip(BANDS, BANDS[1:]):
                    part = rows[(rows["length"]>=low) & (rows["length"]<high)]
                    bands.append(dict(group=group, low=low, high=high-1, count=len(part),
                                      diff=int(part["diff"].sum())))
                del rows
            totals.append(total)
            print(total, flush=True)
        table("distribution", totals)
        table("lengths", bands)


if __name__ == "__main__":
    generate()
