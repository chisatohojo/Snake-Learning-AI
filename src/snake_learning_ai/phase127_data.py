"""Replay J2 exactly. Outcome flags never enter the teacher or the CNN."""
from bisect import bisect_right
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from struct import pack
from time import perf_counter

import numpy as np

from .phase127 import ROOT,PUBLIC,NEW
from .phase113 import read,save,guarded
from .phase121_label import replay,masks,annotate,OUTCOME
from .game import SnakeGame,GameConfig

PREV = Path("outputs/phase12_6")
J2 = Path("outputs/phase12_5/collections")
BANDS = (3,30,40,50,60,70,80,100,120)
LAGS = (2,3,4,6,7,8,9,15,20,30)
FIRST,REPEAT,TRAP = 1,2,4
KEYS = [f"J2-{l}-{r}" for l in "ABCDE" for r in range(1,4)]
METHODS = ("T1","T2","T3")
ALL = ("T0",*METHODS)
TRIALS = [m+"-"+l for l in "ABCDE" for m in METHODS]
RESERVE = 8
LIMIT = 6144


def table(name,data):
    from .comparison import write_table
    from .phase103 import replace_result
    PUBLIC.mkdir(parents=True,exist_ok=True)
    write_table(ROOT/name,data)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext),PUBLIC/(name+ext))


def rows(name):
    return read(PUBLIC/(name+".json"))


def key_of(b,d,f,h):
    return pack("<"+"H"*(len(b)+3),d,f,h,*b)


def band(n):
    return BANDS[bisect_right(BANDS,n)-1]


def source(key):
    assert key in KEYS
    folder = J2/key
    games = read(folder/"roll.json")["rows"]
    assert [x["seed"] for x in games]==read(folder/"seeds.json") and len(games)==1024
    assert all(0<=x["seed"]<1000000 for x in games)
    return games


def baseline():
    folder = Path("docs/phase12_6-results")
    results = []
    for s in ("fixed","new"):
        for metric in ("steps","trapped","repeat"):
            v = [x for x in read(folder/"bands.json") if
                 (x["split"],x["method"],x["mode"])==(s,"L1","M0")]
            n = sum(x[metric] for x in v)
            high = sum(x[metric] for x in v if x["band"]>=60)
            results.append(dict(split=s,metric=metric,total=n,high=high,fraction=high/n))
    v = [x for x in read(folder/"length_mix.json") if x["name"].startswith("L1")]
    high = sum(x["n"] for x in v if x["band"]>=60)
    n = sum(x["n"] for x in v)
    results.append(dict(split="training",metric="draws",total=n,high=high,fraction=high/n))
    table("baseline",results)


def analyze_game(row,asked,counters,distinct):
    g = SnakeGame(GameConfig(),np.random.default_rng(row["seed"]))
    site = []
    losses = []
    held = True
    seen = {}
    cycle = None
    for i,b,d,f,h,free,a in replay(row):
        assert not g.end_reason and g.direction==d and h==g.steps_without_food
        assert tuple(y*20+x for x,y in g.snake)==b and g.board.flat[f]==3
        g.advance(a)
        legal,paths = masks(b,d,f,free)
        n = len(b)
        v = counters[band(n)]
        v["steps"] += 1
        v["queries"] += i in asked
        v["mixed"] += bool(paths and paths!=legal)
        if n>=60:
            sig = key_of(b,d,f,h)
            distinct.add(sig)
        if row["end_reason"]=="no_food_limit":
            if not h:
                seen.clear()
                cycle = None
            if cycle is None and (b,d) in seen:
                cycle = seen[b,d]
            seen[b,d] = i
        if legal & (1<<a):
            ok = bool(paths & (1<<a))
            if held and not ok:
                v["repeat" if losses else "first"] += 1
                v["alternative"] += bool(paths)
                losses.append(i)
            held = ok
        else:
            assert i+1==row["steps"]
            v["trapped"] += not legal
            v["wall_trap"] += not legal and (b[0]%20 in (0,19) or b[0]//20 in (0,19))
        site.append([n,legal,paths,int(i in asked),0])
    assert all(row[k]==v for k,v in g.info().items())
    events = [(j,FIRST if k==0 else REPEAT) for k,j in enumerate(losses)]
    if not site[-1][1]:
        events.append((i,TRAP))
        for j in range(max(i-30,0),i):
            counters[band(site[j][0])]["before_trap"] += 1
    if cycle is not None:
        counters[band(site[cycle][0])]["loops"] += 1
        for j in range(max(cycle-30,0),cycle):
            counters[band(site[j][0])]["before_loop"] += 1
    for j,flag in events:
        for lag in LAGS:
            if j>=lag:
                site[j-lag][4] |= flag
    return np.asarray(site,dtype=np.uint16)


def npz(path,**values):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp,**values)
    tmp.replace(path)


def survey(p):
    p.stage("aggregation",detail="J2 全行動と退路を照合",evaluated=0,total_evaluations=15360)
    baseline()
    assert read(ROOT/"preflight.json")["matches"]==[]
    totals,levels = [],[]
    start = perf_counter()
    measured = 0
    for k,key in enumerate(KEYS):
        target = ROOT/"survey"/key
        if not (target/"summary.json").exists():
            guarded(p,512)
            games = source(key)
            asked = defaultdict(set)
            with np.load(J2/key/"labels.npz") as data:
                q = data["rows"]
                for x in q:
                    asked[int(x["seed"])].add(int(x["step"])-1)
            counters = defaultdict(Counter)
            distinct = set()
            parts = []
            for j,row in enumerate(games,1):
                parts.append(analyze_game(row,asked[row["seed"]],counters,distinct))
                measured += 1
                if j%32==0:
                    guarded(p,0)
                    n = k*1024+j
                    speed = measured/(perf_counter()-start)
                    p.update(detail=key+" 全行動復元・退路判定",evaluated=n,speed=speed,remaining_s=(15360-n)/speed)
            site = np.concatenate(parts)
            assert int(site[:,3].sum())==len(q)
            stats = dict(key=key,episodes=len(parts),steps=len(site),queried=len(q),valid=int((q["outcome"]==0).sum()),
                         high=int((site[:,0]>=60).sum()),unique_high=len(distinct),
                         focus=int(((site[:,4]>0)&(site[:,3]==0)&(site[:,0]>=60)).sum()),
                         roll=sha256((J2/key/"roll.json").read_bytes()).hexdigest())
            npz(target/"sites.npz",site=site,offset=np.cumsum([0]+list(map(len,parts))))
            bands = [dict(key=key,band=b,**{field:int(counters[b][field]) for field in
                    "steps queries mixed first repeat alternative trapped wall_trap before_trap loops before_loop".split()})
                    for b in BANDS]
            save(target/"summary.json",dict(record=stats,bands=bands))
            print(stats,flush=True)
            del distinct,site,parts
        row = read(target/"summary.json")
        totals.append(row["record"])
        levels.extend(row["bands"])
    assert sum(x["queried"] for x in totals)==490988 and sum(x["valid"] for x in totals)==446072
    table("trajectories",totals)
    table("exposure",levels)


def prepare(p,stage):
    if stage=="survey":
        survey(p)
    else:
        from .phase127_collect import collect
        collect(p)


def count_decisions(row):
    """Times in events are 1-based actions. A collision never creates a loss."""
    from .phase113_search import NEXT,TURNS
    kept = True
    events = []
    visits = defaultdict(Counter)
    seen = {}
    period = None
    hit = row["end_reason"].endswith("collision")
    for i,b,d,f,h,free,a in replay(row):
        step = i+1
        if row["end_reason"]=="no_food_limit":
            if not h:
                seen.clear()
                period = None
            if (b,d) in seen and period is None:
                period = i-seen[b,d]
            seen[b,d] = i
        legal,paths = masks(b,d,f,free)
        can = legal.bit_count()>=2 and bool(paths) and paths!=legal
        ok = bool(paths & (1<<a))
        alive = bool(legal & (1<<a))
        eating = NEXT[b[0]][(d+TURNS[a])%4]==f
        won = eating and len(b)==399
        v = visits[BANDS[bisect_right(BANDS,len(b))-1]]
        v["steps"] += 1
        v["held"] += kept
        v["opportunities"] += kept and can
        v["meals"] += eating
        v["collisions"] += not alive
        v["trapped"] += not legal
        v["avoidable"] += not alive and bool(legal)
        v["maintainable"] += kept and bool(paths)
        v["safe_options"] += bool(legal)
        v["available"] += bool(paths)
        v["kept"] += ok
        v["mixed"] += can
        v["mixed_keep"] += can and ok
        if alive and not won:
            if kept and not ok:
                event = dict(step=step,length=len(b),loss_no=len(events)+1,action=a,
                             hunger=h,eating=int(eating),alternative=int(can),recovery=None,
                             hit_in=row["steps"]-step if hit else None)
                events.append(event)
            if not kept and ok:
                events[-1]["recovery"] = step
            kept = ok
    if "losses" in row:
        assert [e["step"] for e in events]==row["losses"]
    for e in events:
        v = visits[BANDS[bisect_right(BANDS,e["length"])-1]]
        v["loss"] += 1
        v["repeat"] += e["loss_no"]>1
        v["preventable"] += e["alternative"]
        v["ate_loss"] += e["eating"]
        v["recovered"] += e["recovery"] is not None
        v["relost"] += e["loss_no"]<len(events)
        for w in (10,30,50):
            v[f"observed{w}"] += hit or row["won"] or row["steps"]-e["step"]>=w
            v[f"hit{w}"] += hit and e["hit_in"]<=w
    for v in visits.values():
        v["episodes"] = 1
        v["loops"] = 0
    visits[band(len(b))]["loops"] = int(period is not None)
    return events,dict(visits),period
