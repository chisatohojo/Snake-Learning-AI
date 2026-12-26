"""Observe M0 student trajectories; only observed prefixes go to B2."""
from collections import Counter
from statistics import mean
from time import perf_counter
import numpy as np

from .phase128 import ROOT,PUBLIC
from .phase113 import guarded,read,save
from .phase121_label import GROUPS,OUTCOME,annotate,masks,replay
from .phase125_sample import select
from .phase127_data import BANDS,band,npz
from .phase123_data import inputs

ALL = ("U0","U1","U2","U3")
TRIALS = [m+"-"+l for l in "ABCDE" for m in ALL[1:]]
FLAGS = "ABCDEFGHIJ"


def table(name,data):
    from .comparison import write_table
    from .phase103 import replace_result
    PUBLIC.mkdir(parents=True,exist_ok=True)
    write_table(ROOT/name,data)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext),PUBLIC/(name+ext))


def rows(name):
    return read(PUBLIC/(name+".json"))


def mixed(legal,tails):
    assert not tails & ~legal
    return legal.bit_count()>=2 and 0<tails!=legal


def flag_sites(row):
    """A-J indexed by zero-based decision. G requires a teacher answer later."""
    n = len(row["actions"])
    flags = np.zeros((n,10),bool)
    multi = np.zeros(n,bool)
    held = True
    count = 0
    seen = set()
    cycle = None
    for i,b,d,f,h,free,a in replay(row):
        legal,paths = masks(b,d,f,free)
        active = mixed(legal,paths)
        alive = bool(legal & (1<<a))
        after = bool(paths & (1<<a))
        multi[i] = legal.bit_count()>=2
        flags[i,0] = active
        flags[i,1] = active and alive and not after
        flags[i,2] = active and after
        flags[i,5] = active and (b[0]%20 in (0,19) or b[0]//20 in (0,19))
        flags[i,7] = not alive and bool(legal)
        if held and alive and not after and len(b)<399:
            flags[i,3+int(count>0)] = True
            count += 1
        if alive:
            held = after
        if row["end_reason"]=="no_food_limit":
            if not h:
                seen = {}
                cycle = None
            if (b,d) in seen and cycle is None:
                cycle = seen[b,d]
            seen[b,d] = i
    if not legal:
        flags[max(0,n-31):n-1,8] = multi[max(0,n-31):n-1]
    if cycle is not None:
        flags[max(cycle-30,0):cycle,9] = True
    return flags


def decision_indices(row,flags,method):
    chosen,_ = select(row)
    if method=="U3":
        candidates = [int(i) for i in np.flatnonzero(flags[:,0]) if i not in chosen]
        rng = np.random.default_rng([128,row["seed"]])
        rng.shuffle(candidates)
        ordinary = [i for i,k in chosen.items() if k==GROUPS[5]]
        for dst,src in zip(reversed(ordinary),candidates):
            del chosen[dst]
            chosen[src] = GROUPS[4]
    elif method=="L1":
        for i,v in enumerate(flags):
            if v[0] or v[3] or v[4]:
                chosen.setdefault(i,GROUPS[4])
    if method!="L1":
        assert len(chosen)==min(len(row["actions"]),32)
    return chosen


def label(row,method):
    flags = flag_sites(row)
    chosen = decision_indices(row,flags,method)
    rr,bb,_ = annotate(row,selection=(chosen,{}))
    ix = rr["step"]-1
    values = flags[ix].copy()
    confident = np.frombuffer(row["confidence"].encode("ascii"),dtype=np.uint8)==49
    values[:,6] = confident[ix] & (rr["agree"]==0)
    assert np.array_equal(values[:,0],(rr["tails"]!=0)&(rr["tails"]!=rr["legal"]))
    return rr,bb,values,flags.sum(0)


def archive(key,root=ROOT):
    return root/"collections"/key


def load_flags(keys,root=ROOT):
    parts = []
    for key in keys:
        with np.load(archive(key,root)/"labels.npz") as d:
            parts.append(d["flags"][d["rows"]["outcome"]==0])
    return np.concatenate(parts)


def collect(p,key,net,seeds,*,root=ROOT,stage="aggregation"):
    from .phase127_run import Policy,roll,bc,digest
    from .phase125_run import validate_archive
    name = key[:2]
    folder = archive(key,root)
    folder.mkdir(parents=True,exist_ok=True)
    identity = bc.weights_id(net)
    save(folder/"seeds.json",seeds,lock=True)
    file = folder/"stats.json"
    if file.exists():
        result = read(file)
        assert result["identity"]==identity
        validate_archive(folder,result)
        return result
    policy = Policy(net)
    def invoke(active):
        z = policy(active)
        high = 1/np.exp(z-z.max(axis=1,keepdims=True)).sum(axis=1)>=.90
        for game,c in zip(active,high,strict=True):
            if not game.actions:
                game.confidence = []
                fn = game.result
                game.result = lambda g=game,fn=fn: dict(fn(),confidence="".join(g.confidence))
            game.confidence.append("1" if c else "0")
        return z
    shared = name=="U3" and key.endswith("-1")
    dest = archive("U2"+key[2:],root) if shared else folder
    p.stage(stage,detail=f"{key} M0 自己生成",evaluated=0,total_evaluations=len(seeds))
    games = []
    elapsed = 0.
    for j in range(0,len(seeds),100):
        guarded(p,0)
        block = dest/f"block-{j}.json"
        if not block.exists():
            assert not shared
            result = roll(invoke,seeds[j:j+100],"M0",p,key,measure=False)
            save(block,dict(**result,identity=identity))
        result = read(block)
        assert result["identity"]==identity
        games.extend(result["rows"])
        elapsed += result["seconds"]
        p.update(evaluated=len(games),remaining_s=elapsed*(len(seeds)-len(games))/len(games))
    assert [x["seed"] for x in games]==seeds
    save(folder/"roll.json",dict(rows=games,seconds=elapsed,identity=identity),lock=True)
    del policy
    p.stage(stage,detail=f"{key} B2 教師問い合わせ",evaluated=0,total_evaluations=len(games))
    rr,bb,flags = [],[],[]
    natural = np.zeros(10,np.int64)
    count = valid = 0
    start = perf_counter()
    for i,row in enumerate(games,1):
        y,b,fg,n = label(row,name)
        rr.append(y)
        bb.append(b)
        flags.append(fg)
        natural += n
        valid += int((y["outcome"]==0).sum())
        count += len(y)
        if not i%16 or i==len(games):
            guarded(p,0)
            seconds = perf_counter()-start
            p.update(evaluated=i,detail=f"{key} B2 {i}局 問合{count} 採用{valid} 混在{natural[0]}",
                     queries=count,accepted=valid,speed=count/seconds,remaining_s=seconds*(len(games)-i)/i)
    y,b,fg = map(np.concatenate,(rr,bb,flags))
    npz(folder/"labels.npz",rows=y,body=b,flags=fg)
    ok = y["outcome"]==0
    preserves = (y["tails"]&(1<<y["act"]))!=0
    assert y["ate"][ok].all() and not (y["kind"][ok]==4).any()
    stats = dict(key=key,identity=identity,episodes=len(games),steps=sum(x["steps"] for x in games),
        score=mean(x["food_eaten"] for x in games),rollout_s=elapsed,shared=shared,label_s=seconds,
        queries=len(y),ate=int(y["ate"].sum()),pruned=int(y["limit"].sum()),
        unique=len(set(inputs(y,b))),distinct=len(set(inputs(y[ok],b[np.repeat(ok,y["length"])]))),
        disagreement=int((y["agree"][ok]==0).sum()),kept=int(preserves[ok].sum()),
        mixed_kept=int((ok&fg[:,0]&preserves).sum()),labels=digest(y),bodies=digest(b),flags=digest(fg),
        **{k:int((y["outcome"]==i).sum()) for i,k in enumerate(OUTCOME)},
        **{"all_"+k:int(natural[i]) if k!="G" else None for i,k in enumerate(FLAGS)},
        **{"query_"+k:int(fg[:,i].sum()) for i,k in enumerate(FLAGS)},
        **{"valid_"+k:int(fg[ok,i].sum()) for i,k in enumerate(FLAGS)})
    validate_archive(folder,stats)
    save(file,stats)
    print(key,count,valid,stats["valid_A"],round(seconds,1),flush=True)
    return stats
