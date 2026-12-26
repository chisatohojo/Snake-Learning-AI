"""Source-local novelty. Include hunger and body order in the equality key."""
from collections import Counter
from struct import pack
from bisect import bisect_right
from time import perf_counter
import numpy as np

from .phase1210_mix import (ROOT,BANDS,guarded,collection,bc,LABELS,read,archive,
                             train,table,segments,OFFSET)
from .phase123_data import inputs,assemble
from .phase120_data import duplicates
from .phase121_label import replay,masks,query,KINDS,OUTCOME
from .phase126_mix import old
from .phase128 import ROOT as PREVIOUS


def encode(body,d,f,h):
    return pack("<BHH"+"H"*len(body),d,f,h,*body)


def similar(state,legal,tails):
    b,d,f,h = state
    x,y = b[0]%20,b[0]//20
    occupied = set(b)
    code = 0
    for i in range(y-2,y+3):
        for j in range(x-2,x+3):
            n = 20*i+j
            v = 3 if not (0<=i<20 and 0<=j<20) else 2 if n==f else int(n in occupied)
            code = 4*code+v
    return pack("<QBBBB",code,d,int(legal),int(tails),bisect_right(BANDS,len(b)))


def lookup(states,original,offsets,order,keys):
    """Shortlist by hash and check complete inputs, including initial tail cells."""
    probes = np.fromiter((hash(x[:3]) for x in states),np.int64)
    lo = np.searchsorted(keys,probes)
    hi = np.searchsorted(keys,probes,side="right")
    hits = set()
    for j in np.flatnonzero(hi>lo):
        for i in order[lo[j]:hi[j]]:
            start = offsets[np.searchsorted(offsets,i,side="right")-1]
            r = original[i]
            length = int(r["length"])
            b = tuple((original["head"][max(start,i-length+1):i+1][::-1].tolist()+[209,208])[:length])
            if states[j]==(b,int(r["face"]),int(r["food"]),int(r["hunger"])):
                hits.add(encode(*states[j]))
                break
    return hits


def verify_prefix(row,y):
    seen = set()
    for i,b,d,f,h,free,a in replay(row):
        if not h:
            seen.clear()
        if i+1==y["step"]:
            actions,k,x = query(b,d,f,h,seen)
            assert actions[0]==y["act"] and a==y["student"] and KINDS[y["kind"]]==k
            assert OUTCOME[y["outcome"]]==x["outcome"] and x["tails"]==y["tails"]
            return
        seen.add(b)
    raise AssertionError("missing query")


def episodes(folder,y):
    counts = Counter()
    games = read(folder/"roll.json")["rows"]
    chosen = {x["seed"]:x for x in y[::1024]}
    for g in games:
        if g["seed"] in chosen:
            verify_prefix(g,chosen[g["seed"]])
        if g["end_reason"].endswith("collision"):
            for t in replay(g):
                pass
            i,b,d,f,h,free,a = t
            if not masks(b,d,f,free)[0]:
                counts["trapped"] += 1
                counts["wall"] += b[0]%20 in (0,19) or b[0]//20 in (0,19)
        elif g["end_reason"]=="no_food_limit":
            seen = set()
            for _,b,d,f,h,_,_ in replay(g):
                if not h:
                    seen.clear()
                if (b,d) in seen:
                    counts["cycle"] += 1
                    break
                seen.add((b,d))
    return dict(episodes=len(games),all_blocked=counts["trapped"],wall_trap=counts["wall"],
                cycle=counts["cycle"],prefix_queries=len(chosen))


def usage(name):
    parts = list(segments(name,3))
    start = OFFSET+sum(len(y) for _,(y,b) in parts[:2])
    use = np.zeros(len(parts[-1][1][0]),np.int32)
    for r in (1,2,3):
        with np.load(ROOT/"draws"/f"{name}-{r}.npz") as file:
            x = file["idx"][:,252:].ravel()-start
        assert x.min()>=0
        use += np.bincount(x,minlength=len(use))
    assert use.sum()==49152
    return use


def novelty(p):
    p.stage("aggregation",detail="既存教師入力の完全一致検査",evaluated=0,total_evaluations=60)
    guarded(p,1024)
    raw,off = bc.dataset(bc.TRAIN)
    order = np.argsort(raw["key"])
    keys = raw["key"][order]
    info = duplicates(raw,off)
    legacy = {encode(*x) for x in inputs(*assemble())}
    table("base_inputs",[dict(b2=len(raw),unique=len(raw)-info["repeated_input"],
                               offline_unique=len(legacy),**info)])
    out,details = [],[]
    start = perf_counter()
    for l in LABELS:
        prior,patterns = legacy.copy(),set()
        for m in ("J2","U2","W2","W3"):
            name = m+"-"+l
            earlier = set()
            cursor = 0
            used = usage(name) if m.startswith("W") else None
            for r in (1,2,3):
                guarded(p)
                key = collection(name,r) if m.startswith("W") else f"{name}-{r}"
                root = {"J2":old.ROOT,"U2":PREVIOUS}.get(m,ROOT)
                folder = archive(key,root)
                y,b = train.extra([key],root)
                states = list(inputs(y,b))
                existing = lookup(states,raw,off,order,keys)
                records = [encode(*x) for x in states]
                patterns_now = [similar(x,a,t) for x,a,t in zip(states,y["legal"],y["tails"],strict=True)]
                close = np.array([x in patterns for x in patterns_now])
                past = existing|prior
                fresh = set(records)-past-earlier
                unique = set(records)
                is_new = np.array([x in fresh for x in records])
                mixed = (y["tails"]!=0)&(y["tails"]!=y["legal"])
                dropped = mixed&((y["tails"]&(1<<y["student"]))==0)&((y["legal"]&(1<<y["student"]))>0)
                tag = dict(name=name,method=m,round=r)
                more = episodes(folder,y)
                details.append(dict(**tag,**more,n=len(y),distinct=len(unique),novel=len(fresh),
                    old=len(unique&past),previous_rounds=len(unique&earlier),b2=len(existing),similar=int(close.sum())))
                uses = used[cursor:cursor+len(y)] if used is not None else None
                bands = np.searchsorted(BANDS,y["length"],side="right")-1
                for k,band in enumerate(BANDS):
                    ix = bands==k
                    subset = {records[i] for i in np.flatnonzero(ix)}
                    z = uses[ix] if uses is not None else None
                    out.append(dict(**tag,band=band,n=int(ix.sum()),distinct=len(subset),
                        novel=len(subset&fresh),old=len(subset&past),prior_round=len(subset&earlier),
                        similar=int(close[ix].sum()),disagree=int((y["agree"][ix]==0).sum()),
                        mixed=int(mixed[ix].sum()),mixed_drop=int(dropped[ix].sum()),
                        draws=int(z.sum()) if z is not None else None,
                        novel_draws=int(uses[ix&is_new].sum()) if z is not None else None,
                        used_rows=int((z>0).sum()) if z is not None else None,
                        used_inputs=len({records[i] for i in np.flatnonzero(ix&(uses>0))}) if z is not None else None,
                        max_uses=int(z.max(initial=0)) if z is not None else None))
                cursor += len(y)
                earlier.update(unique)
                if used is None:
                    patterns.update(patterns_now)
                speed = len(details)/(perf_counter()-start)
                p.update(detail=f"{name} R{r} 新規性・過去履歴だけで教師再照合",evaluated=len(details),
                         remaining_s=(60-len(details))/speed,speed=speed)
            if used is None:
                prior.update(earlier)
            else:
                assert len(used)==cursor
    table("novelty",out)
    table("teacher_history",details)
