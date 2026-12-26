"""Frozen candidate filters. Only current observations and past bodies reach B2."""
from collections import Counter,defaultdict
from time import perf_counter
from hashlib import sha256

import numpy as np

from .phase127_data import (ROOT,J2,KEYS,RESERVE,LIMIT,source,replay,annotate,OUTCOME,table,
                             rows,npz,guarded,read,save,METHODS,BANDS)
from .phase123_data import inputs
from .phase123_probe import unseen


def select(site,offset,method,rng,limit,*,pilot=False):
    """T1 uniform. T2 & T3 spread across source episodes before taking repeats."""
    eligible = site[:,3]==0
    if pilot:
        eligible[offset[RESERVE]:] = False
    else:
        eligible[:offset[RESERVE]] = False
    if method=="T1":
        return rng.permutation(np.flatnonzero(eligible))[:limit]
    assert method in ("T2","T3")
    eligible &= site[:,0]>=60
    if method=="T3":
        eligible &= site[:,4]!=0
    ids = rng.permutation(np.flatnonzero(eligible))
    if method=="T3":
        legal,tail = site[ids,1:3].T
        priority = np.where((tail!=0)&(tail!=legal),0,np.where((legal&(legal-1))!=0,1,2))
        ids = ids[np.argsort(priority,kind="stable")]
    else:
        priority = np.zeros(len(ids),np.uint8)
    ep = np.searchsorted(offset,ids,side="right")-1
    order = np.argsort(ep,kind="stable")
    size = np.bincount(ep,minlength=len(offset)-1)
    rank = np.empty(len(ids),dtype=int)
    rank[order] = np.arange(len(ids))-np.repeat(size.cumsum()-size,size)
    if method=="T3":
        legal,tail = site[ids,1:3].T
        rank += ((legal&(legal-1))==0)*len(ids)
    return ids[np.argsort(rank,kind="stable")[:limit]]


def identify(games,offset,ids):
    chosen = defaultdict(set)
    for j,k in zip(ids,np.searchsorted(offset,ids,side="right")-1):
        chosen[k].add(j-offset[k])
    records = []
    for k in sorted(chosen):
        for i,b,d,f,h,_,_ in replay(games[k]):
            if i in chosen[k]:
                records.append((b,d,f,h,(int(k),i)))
    assert len(records)==len(ids)
    return records


def known(folder):
    with np.load(folder/"labels.npz") as arc:
        return set(inputs(arc["rows"],arc["body"]))


def label(games,accepted,p,tag):
    chosen = defaultdict(dict)
    for *_,(k,i) in accepted:
        chosen[k][i] = "ordinary"
    start = perf_counter()
    y,b = [],[]
    for j,k in enumerate(sorted(chosen)):
        # annotate replays the observed prefix, clears the history on a meal
        # and calls query(body, direction, food, hunger, seen).
        a,t,_ = annotate(games[k],selection=(chosen[k],{}))
        y.append(a)
        b.append(t)
        if j%32==0:
            guarded(p,0)
            rate = sum(map(len,y))/max(.0001,perf_counter()-start)
            p.update(detail=f"{tag} {j+1}/{len(chosen)}局 教師再計画",speed=rate)
    return np.concatenate(y),np.concatenate(b),perf_counter()-start


def collect(p):
    p.stage("aggregation",detail="保存済み軌跡から新規盤面抽出",evaluated=0,total_evaluations=45)
    stats,pilots,dist = [],[],[]
    start = perf_counter()
    for key in KEYS:
        l,r = key[3],int(key[-1])
        guarded(p,1100)
        if r==1:
            previous = set()
            used = {m:set() for m in METHODS}
        previous.update(known(J2/key))
        games = source(key)
        assert sha256((J2/key/"roll.json").read_bytes()).hexdigest()==next(
            x["roll"] for x in rows("trajectories") if x["key"]==key)
        with np.load(ROOT/"survey"/key/"sites.npz") as arc:
            site,offset = arc["site"],arc["offset"]
        for pilot in (True,False):
            if pilot and key!="J2-A-1":
                continue
            tasks = {}
            for j,m in enumerate(METHODS):
                name = f"{m}-{l}-{r}"
                folder = ROOT/("pilot_queries" if pilot else "collections")/name
                if not (folder/"stats.json").exists():
                    rng = np.random.default_rng([127,ord(l),r,j,int(pilot)])
                    ids = select(site,offset,m,rng,96 if pilot else LIMIT,pilot=pilot)
                    tasks[m] = identify(games,offset,ids)
            if tasks:
                p.update(detail=f"{key} 元教師・旧固定追加との重複除外")
                candidates = [x for a in tasks.values() for x in a]
                clean = {x[:4] for x in unseen(candidates)}
            for m in METHODS:
                name = f"{m}-{l}-{r}"
                folder = ROOT/("pilot_queries" if pilot else "collections")/name
                file = folder/"stats.json"
                if not file.exists():
                    selected = tasks[m]
                    duplicate = Counter()
                    unique = set()
                    keep = []
                    for x in selected:
                        state = x[:4]
                        reason = ("j2" if state in previous else "legacy" if state not in clean
                                  else "repeated" if state in used[m] or state in unique else None)
                        if reason:
                            duplicate[reason] += 1
                        else:
                            keep.append(x)
                            unique.add(state)
                    if not keep and pilot:
                        continue
                    y,b,seconds = label(games,keep,p,name)
                    assert len(keep)==len(y) and unique==set(inputs(y,b))
                    ok = y["outcome"]==0
                    assert np.all(y["ate"][ok]) and not np.any(y["kind"][ok]==4)
                    ix = {g["seed"]:offset[k] for k,g in enumerate(games)}
                    index = [ix[int(v["seed"])]+int(v["step"])-1 for v in y]
                    events = site[index,4]
                    assert not site[index,3].any()
                    if m=="T3":
                        assert np.all(events!=0)
                    if m!="T1":
                        assert np.all(y["length"]>=60)
                    npz(folder/"labels.npz",rows=y,body=b,events=events)
                    data = dict(key=name,candidates=len(selected),queries=len(y),episode_count=len(np.unique(y["seed"])),
                        j2=duplicate["j2"],legacy=duplicate["legacy"],duplicates=duplicate["repeated"],
                        seconds=seconds,rate=len(y)/seconds,accept=float(ok.mean()),disagree=int((y["agree"][ok]==0).sum()),
                        labels=sha256(y.tobytes()).hexdigest(),bodies=sha256(b.tobytes()).hexdigest(),
                        **{v:int((y["outcome"]==i).sum()) for i,v in enumerate(OUTCOME)},
                        pruned=int(y["limit"].sum()),multiple=sum(int(int(x).bit_count()>1) for x in y["legal"][ok]),
                        mixed=int(np.sum(ok&(y["tails"]!=0)&(y["tails"]!=y["legal"]))),
                        **{f"event_{k}":int((ok&((events&k)!=0)).sum()) for k in (1,2,4)})
                    save(file,data)
                data = read(file)
                with np.load(folder/"labels.npz") as arc:
                    y,b = arc["rows"],arc["body"]
                    assert sha256(y.tobytes()).hexdigest()==data["labels"]
                    assert sha256(b.tobytes()).hexdigest()==data["bodies"]
                if pilot:
                    pilots.append(data)
                    continue
                used[m].update(inputs(y,b))
                stats.append(data)
                for low,high in zip(BANDS,(*BANDS[1:],401)):
                    subset = y[(y["length"]>=low)&(y["length"]<high)]
                    dist.append(dict(key=name,band=low,queried=len(subset),valid=int((subset["outcome"]==0).sum())))
                p.update(evaluated=len(stats),remaining_s=(45-len(stats))*(perf_counter()-start)/len(stats))
                print(name,data["queries"],data["valid"],flush=True)
    table("pilot_labels",pilots)
    table("collections",stats)
    table("collection_lengths",dist)
    minimum = min(x["valid"] for x in stats if x["key"].endswith("-1"))
    print("minimum R1",minimum,"capacity",minimum*8//4096,flush=True)
