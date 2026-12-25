"""Frozen evaluations. Match full ordered observations, not environment IDs alone."""
from time import perf_counter
from collections import defaultdict
import numpy as np
import torch

from .phase121_label import replay, NEXT, TURNS
from .phase906_space import static
from .phase124_probe import old, controls, control_result, trace
from .phase125_sample import diagnostic_flags, STRATA
from .phase125_run import (bc,train,model,ROOT,prev,TRIALS,LABELS,BANDS,guarded,table,inputs,
                          save,read,history,draw,TRAIN,FIXED,rows)


def diagnostic_sites(episodes):
    flags = defaultdict(set)
    for g in episodes:
        seed = g["seed"]
        for t,event in diagnostic_flags(g):
            flags[seed,t].add(event)
        if g["end_reason"].endswith("collision"):
            for t in (0,1,5,10,20):
                flags[seed,g["steps"]-t].add(f"collision_{t}")
        previous = False
        for i,b,d,f,h,_,a in replay(g):
            if NEXT[b[0]][(d+TURNS[a])%4]==f:
                flags[seed,i+1].add("before_food")
            split = static(b,d,f)["components"]>1
            if split and not previous:
                flags[seed,i+1].add("new_split")
            previous = split
    return flags


def categories(y,body,flags):
    keys = [flags[int(r["seed"]),int(r["step"])] for r in y]
    heads = body[np.cumsum(y["length"])-1]
    yield "wall",np.isin(heads%20,[0,19])|np.isin(heads//20,[0,19])
    yield "disagreement",y["student"]!=y["act"]
    yield "avoidable",(y["legal"]>0)&(((1<<y["student"])&y["legal"])==0)
    yield "split",np.array([static(b,d,f)["components"]>1 for b,d,f,_ in inputs(y,body)])
    for event in ("collision_0","collision_1","collision_5","collision_10","collision_20",
                  "first_loss","repeat_loss","before_food","new_split"):
        yield event,np.array([event in group for group in keys])


def filter_sets(p,sets):
    all_keys = {key:set(inputs(*pair)) for key,pair in sets.items()}
    observed = set.union(*all_keys.values())
    p.update(detail="観測重複照合 元教師・固定547,176行")
    clean = {r[:4] for r in old.unseen([(*k,0) for k in observed])}
    prior = clean.copy()
    for name in TRIALS:
        for folder in history(name,3):
            guarded(p,0)
            clean.difference_update(inputs(*train.extra([folder],ROOT)))
            p.update(detail="観測重複照合 "+folder)
    counts = []
    for key,(y,b) in sets.items():
        mask = np.array([s in clean for s in inputs(y,b)])
        counts.append(dict(source=key,valid=len(y),distinct=len(all_keys[key]),
                          distinct_old_removed=len(all_keys[key]-prior),
                          distinct_new_removed=len(all_keys[key]&prior-clean),
                          removed=len(y)-int(mask.sum()),retained=int(mask.sum())))
    table("overlap",counts)
    return clean


def groups(y,b,key,clean,flags):
    valid = np.array([s in clean for s in inputs(y,b)])
    parts = list(old.groups(y,b,key))
    for low,high in zip(BANDS,BANDS[1:]+(401,)):
        parts.append(("band",str(low),(y["length"]>=low)&(y["length"]<high)))
    if key in ("K2","raw"):
        parts.extend(("event",tag,mask) for tag,mask in categories(y,b,flags))
    for axis,band,group in parts:
        yield axis,band,group
        yield "heldout_"+axis,band,group&valid


def datasets(p):
    keys = ["diagnostic-"+l for l in LABELS]
    k2 = train.extra(keys,ROOT)
    d2 = train.extra(keys[:3],prev.prev.old.ROOT)
    assert len(d2[0])==11346
    episodes = [g for key in keys for g in read(ROOT/"collections"/key/"roll.json")["rows"]]
    assert len(episodes)==640
    # 12.4 published probe.json as a count table. Regenerate the held-out
    # trajectories at the same ten seeds without touching the earlier tree.
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from .phase113 import play
    cache = ROOT/"b2_games.json"
    if not cache.exists():
        p.update(detail="B2 独立診断10局の復元")
        with ProcessPoolExecutor(max_workers=2) as pool:
            save(cache,list(pool.map(partial(play,"B2"),prev.PROBE)))
    probes = read(cache)
    assert [g["seed"] for g in probes]==list(prev.PROBE)
    candidates = [(b,d,f,h,a) for g in probes for i,b,d,f,h,free,a in replay(g) if i%20==0]
    b2 = old.pack(old.unseen(candidates))
    assert len(candidates)==12186 and len(b2[0])==12175
    queries,coords = [],[]
    for code in keys:
        with np.load(ROOT/"collections"/code/"labels.npz") as ar:
            queries.append(ar["rows"])
            coords.append(ar["body"])
    sets = dict(K2=k2,D2=d2,B2=b2,raw=(np.concatenate(queries),np.concatenate(coords)))
    for key,records in controls():
        sets[key] = old.pack(records)
    clean = filter_sets(p,sets)
    p.update(detail="K2 640局のイベント位置・分断を照合")
    flags = diagnostic_sites(episodes)
    groups_out,tests = {},{}
    for source,(y,b) in sets.items():
        data = train.append_boards(None,y,b)
        if source in ("B2","K2","D2","raw"):
            groups_out[source] = data,y,list(groups(y,b,source,clean,flags))
        else:
            mask = np.array([s in clean for s in inputs(y,b)])
            tests[source] = data,y,mask.reshape(-1,2).all(1).repeat(2)
    return groups_out,tests


def collection_breakdown(p):
    records = []
    for name in TRIALS:
        keys = history(name,3)
        if not keys:
            continue
        y,b = train.extra(keys,ROOT)
        boundary = 0
        for r,folder in enumerate(keys,1):
            guarded(p,0)
            with np.load(ROOT/"collections"/folder/"labels.npz") as f:
                raw = f["rows"]
            accepted = raw[raw["outcome"]==0]
            assert np.array_equal(y[boundary:boundary+len(accepted)],accepted)
            boundary += len(accepted)
            batch = draw(LABELS[name[-1]],r,boundary)
            used = batch[:,248:].flatten()-TRAIN-FIXED
            assert (used>=0).all()
            fresh = used>=boundary-len(accepted)
            for group,k in enumerate(STRATA):
                all_rows = raw[raw["group"]==group]
                for lo,hi in zip(BANDS,BANDS[1:]+(401,)):
                    q = all_rows[(all_rows["length"]>=lo)&(all_rows["length"]<hi)]
                    adopted = q[q["outcome"]==0]
                    ok = (y["group"][used]==group)&(y["length"][used]>=lo)&(y["length"][used]<hi)
                    records.append(dict(name=name,round=r,category=k,length=lo,queries=len(q),
                        accepted=len(adopted),same=int(adopted["agree"].sum()),
                        inputs=int(ok.sum()),latest=int((ok&fresh).sum()),distinct=len(np.unique(used[ok]))))
        assert boundary==len(y)
    table("query_distribution",records)


@torch.inference_mode()
def accuracy(p,tag,net,data):
    good = torch.zeros((),device="cuda",dtype=torch.int64)
    for i,idx in enumerate(torch.arange(data.n,device="cuda",dtype=torch.int32).split(1024)):
        x,y = data.decode(idx)
        good += (net(x).argmax(1)==y).sum()
        if i%512==0:
            guarded(p,0)
            p.update(detail=f"{tag} 元教師 {1024*i:,}/{data.n:,}件")
    return good.item()/data.n


def inspect_model(p,name,r,sources,tests,original):
    net = model(name,r)
    key = dict(name=name,round=r)
    scores,remote,blocks = [],[],[]
    for source,(data,y,parts) in sources.items():
        pred = bc.predict(net,data).argmax(1)
        for entry in old.performance(y,pred,[part for part in parts if part[2].any()]):
            if source=="raw":
                for k in ("agree","accuracy","teacher_kept","other_kept"):
                    entry[k] = None
                if entry["band"]=="disagreement":
                    continue
            scores.append(dict(**key,source=source,**entry))
        if source=="K2":
            z = trace(net,data,4)
            assert np.array_equal(z[-1,:,7:10].argmax(1),pred)
            prior = model(name,r-1) if r else net
            for i,(a,b) in enumerate(zip(net.blocks,prior.blocks,strict=True)):
                layer = z[i+1]
                delta = float((a.weight.detach()-b.weight.detach()).norm())
                actions = layer[:,7:10].argmax(1)
                blocks.append(dict(**key,block=i+1,delta=delta,weight=float(a.weight.detach().norm()),
                        active=float(layer[:,3].mean()),confidence=float(layer[:,10:].max(1).mean()),
                        dead=int((layer[:,3]==0).sum()),**{f"a{j}":int((actions==j).sum()) for j in range(3)}))
    for source,(data,y,mask) in tests.items():
        pred = bc.predict(net,data).argmax(1)
        for subset,group in (("full",np.ones(len(y),bool)),("clean",mask)):
            if group.any():
                remote.append(dict(**key,source=source,subset=subset,**control_result(y[group],pred[group])))
    def agreement(source,band="all"):
        return next(x["accuracy"] for x in scores if x["source"]==source and x["axis"]=="total" and x["band"]==band)
    fresh = dict(before=None,after=None,collector=None,latest=0)
    if name[:2] in ("J1","J2"):
        y,b = train.extra([name+"-"+str(r)],ROOT)
        board = train.append_boards(None,y,b)
        rate = lambda m:float((bc.predict(m,board).argmax(1)==y["act"]).mean())
        fresh.update(before=rate(prior),after=rate(net),collector=float(y["agree"].mean()),latest=len(y))
    full = {k:accuracy(p,f"{name} R{r} {k}",net,data) for k,data in original.items()}
    metrics = dict(**key,**full,**fresh,d2=agreement("D2"),k2=agreement("K2"),
                   b2=agreement("B2"),mixed=agreement("K2","mixed_safe"))
    return scores,remote,blocks,metrics


def diagnostic(p):
    work = [("K2-"+l,0) for l in LABELS]+[(n,r) for n in TRIALS for r in range(1,4)]
    p.stage("evaluation",detail="学習・診断データの重複照合",evaluated=0,total_evaluations=len(work))
    guarded(p)
    collection_breakdown(p)
    sources,tests = datasets(p)
    original = {k:bc.Boards(*bc.dataset(seeds),"cuda") for k,seeds in (("training",bc.TRAIN),("validation",bc.VALID))}
    scores,remote,blocks,metrics = [],[],[],[]
    start = perf_counter()
    measured = 0
    for i,(name,r) in enumerate(work,1):
        guarded(p,0)
        p.update(trial=name,detail=f"{name} R{r} 教師一致と退路")
        dest = ROOT/"diagnostic"/f"{name}-{r}.json"
        if not dest.exists():
            save(dest,inspect_model(p,name,r,sources,tests,original))
            measured += 1
        a,b,c,d = read(dest)
        scores.extend(a)
        remote.extend(b)
        blocks.extend(c)
        metrics.append(d)
        speed = measured/(perf_counter()-start)
        p.update(evaluated=i,speed=speed,remaining_s=(len(work)-i)/speed if measured else None)
        print(name,r,d["training"],d["k2"],speed,flush=True)
    for k,v in (("diagnosis",scores),("controls",remote),("blocks",blocks),("forgetting",metrics)):
        table(k,v)
