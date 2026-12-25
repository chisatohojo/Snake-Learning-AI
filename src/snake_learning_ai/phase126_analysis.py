"""Episode-weighted outcomes, opportunity denominators and five paired training seeds."""
from collections import Counter
from statistics import mean
from time import perf_counter

from .phase121_run import compact
from .phase122_analysis import CONDITIONS,standardize,ratio
from .phase123_analysis import interval
from .phase124_analysis import stats
from .phase125_sample import count_decisions
from .phase126_run import (ROOT,LABELS,ALL,read,table,guarded,path,write_table,save,BANDS,old,sha)

from .phase121_label import replay,masks,NEXT,TURNS

EFFECTS = {
    "L1-L0":(-1,1,0,0),"L2-L0":(-1,0,1,0),"L3-L0":(-1,0,0,1),
    "quantity":(-.5,.5,-.5,.5),"recency":(-.5,-.5,.5,.5),"interaction":(1,-1,-1,1),
}


def contrast(values,weights):
    return sum(a*b for a,b in zip(values,weights,strict=True))


def paired(trials):
    index = {(x["split"],x["mode"],x["name"]):x for x in trials}
    raw,ci = [],[]
    for s,k in CONDITIONS:
        for effect,weights in EFFECTS.items():
            tag = dict(split=s,mode=k,comparison=effect)
            metrics = ("score","life","steps_per_food","early_rate","reach_40","reach_60","reach_80",
                       "avoidable","trapped","wall_collision","self_collision","loop_rate","rate","clear",
                       "opportunity_loss","path_fraction","per1k","repeat1k","first1k","trap1k","avoid1k")
            changes = []
            for l,seed in LABELS.items():
                rec = [index[s,k,m+"-"+l] for m in ALL]
                values = {u:contrast([x[u] for x in rec],weights) for u in metrics}
                raw.append(dict(**tag,seed=seed,**{m:x["score"] for m,x in zip(ALL,rec)},**values))
                changes.append(values)
            for u in metrics:
                v = [r[u] for r in changes]
                ci.append(dict(**tag,metric=u,**interval(v),
                       **{"omit_"+l:mean(v[:i]+v[i+1:]) for i,l in enumerate(LABELS)}))
    table("paired",raw)
    table("intervals",ci)


def causes(row,events,tag):
    first = events[0]["step"] if events else -1
    wall = row["end_reason"]=="wall_collision"
    if not wall and not events:
        return
    for i,b,d,f,h,free,a in replay(row):
        is_wall = wall and i+1==row["steps"]
        if not (is_wall or first==i+1):
            continue
        legal,tails = masks(b,d,f,free)
        yield dict(**tag,name=row["name"],seed=row["seed"],kind="wall" if is_wall else "first",
                   length=len(b),step=i+1,action=a,hunger=h,meal=NEXT[b[0]][(d+TURNS[a])%4]==f,
                   legal=legal.bit_count(),paths=tails.bit_count(),other_path=bool(tails),
                   near_wall=b[0]%20 in (0,19) or b[0]//20 in (0,19),
                   recovered=not is_wall and events[0]["recovery"] is not None,
                   terminal=row["end_reason"],remaining=row["steps"]-i-1)


def analyze(p,pool):
    p.stage("aggregation",detail="終了と退路の各機会を再構成",evaluated=0,total_evaluations=8000)
    trials,games,results,visits,actions = [],[],[],[],[]
    signatures = read(ROOT/"protected.json")
    factors = []
    start = perf_counter()
    for split,mode in CONDITIONS:
        for method in ALL:
            tag = dict(split=split,mode=mode,method=method)
            overall,group = Counter(),[]
            for l in LABELS:
                name = method+"-"+l
                target = path(split,name,mode)
                episodes = read(target)["rows"]
                archive = method=="L0" and split=="fixed"
                cache = (old.ROOT if archive else ROOT)/"analysis"/target.name
                if archive:
                    for file in (cache,target):
                        assert file.exists() and sha(file)==signatures[str(file)][2]
                    if mode!="M0":
                        hist = read(ROOT/"legacy"/(name+"-"+mode+".json"))["bins"]
                        for g,counts in zip(episodes,hist,strict=True):
                            g["assists"] = counts
                guarded(p,0)
                if not cache.exists():
                    info = []
                    for res in pool.map(count_decisions,episodes):
                        info.append(res)
                        if not len(info)%10:
                            guarded(p,0)
                            done = len(games)+len(info)
                            speed = done/(perf_counter()-start)
                            p.update(detail=f"{name} {split} {mode} 退路と衝突 {speed:.1f}局/秒",
                                     evaluated=done,speed=speed,remaining_s=(8000-done)/speed)
                    save(cache,info)
                trial = Counter()
                for row,(events,bands,period) in zip(episodes,read(cache),strict=True):
                    assert [e["step"] for e in events]==row["losses"]
                    row.update(name=name,loop=int(period is not None),period=period)
                    if mode=="M0":
                        factors.extend(causes(row,events,tag))
                    summary = compact(row)
                    summary.pop("assists",None)
                    games.append(dict(**tag,**summary,loss_count=len(events)))
                    for band,v in bands.items():
                        v["wall"] = int(row["end_reason"]=="wall_collision" and int(band)==max(map(int,bands)))
                        trial.update(v)
                        visits.append(dict(**tag,band=int(band),**v))
                    if "assists" not in row:
                        assert mode=="M0"
                        row["assists"] = [(bands.get(str(k),{}).get("steps",0),0,0) for k in BANDS]
                    assert sum(x[0] for x in row["assists"])==row["steps"]
                    for low,(n,imm,ret) in zip(BANDS,row["assists"],strict=True):
                        if n:
                            actions.append(dict(**tag,band=low,steps=n,immediate=imm,retreat=ret,total=imm+ret))
                assert trial["steps"]==sum(g["steps"] for g in episodes)
                assert trial["loss"]==sum(len(g["losses"]) for g in episodes)
                trials.append(dict(**tag,name=name,**stats(episodes,trial)))
                overall.update(trial)
                group.extend(episodes)
                p.update(evaluated=len(games))
            results.append(dict(**tag,**stats(group,overall)))
    pool.shutdown()
    assert len(games)==8000
    for k,v in (("trials",trials),("results",results)):
        # No B2-prefix planning was performed in the new evaluation.
        for rec in v:
            for unused in ("diff_games","gap","first_diff"):
                rec.pop(unused,None)
        table(k,v)
    write_table(ROOT/"episodes",games)
    table("causes",factors)
    paired(trials)
    bands,adjusted = standardize(visits,methods=ALL)
    for x in bands:
        x.setdefault("mixed",0)
        x.setdefault("mixed_keep",0)
        x.update(first=x["loss"]-x["repeat"],wall1k=1000*x["wall"]/x["steps"],
                 self1k=1000*(x["collisions"]-x["wall"])/x["steps"],
                 avoidable_rate=ratio(x["avoidable"],x["safe_options"]),
                 mixed_keep_rate=ratio(x["mixed_keep"],x["mixed"]),
                 keep_rate=ratio(x["kept"],x["available"]))
    table("bands",bands)
    for split,mode in CONDITIONS:
        for low in (3,40):
            for metric,den in (("wall1k","steps"),("self1k","steps"),("avoidable_rate","safe_options"),
                               ("mixed_keep_rate","mixed"),("keep_rate","available")):
                part = {(x["method"],x["band"]):x for x in bands if x["split"]==split and x["mode"]==mode}
                keys = [b for b in BANDS if b>=low and all((m,b) in part and part[m,b][den] for m in ALL)]
                weights = {b:sum(part[m,b][den] for m in ALL) for b in keys}
                for m in ALL:
                    n = sum(weights.values())
                    adjusted.append(dict(split=split,mode=mode,method=m,minimum=low,metric=metric,
                        adjusted=ratio(sum(weights[b]*part[m,b][metric] for b in keys),n),
                        support=" ".join(map(str,keys)),exposure=den,pooled=n))
    table("standardized",adjusted)
    raw,std = standardize(actions,True,methods=ALL)
    table("interventions",raw)
    table("assistance",std)
