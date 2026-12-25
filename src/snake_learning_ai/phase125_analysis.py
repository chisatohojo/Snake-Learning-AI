"""Episode-weighted outcomes, opportunity denominators and five paired training seeds."""
from collections import Counter
from statistics import mean
from time import perf_counter

from .phase121_run import compact,LOW
from .phase122_analysis import CONDITIONS,standardize,ratio
from .phase123_analysis import interval
from .phase124_analysis import stats
from .phase125_sample import count_decisions
from .phase125_run import (ROOT,LABELS,ALL,read,table,guarded,path,write_table,save,BANDS)

PAIRS = (("J2","J0"),("J2","J1"),("J1","J0"),("J0","K2"),("J1","K2"),("J2","K2"))


def paired(trials):
    by_key = {(x["split"],x["mode"],x["name"]):x for x in trials}
    raw,ci = [],[]
    for s,k in CONDITIONS:
        for m,ref in PAIRS:
            tag = dict(split=s,mode=k,comparison=m+"-"+ref)
            metrics = ("score","life","steps_per_food","early_rate","reach_40","reach_60","reach_80",
                       "avoidable","trapped","wall_collision","self_collision","loop_rate","rate","clear",
                       "opportunity_loss","path_fraction","per1k","repeat1k","first1k","trap1k","avoid1k")
            changes = []
            for l,seed in LABELS.items():
                a,b = (by_key[s,k,t+"-"+l] for t in (m,ref))
                values = {u:a[u]-b[u] for u in metrics}
                raw.append(dict(**tag,seed=seed,left=a["score"],right=b["score"],**values))
                changes.append(values)
            for u in metrics:
                v = [r[u] for r in changes]
                ci.append(dict(**tag,metric=u,**interval(v),
                       **{"omit_"+l:mean(v[:i]+v[i+1:]) for i,l in enumerate(LABELS)}))
    table("paired",raw)
    table("intervals",ci)


def analyze(p,pool):
    p.stage("aggregation",detail="終了と退路の各機会を再構成",evaluated=0,total_evaluations=8000)
    trials,games,results,visits,actions = [],[],[],[],[]
    start = perf_counter()
    for split,mode in CONDITIONS:
        for method in ALL:
            tag = dict(split=split,mode=mode,method=method)
            overall,group = Counter(),[]
            for l in LABELS:
                name = method+"-"+l
                target = path(split,name,mode)
                episodes = read(target)["rows"]
                cache = ROOT/"analysis"/target.name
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
                    games.append(dict(**tag,**compact(row),loss_count=len(events)))
                    for band,v in bands.items():
                        trial.update(v)
                        visits.append(dict(**tag,band=int(band),**v))
                    for low,(n,imm,ret,_) in zip(LOW,row["bands"],strict=True):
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
        table(k,v)
    write_table(ROOT/"episodes",games)
    paired(trials)
    bands,adjusted = standardize(visits,methods=ALL)
    for x in bands:
        x.setdefault("mixed",0)
        x.setdefault("mixed_keep",0)
        x.update(avoidable_rate=ratio(x["avoidable"],x["safe_options"]),
                 mixed_keep_rate=ratio(x["mixed_keep"],x["mixed"]),
                 keep_rate=ratio(x["kept"],x["available"]))
    table("bands",bands)
    table("standardized",adjusted)
    raw,std = standardize(actions,True,methods=ALL)
    table("interventions",raw)
    table("assistance",std)
