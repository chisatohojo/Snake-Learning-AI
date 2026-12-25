"""Fixed-budget comparisons; previous masks, exposure definitions and censoring."""
from collections import Counter
from itertools import product
from statistics import mean, stdev

import numpy as np

from .phase122_analysis import CONDITIONS,analyze_game,standardize,summary,ratio
from .phase123_run import (ROOT,METHODS,LABELS,TRIALS,model,path,bc,old,ev,Policy,roll,
                           table,read,save,guarded,compact,completed)


def development(p,pool):
    records = []
    p.stage("evaluation",detail="開発用50局 × 8保存点 × 15試行",total_evaluations=6000,evaluated=0)
    for name,seed in TRIALS:
        for block in range(1,9):
            guarded(p)
            tag = f"開発 {name} {block}/8"
            file = path(block,"dev",name,"M0")
            if not file.exists():
                save(file,roll(Policy(model(name,block)),bc.DEV,"M0",p,tag,measure=False))
            rows = read(file)["rows"]
            assert [x["seed"] for x in rows]==list(bc.DEV)
            score = mean(x["food_eaten"] for x in rows)
            records.append(dict(name=name,seed=seed,block=block,updates=completed(block)[1],
                                score=score,steps=mean(x["steps"] for x in rows)))
            p.update(trial=name,detail=tag,score=score,evaluated=50*len(records))
    table("development",records)


def interval(v):
    """All 5^5 resamples, paired by initialization and data order."""
    assert len(v)==5
    resamples = np.asarray(list(product(v,repeat=5))).mean(1)
    lo,hi = np.percentile(resamples,(2.5,97.5))
    return dict(mean=mean(v),sd=stdev(v),positive=sum(x>0 for x in v),lower=float(lo),upper=float(hi))


def paired(rows):
    raw,ci = [],[]
    index = {(x["stage"],x["split"],x["mode"],x["name"]):x for x in rows}
    metrics = ("score","life","rate","reach_40","reach_50","reach_60","avoidable","trapped",
               "per1k","repeat1k","path_fraction","opportunity_loss","loop_rate","clear")
    def compare(s,k,stage,m,ref,b,tag):
        key = dict(stage=stage,split=s,mode=k,comparison=tag)
        series = []
        for l,seed in LABELS.items():
            x = index[stage,s,k,m+"-"+l]
            y = index[ref,s,k,b+"-"+l]
            delta = {u:x[u]-y[u] for u in metrics}
            raw.append(dict(**key,seed=seed,left=x["score"],right=y["score"],**delta))
            series.append(delta)
        for u in metrics:
            ci.append(dict(**key,metric=u,**interval([z[u] for z in series])))
    for stage in (1,2):
        for s,k in (CONDITIONS if stage==2 else CONDITIONS[:1]):
            for m,b in [("N1","N0"),("N2","N0"),("N2","N1")]:
                compare(s,k,stage,m,stage,b,m+"-"+b)
    for m in METHODS:
        compare("fixed","M0",2,m,1,m,m+" stage2-stage1")
    table("paired",raw)
    table("intervals",ci)


def stats(rows,v):
    result = summary(rows,v)
    for reason in ("self_collision","wall_collision"):
        result[reason] = sum(r["end_reason"]==reason for r in rows)
    assert result["self_collision"]+result["wall_collision"]==result["avoidable"]+result["trapped"]
    previous = len(rows)
    for length in old.prior.THRESHOLDS:
        n = sum(r["food_eaten"]+3>=length for r in rows)
        result[f"n_{length}"] = n
        result[f"conditional_{length}"] = ratio(n,previous)
        previous = n
    return result


def analyze(p,pool):
    p.stage("aggregation",detail="体長別の露出と退路喪失を再構成",evaluated=0,total_evaluations=7500)
    games,trials,results = [],[],[]
    tables = {k:[] for k in ("bands","standardized","interventions","assistance")}
    for stage,block in enumerate((5,8),1):
        conditions = CONDITIONS[:1] if stage==1 else CONDITIONS
        visits,actions = [],[]
        for split,mode in conditions:
            for method in METHODS:
                tag = dict(stage=stage,split=split,mode=mode,method=method)
                group = []
                overall = Counter()
                for l in LABELS:
                    name = method+"-"+l
                    target = path(block,split,name,mode)
                    rows = read(target)["rows"]
                    cache = ROOT/"analysis"/target.name
                    # CPU counters only. The common early margin already reserves
                    # 1.5 GiB above the 4 GiB floor, no training checkpoint here.
                    guarded(p,0)
                    p.update(detail=f"退路 第{stage}段階 {name} {split} {mode}")
                    if not cache.exists():
                        info = []
                        for record in pool.map(analyze_game,rows):
                            info.append(record)
                            if not len(info)%10:
                                guarded(p,0)
                                p.update(evaluated=len(games)+len(info))
                        save(cache,info)
                    trial = Counter()
                    for row,(events,counts,period) in zip(rows,read(cache),strict=True):
                        row.update(name=name,loop=int(period is not None),period=period)
                        games.append(dict(**tag,**compact(row),loss_count=len(events)))
                        for band,v in counts.items():
                            trial.update(v)
                            visits.append(dict(split=split,mode=mode,method=method,band=int(band),**v))
                        for band,(n,imm,tail,_) in zip(old.prev.LOW,row["bands"],strict=True):
                            if n:
                                actions.append(dict(split=split,mode=mode,method=method,band=band,
                                                    steps=n,immediate=imm,retreat=tail,total=imm+tail))
                    assert trial["steps"]==sum(x["steps"] for x in rows)
                    assert trial["loss"]==sum(len(x["losses"]) for x in rows)
                    trials.append(dict(**tag,name=name,**stats(rows,trial)))
                    overall.update(trial)
                    group.extend(rows)
                    p.update(evaluated=len(games))
                results.append(dict(**tag,**stats(group,overall)))
        for data,assist,dests in [(visits,False,("bands","standardized")),
                                  (actions,True,("interventions","assistance"))]:
            pair = standardize(data,assist,methods=METHODS,conditions=conditions)
            for key,rows in zip(dests,pair,strict=True):
                tables[key].extend(dict(stage=stage,**x) for x in rows)
    pool.shutdown()
    assert len(games)==7500
    for key,rows in dict(**tables,trials=trials,results=results).items():
        table(key,rows)
    old.prev.write_table(ROOT/"episodes",games)
    paired(trials)


def diagnostic(p,pool):
    from .phase123_probe import diagnostic as measure
    measure(p,pool)
