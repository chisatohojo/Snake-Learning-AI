"""All-game denominators, matched seed comparisons, fixed M0 vs controlled tasks."""
from collections import Counter
from statistics import mean

from .phase123_analysis import (CONDITIONS,analyze_game,standardize,interval,stats as base_stats)
from .phase123_run import compact
from .phase124_run import (ROOT,METHODS,LABELS,prev,table,read,save,path,
                           guarded,write_table,rows,pair_record,association,sha)

old = prev.old


def stats(group,v):
    metrics = base_stats(group,v)
    return dict(**metrics,early_rate=metrics["under30"]/len(group))


def correlation(trials):
    fixed = {r["name"]:r for r in trials if (r["stage"],r["split"],r["mode"])==(2,"fixed","M0")}
    data = [pair_record(x,fixed[x["name"]]) for x in rows("controls")
            if x["set"]=="original" and x["stage"]==2 and x["formal"]]
    assert len(data)==15
    table("game_pairs",data)
    table("game_corr",association(data))


def paired(rows):
    raw,ci = [],[]
    index = {(x["stage"],x["split"],x["mode"],x["name"]):x for x in rows}
    metrics = ("score","life","early_rate","loop_rate","rate","reach_40","reach_50","reach_60","avoidable","trapped",
               "per1k","repeat1k","path_fraction","opportunity_loss","clear")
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
            values = [z[u] for z in series]
            ci.append(dict(**key,metric=u,**interval(values),
                           **{"omit_"+l:mean(values[:i]+values[i+1:]) for i,l in enumerate(LABELS)}))
    for stage in (1,2):
        for s,k in (CONDITIONS if stage==2 else CONDITIONS[:1]):
            for m,b in [("K1","K0"),("K1","K2"),("K2","K0")]:
                compare(s,k,stage,m,stage,b,m+"-"+b)
    for m in METHODS:
        compare("fixed","M0",2,m,1,m,m+" stage2-stage1")
    table("paired",raw)
    table("intervals",ci)


def analyze(p,pool):
    p.stage("aggregation",detail="体長別の露出と退路喪失を再構成",evaluated=0,total_evaluations=7500)
    k0 = read(ROOT/"k0_games.json")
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
                    cache = (prev.ROOT if name.startswith("K0") and split=="fixed" else ROOT)/"analysis"/target.name
                    if name.startswith("K0") and split=="fixed":
                        assert cache.exists() and sha(target)==k0[target.name]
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
                        assert [e["step"] for e in events]==row["losses"]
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
    write_table(ROOT/"episodes",games)
    paired(trials)
    correlation(trials)
