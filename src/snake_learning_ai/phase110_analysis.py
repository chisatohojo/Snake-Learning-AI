"""Episode-level contrasts. Repeated interventions never multiply the episode delta."""
from collections import defaultdict
from statistics import mean

import numpy as np

from .phase103 import guard, read
from .phase103_report import bootstrap
from .phase106_analysis import ratio, summarize, ties
from .phase109_recovery import events
from .phase110 import (ROOT, PUBLIC, METHODS, MODES, NAMES, SEEDS, EDGES, REACH,
                       BOOT, records, table, write_table)

LETTERS="ABCDE"
BINS=["<0.25","0.25-0.5","0.5-0.75","0.75-1","1-1.5","1.5-2","2+"]
BANDS={"all":slice(None),**{str(i):slice(i,j) for i,j in
       zip([3,10,20,*REACH],[10,20,*REACH,None])},
       **{f"{i}+":slice(i,None) for i in (30,50,60,70,80)}}


def intervention(t,i,next_i,info,meta):
    x=t[i]
    a,b=int(x["base"]),int(x["action"])
    q=x["q" if meta["mode"].startswith("F0") else "bounded_q"]
    n=int(x["length"])
    assert x["tail"] and not x["path"][a] and x["path"][b]
    assert not x["terminal"][a] and x["reward"][b]>=0 and not x["locked"]
    return dict(**meta,step=i,length=n,score=n-3,hunger=int(x["hunger"]),distance=int(x["distance"]),
        safe=int((x["reward"]>=0).sum()),base=a,chosen=b,base_q=float(q[a]),chosen_q=float(q[b]),
        q_gap=float(q[a])-float(q[b]),area=int(x["area"][a]),after=int(x["area"][b]),
        size=int(x["size"][a]),ratio=float(x["area"][a]/x["size"][a]),
        after_ratio=float(x["area"][b]/x["size"][b]),skipped=bool(x["reward"][a]==1),
        ate=bool(x["reward"][b]==1),remaining=info["survival_steps"]-i,
        gain=info["food_eaten"]-(n-3),until_next=next_i-i if next_i is not None else None)


def episode(t,info,meta,exposure,changes):
    f3=meta["mode"].startswith("F3")
    changed=np.flatnonzero(t["base"]!=t["action"]).tolist()
    edits=[intervention(t,i,j,info,meta) for i,j in zip(changed,changed[1:]+[None])]
    changes.extend(edits)
    forced=bool((t["reward"][-1]==-1).all())
    hit=info["end_reason"].endswith("_collision")
    repeat=t["origin"]>=0
    cycles=len(np.unique(t["length"][repeat]))
    rescue=t["base"]!=t["bounded"] if f3 else np.zeros(len(t),bool)
    assert not np.any(t["locked"] & (t["action"]!=t["base"]))
    assert not f3 or not hit or forced
    n=t["length"]
    for j,weights in enumerate((None,t["tail"],t["split"],t["free"])):
        exposure[j]+=np.bincount(n,weights=weights,minlength=401)
    exposure[4,n[-1]]+=hit
    for r in events(t,info["end_reason"]):
        exposure[5:,r["length"]]+=(1,r["recovered"],r["latency"] or 0,r["collision"],r["timeout"])
    below=(t["u"]<-1)&~t["terminal"]
    floor=(t["raw"]!=t["bounded"])&f3
    ranks=[ties(t["q"][i],t["bounded_q"][i],t["reward"][i])
           for i in np.flatnonzero(below.any(1))] if f3 else []
    return dict(**meta,**{k:v for k,v in info.items() if k!="seed"},forced=forced,avoidable=hit and not forced,
        capped=min(50,info["food_eaten"]),excess=max(0,info["food_eaten"]-50),
        cycles=cycles,escapes=int(rescue.sum()),unresolved=bool(repeat[-1]),low=int(below.sum()),
        candidates=int((~t["terminal"]).sum()),hit_states=int(below.any(1).sum()),
        clipped=int(below.sum()) if f3 else 0,floor_changes=int(floor.sum()),
        interventions=len(edits),first=changed[0] if changed else None,
        consecutive=sum(x["until_next"]==1 for x in edits),skipped=sum(x["skipped"] for x in edits),
        acquired=sum(x["ate"] for x in edits),action_changes=int((t["action"]!=t["raw"]).sum()),
        ties=sum(r[0] for r in ranks),rank_changes=sum(r[1] for r in ranks),secondary_diff=sum(r[2] for r in ranks))


def collect_ratio(t,pool):
    """First condition on the baseline trajectory. Exclude failed moves from A/L."""
    a=t["action"]
    idx=np.arange(len(t)),a
    loss=t["tail"] & ~t["path"][idx]
    valid=~t["terminal"][idx]
    bins=np.searchsorted(EDGES,t["area"][idx]/t["size"][idx],side="right")
    keys=np.stack([t["length"],t["distance"],(t["reward"]>=0).sum(1),loss,bins],1)
    for length,distance,safe,lost,b in keys[valid].tolist():
        pool[length,distance,safe][lost,b]+=1


def ratio_tables(distributions,once):
    out=[]
    comparisons=[]
    for (method,f),pool in distributions.items():
        raw=sum(pool.values())
        aligned=np.zeros_like(raw,dtype=float)
        for hist in pool.values():
            counts=hist.sum(1)
            if counts.min():
                aligned+=hist*(counts.min()/counts[:,None])
        for label,hist in (("raw",raw),("matched",aligned)):
            for j,condition in enumerate(("normal","loss")):
                for k,b in enumerate(BINS):
                    out.append(dict(method=method,f=f,comparison=label,state=condition,bin=b,
                        count=float(hist[j,k]),n=round(hist[j].sum()),share=ratio(float(hist[j,k]),float(hist[j].sum()))))
        first=[r for r in once if r["method"]==method and r["mode"]==f+"-E1" and r["changed"]]
        matches=defaultdict(lambda:[[],[]])
        for r in first:
            matches[r["length"],r["distance"],r["safe"]][int(r["ratio"]>=1)].append(r)
        def save(label,bin_label,group):
            n=sum(w for w,r in group)
            def weighted(key):
                return ratio(sum(w*r[key] for w,r in group),n)
            comparisons.append(dict(method=method,f=f,comparison=label,bin=bin_label,n=round(n),
                score=weighted("delta"),life=weighted("life_delta"),skip_rate=weighted("skipped"),
                improved=weighted("improved"),worse=weighted("worse")))
        for b,label in enumerate(BINS):
            save("raw",label,[(1,r) for r in first if np.searchsorted(EDGES,r["ratio"],side="right")==b])
        for j,label in enumerate(("<1",">=1")):
            group=[]
            for cells in matches.values():
                w=min(map(len,cells))
                if w:
                    group.extend((w/len(cells[j]),r) for r in cells[j])
            save("matched",label,group)
    table("space_ratio",out)
    table("ratio_effect",comparisons)
    return comparisons


def space_rows(counters):
    out=[]
    for method in METHODS:
        for f in ("F0","F3"):
            groups={key:counters[method,key] for key in MODES if key.startswith(f)}
            support=np.minimum.reduce(list(groups.values()))
            for mode,x in groups.items():
                for label,sl in BANDS.items():
                    for match in (False,True):
                        b=x[:,sl].copy()
                        if match:
                            for j,block in [(0,slice(0,5)),(5,slice(5,None))]:
                                b[block]*=support[j,sl]/np.maximum(1,b[j])
                        n,tail,split,area,hits,lost,back,delay,collision,cut=map(float,b.sum(1))
                        out.append(dict(method=method,mode=mode,band=label,matched=match,n=round(n),
                            losses_per_1k=ratio(1000*float((x[5,sl]*support[0,sl]/np.maximum(1,x[0,sl])).sum())
                                                if match else 1000*lost,n),
                            hits=hits,hits_1k=ratio(hits*1000,n),tail=ratio(tail,n),
                            split=ratio(split,n),area=ratio(area,n),events=round(lost),
                            recovered=back,rate=ratio(back,lost),latency=ratio(delay,back),
                            collision=collision,collision_rate=ratio(collision,lost),timeouts=cut))
    table("space",out)
    return out


def paired_recovery(counters):
    """Supplementary E0 contrasts where E1 leaves no common loss events."""
    rows=[]
    for method in METHODS:
        for mode in MODES:
            base=mode[:3]+"E0"
            if mode==base:
                continue
            pair={key:counters[method,key][5:] for key in (base,mode)}
            support=np.minimum(*(a[0] for a in pair.values()))
            for key,x in pair.items():
                aligned=x*support/np.maximum(1,x[0])
                for label,sl in BANDS.items():
                    n,back,delay,hit,cut=map(float,aligned[:,sl].sum(1))
                    rows.append(dict(method=method,contrast=mode,mode=key,band=label,
                        events=round(n),recovery=ratio(back,n),latency=ratio(delay,back),
                        collision=ratio(hit,n),timeout=ratio(cut,n)))
    return rows


def collect(p):
    counters=defaultdict(lambda:np.zeros((10,401)))
    distributions=defaultdict(lambda:defaultdict(lambda:np.zeros((2,len(BINS)),dtype=np.int64)))
    scores={}
    changes=[]
    once=[]
    for j,(trial,training_seed) in enumerate(NAMES.items()):
        method=trial[:3]
        for i,seed in enumerate(SEEDS):
            if i%10==0:
                guard(p,768)
                p.update(trial=trial,seed=training_seed,detail=f"経路・介入・初回のみの分析 {100*j+i}/1000 組")
            data=records(trial,seed)
            for mode in MODES:
                meta=dict(method=method,mode=mode,trial=trial,training_seed=training_seed,seed=seed)
                t,end=data[mode]
                start=len(changes)
                r=episode(t,end,meta,counters[method,mode],changes)
                scores[trial,seed,mode]=r
                baseline=scores[trial,seed,mode[:3]+"E0"]
                r.update(delta=r["food_eaten"]-baseline["food_eaten"],
                         life_delta=r["survival_steps"]-baseline["survival_steps"],
                         new_loop=bool(r["cycles"] and not baseline["cycles"]),
                         resolved=bool(baseline["cycles"] and not r["cycles"]))
                if mode.endswith("E0"):
                    collect_ratio(t,distributions[method,mode[:2]])
                    continue
                one,info=data[mode+"-once"]
                first=changes[start] if len(changes)>start else {}
                diff=info["food_eaten"]-baseline["food_eaten"]
                once.append(dict(**meta,changed=bool(first),**{k:first.get(k) for k in
                    ("step","length","distance","safe","ratio","skipped","base","chosen")},
                    score=info["food_eaten"],delta=diff,improved=diff>0,worse=diff<0,
                    survival=info["survival_steps"],life_delta=info["survival_steps"]-baseline["survival_steps"],
                    cycle=bool((one["origin"]>=0).any()),reason=info["end_reason"]))
    table("fixed",list(scores.values()))
    table("first_only",once)
    write_table(ROOT/"interventions",changes)
    table("paired_recovery",paired_recovery(counters))
    return scores,once,space_rows(counters),ratio_tables(distributions,once)


def summaries(scores,once):
    stats=[]
    growth=[]
    for method in METHODS:
        for mode in MODES:
            for letter in ("all",*LETTERS):
                chosen=LETTERS if letter=="all" else letter
                group=[scores[method+"-"+l,seed,mode] for l in chosen for seed in SEEDS]
                meta=dict(method=method,mode=mode,letter=letter)
                row=summarize(group)
                row.update(ge90=sum(x["food_eaten"]>=90 for x in group),steps=sum(x["steps"] for x in group))
                edits=[x for x in group if x["interventions"]]
                row.update(intervened=len(edits),interventions=sum(x["interventions"] for x in group),
                           skipped=sum(x["skipped"] for x in group),acquired=sum(x["acquired"] for x in group),
                           new_loops=sum(x["new_loop"] for x in group),resolved=sum(x["resolved"] for x in group),
                           up=sum(x["delta"]>0 for x in group),down=sum(x["delta"]<0 for x in group),
                           gain=sum(max(0,x["delta"]) for x in group),cost=sum(min(0,x["delta"]) for x in group),
                           delta=mean(x["delta"] for x in group),changed_delta=mean(x["delta"] for x in edits) if edits else None)
                row.update(ge90_rate=row["ge90"]/len(group),per_1k=1000*row["interventions"]/row["steps"])
                prev=len(group)
                for length in REACH:
                    n=sum(r["length"]>=length for r in group)
                    growth.append(dict(**meta,length=length,n=n,episodes=len(group),previous=prev,
                                       reach=n/len(group),conditional=ratio(n,prev)))
                    prev=n
                stats.append(dict(**meta,**row))
    first=[]
    for method in METHODS:
        for mode in MODES:
            group=[x for x in once if x["method"]==method and x["mode"]==mode]
            if not group:
                continue
            changed=[r for r in group if r["changed"]]
            first.append(dict(method=method,mode=mode,n=len(group),changed=len(changed),
                score=mean(x["score"] for x in group),delta=mean(x["delta"] for x in group),
                changed_delta=mean(x["delta"] for x in changed) if changed else None,
                life_delta=mean(x["life_delta"] for x in group),up=sum(x["improved"] for x in group),
                down=sum(x["worse"] for x in group),loops=sum(x["cycle"] for x in group)))
    table("summary",stats)
    table("reach",growth)
    table("first_summary",first)
    return [x for x in stats if x["letter"]=="all"]


def paired(scores):
    intervals=[]
    pairs=[]
    leave=[]
    def compare(label,terms):
        diff=[]
        for l in LETTERS:
            d=[sum(sign*scores[m+"-"+l,s,k]["food_eaten"] for sign,m,k in terms) for s in SEEDS]
            diff.append(mean(d))
            pairs.append(dict(contrast=label,letter=l,training_seed=NAMES["AS1-"+l],delta=mean(d),
                              up=sum(x>0 for x in d),down=sum(x<0 for x in d),equal=d.count(0)))
        lo,hi=bootstrap(diff,BOOT)
        intervals.append(dict(contrast=label,delta=mean(diff),lo=lo,hi=hi,positive=sum(x>0 for x in diff)))
        for j,l in enumerate(LETTERS):
            leave.append(dict(contrast=label,omitted=l,delta=mean(diff[:j]+diff[j+1:])))
    for m in METHODS:
        for f in ("F0","F3"):
            for i in range(1,4):
                for j in range(i):
                    compare(f"{m} {f} E{i}-E{j}",[(1,m,f"{f}-E{i}"),(-1,m,f"{f}-E{j}")])
        for i in range(1,4):
            compare(f"{m} F3-F0 effect E{i}",[(1,m,f"F3-E{i}"),(-1,m,"F3-E0"),
                                             (-1,m,f"F0-E{i}"),(1,m,"F0-E0")])
    for f in ("F0","F3"):
        for i in range(1,4):
            compare(f"AS2-AS1 {f} effect E{i}",[(1,"AS2",f"{f}-E{i}"),(-1,"AS2",f+"-E0"),
                                                (-1,"AS1",f"{f}-E{i}"),(1,"AS1",f+"-E0")])
    table("pairs",pairs)
    table("intervals",intervals)
    table("leave_one_out",leave)


def analyze(p):
    assert read(ROOT/"verified.json")==dict(new=6000,baseline=2000,once=6000)
    p.stage("aggregation",detail="固定評価・介入条件と回復率")
    scores,once,spatial,ratios=collect(p)
    stats=summaries(scores,once)
    paired(scores)
    p.update(detail="対応差とグラフの作成")
    from .phase110_plots import plots
    plots(scores,stats,spatial,ratios)
