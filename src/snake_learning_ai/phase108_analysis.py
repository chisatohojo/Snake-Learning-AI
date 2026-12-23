"""Episode-weighted descriptions and paired training-seed comparisons."""
from statistics import mean, median, stdev

import numpy as np

from . import phase102, phase103, phase104, phase106, phase107
from . import phase107_analysis as prior
from .comparison import write_table
from .phase103 import guard, load_protocol, read, replace_result
from .phase103_report import bootstrap, moving
from .phase106 import MODES, SEEDS
from .phase106_analysis import ratio
from .phase107_analysis import LETTERS
from .phase108 import ROOT, PUBLIC, NAMES, PLAN, START, STOP, STEPS
from .phase108_eval import AGES, METHODS, records, location, audit_previous
from .phase108_branch import aggregate_branches


def table(key,rows):
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def check_archive(data):
    previous=read(phase107.PUBLIC/"fixed.json")
    assert len(previous)==8000
    for r in previous:
        assert r==data[r["method"],r["m"],r["mode"],r["trial"][-1],r["seed"]]
    assert audit_previous()==read(ROOT/"prior.json")


def conditionals(data,stats,space,*,plan=PLAN,output=table):
    rate=[]
    for r in stats:
        method,m,f,s=[r[k] for k in ("method","m","mode","letter")]
        group=[x for (a,b,c,d,_),x in data.items() if (a,b,c)==(method,m,f) and s in ("all",d)]
        r["ge90"]=sum(x["food_eaten"]>=90 for x in group)
        r["ge90_rate"]=r["ge90"]/len(group)
        r["again_rate"]=ratio(r["again"],r["escapes"])
        r["loss_1k"]=next(x["loss_1k"] for x in space if (x["method"],x["m"],x["mode"],x["letter"])==
                          (method,m,f,s) and not x["matched"] and x["band"]=="all")
        prev=r["n"]
        for length in plan["reach"]:
            if f"n{length}" not in r:
                r[f"n{length}"]=sum(x["length"]>=length for x in group)
                r[f"reach{length}"]=ratio(r[f"n{length}"],r["n"])
                r[f"conditional{length}"]=ratio(r[f"n{length}"],prev)
            hits=r[f"n{length}"]
            rate.append(dict(method=method,m=m,mode=f,letter=s,length=length,n=hits,previous=prev,
                             reach=hits/r["n"],conditional=ratio(hits,prev)))
            prev=hits
    output("conditional",rate)
    output("summary",stats)


def paired(data,*,plan=PLAN,ages=AGES,output=table):
    pairs,intervals,sensitivity=[],[],[]
    def comparison(a,b):
        method,m,f=a
        other,k,g=b
        label=f"{method}-{m}M-{f} minus {other}-{k}M-{g}"
        delta=[]
        for s in LETTERS:
            diff=[data[a+(s,i)]["food_eaten"]-data[b+(s,i)]["food_eaten"] for i in SEEDS]
            delta.append(mean(diff))
            pairs.append(dict(contrast=label,letter=s,seed=NAMES["AS2-"+s],
                              delta=mean(diff),contribution=mean(diff)/5,
                              up=sum(x>0 for x in diff),down=sum(x<0 for x in diff),equal=diff.count(0)))
        lo,hi=bootstrap(delta,plan["bootstrap"])
        intervals.append(dict(contrast=label,delta=mean(delta),lo=lo,hi=hi,positive=sum(x>0 for x in delta)))
        for j,s in enumerate(LETTERS):
            sensitivity.append(dict(contrast=label,omitted=s,delta=mean(delta[:j]+delta[j+1:])))
    for f in MODES:
        for m in ages:
            comparison(("AS2",m,f),("AS1",m,f))
            for method in METHODS:
                if m>1:
                    comparison((method,m,f),(method,m-1,f))
                if f!="F0":
                    comparison((method,m,f),(method,m,"F0"))
    output("pairs",pairs)
    output("intervals",intervals)
    output("leave_one_out",sensitivity)


def cycle_changes(data,cycles,*,reader=records,budgets=(2,3),output=table):
    for c in cycles:
        t=reader(c["m"],c["trial"],c["seed"])[c["mode"]][0]
        x=t[c["start"]:c["revisit"]]
        gaps=np.diff(np.sort(x["q"],axis=1)[:,1:],axis=1)
        c.update(food_opportunities=int((x["reward"]==1).any(axis=1).sum()),
                 gap_mean=float(gaps.mean()),gap_min=float(gaps.min()),gap_max=float(gaps.max()))
    output("cycles",cycles)
    changes=[]
    for method in METHODS:
        for letter in ("all",*LETTERS):
            by=[[],[],[],[]]
            for l in (LETTERS if letter=="all" else letter):
                for seed in SEEDS:
                    a,b=(data[method,m,"F0",l,seed] for m in budgets)
                    group=int(bool(a["cycles"]))*2+int(bool(b["cycles"]))
                    by[group].append(b["food_eaten"]-a["food_eaten"])
            for label,diff in zip(("neither","new","resolved","both"),by,strict=True):
                changes.append(dict(method=method,letter=letter,status=label,n=len(diff),
                                    delta=mean(diff) if diff else None,
                                    contribution=sum(diff)/sum(map(len,by))))
    output("cycle_changes",changes)


def source(method,step):
    if step<=phase102.LIMIT:
        return phase102.ROOT
    if method=="AS1":
        return phase103.ROOT if step<=START else phase104.ROOT
    return phase107.ROOT if step<=START else ROOT


def describe(group):
    scores=[r["food_eaten"] for r in group]
    return dict(n=len(group),score=mean(scores),median=median(scores),maximum=max(scores),
                survival=mean(x["survival_steps"] for x in group),loops=sum(bool(x["loop"]) for x in group),
                loop_rate=mean(bool(x["loop"]) for x in group))


def development(p,*,stop=STOP,folder_for=source,output=table):
    dev,curve,thresholds=[],[],[]
    for method in METHODS:
        rows=[]
        for step in range(100000,stop+1,100000):
            guard(p,256)
            trials=[]
            group=[]
            for s in LETTERS:
                trial=method+"-"+s
                sample=read(folder_for(method,step)/trial/f"dev-{step}.json")["rows"]
                assert [r["seed"] for r in sample]==list(load_protocol().seeds("development"))
                row=describe(sample)
                trials.append(row["score"])
                dev.append(dict(method=method,trial=trial,step=step,**row))
                group.extend(sample)
            rows.append(dict(method=method,step=step,**describe(group),sd=stdev(trials)))
        moving(rows,3)
        curve.extend(rows)
        for level in PLAN["thresholds"]:
            thresholds.append(dict(method=method,level=level,**{
                k:next((x["step"] for x in rows if x[k] is not None and x[k]>=level),None)
                for k in ("score","moving")}))
    output("development",dev)
    output("curve",curve)
    output("thresholds",thresholds)
    return curve


def stability(*,start=START,stop=STOP,steps=STEPS,folder_for=source,output=table):
    logs,runtimes,probes=[],[],[]
    for method in METHODS:
        for letter in LETTERS:
            trial=method+"-"+letter
            folder=folder_for(method,stop)/trial
            assert read(folder/"verified.json")["exact"]
            models=list((folder/"models").glob("*.pt"))
            ckpts=list((folder/"checkpoints").glob("*.pt"))
            assert len(models)==10 and len(ckpts)==2
            probes.extend(read(folder/f"probe-{step}.json") for step in steps)
            trial_rows=[read(folder/f"log-{step}.json") for step in range(start+10000,stop+1,10000)]
            logs.extend(trial_rows)
            seconds=sum(r["seconds"] for r in trial_rows)
            runtimes.append(dict(trial=trial,method=method,seconds=seconds,speed=1e6/seconds,
                dev=sum(read(folder/f"dev-{s}.json")["seconds"] for s in steps),
                save=sum(x["save_s"] or 0 for x in trial_rows),loss=mean(x["loss"] for x in trial_rows),
                grad=mean(x["grad"] for x in trial_rows),vram=max(x["vram_used_mib"] for x in trial_rows),
                rss=max(x["rss_mib"] for x in trial_rows),min_commit=min(x["min_commit_mib"] for x in trial_rows),
                updates=trial_rows[-1]["updates"],model_bytes=sum(x.stat().st_size for x in models),
                checkpoint_bytes=sum(x.stat().st_size for x in ckpts)))
    output("training",logs)
    output("runtime",runtimes)
    output("stability",probes)
    return runtimes


def analyze(p):
    p.stage("aggregation",detail="固定12,000件・体長別の退路と順序入力")
    assert read(ROOT/"fixed-verified.json")==dict(exact=2000)
    def output(key,rows):
        if key not in ("cycles","summary"):
            table(key,rows)
    data,cycles,(space,order,release)=prior.collect(p,ages=AGES,output=output,folder=location,reader=records)
    check_archive(data)
    stats=prior.summary(data,cycles,ages=AGES,output=output)
    conditionals(data,stats,space)
    paired(data)
    cycle_changes(data,cycles)
    branches=aggregate_branches(data,table)
    p.stage("aggregation",detail="開発評価・学習速度・比較グラフ")
    curves=development(p)
    runtimes=stability()
    from .phase108_plots import plots
    plots(curves,runtimes,stats,data,space,order,branches)
