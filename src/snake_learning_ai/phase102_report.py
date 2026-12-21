"""Phase 10.2 paired comparisons. Training replication is at seed level."""
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .phase100 import PUBLIC as OLD
from .phase100_report import ratio, spatial, summary
from .phase102 import PLAN, PUBLIC, ROOT, SEEDS, TRIALS, guard, read, write_json
from .training_report import style

GROUPS = ("Base","Order","AS1","AS2")
BANDS = PLAN["bands"]
COLORS = ("#738295","#925790","#006e86","#d2611d")
PAIRS = (("AS2","AS1"),("AS1","Base"),("AS2","Order"))


def table(stem,rows):
    if rows:
        write_table(PUBLIC/stem,rows)
    else:
        write_json(PUBLIC/(stem+".json"),[])


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def bootstrap(values):
    spec = PLAN["bootstrap"]
    assert len(values)==5
    sample = np.random.default_rng(spec["seed"]).choice(values,(spec["draws"],5))
    return np.quantile(sample.mean(1),[.025,.975]).tolist()


def stats(rows):
    out = summary(rows)
    out["minimum"] = min(r["food_eaten"] for r in rows)
    for k in PLAN["reach"]:
        out[f"n{k}"] = n = sum(r["length"]>=k for r in rows)
        out[f"reach{k}"] = n/len(rows)
    out["p50_40"] = ratio(out["n50"],out["n40"])
    out["p60_50"] = ratio(out["n60"],out["n50"])
    return out


def passes(events):
    lost = [e for e in events if not e["taken"]]
    delays = [e["delay"] for e in lost if e["delay"] is not None]
    return dict(opportunities=len(events),taken=len(events)-len(lost),passed=len(lost),
                rate=ratio(len(lost),len(events)),later=len(delays),
                delay=mean(delays) if delays else None,median_delay=median(delays) if delays else None,
                hit=sum(e["collision"] for e in lost),loop=sum(e["cycle"] for e in lost))


def pass_rows(group,label,step,events,split):
    for unique in (False,True):
        pool = [e for e in events if not unique or e["unique"]]
        for k in ["all",*BANDS]:
            yield dict(group=group,label=label,split=split,step=step,unique=unique,band=k,
                       **passes([e for e in pool if k=="all" or e["band"]==k]))


def per_trial(name):
    group = name[:3]
    label = name[-1]
    base = ROOT/name
    rows = read(base/"fixed.json")["rows"]
    fixed = []
    for r in rows:
        assert len(r["actions"]) == r["steps"]
        fixed.append(dict(group=group,policy=name,train_seed=SEEDS[label],changed=0,
                          steps_per_food=ratio(r["steps"],r["food_eaten"]),
                          avoidable=r["counts"]["avoidable"],forced=r["counts"]["forced"],
                          **{k:v for k,v in r.items() if k not in ("counts","actions")}))
    return fixed


def compare():
    keys = ("group policy train_seed seed food_eaten length occupancy steps survival_steps "
            "end_reason won loop steps_per_food avoidable forced changed").split()
    fixed = [r for r in read(OLD/"fixed.json") if r["evaluation"]=="M0"]
    for name in TRIALS:
        fixed.extend(per_trial(name))
    assert len(fixed)==2000
    table("fixed",[{k:r[k] for k in keys} for r in fixed])
    summaries,escapes,misses,windows,branches = [],[],[],[],[]
    for group,prefix in zip(GROUPS,("Wide","Order","AS1","AS2"),strict=True):
        bands,events,loss = [],[],[]
        for label in SEEDS:
            name = prefix+"-"+label
            data = read(ROOT/name/"analysis.json" if group.startswith("AS") else ROOT/(name+".json"))
            bands.extend(data["bands"])
            branches.extend(data.get("branches",[]))
            events.extend(dict(label=label,**e) for e in data["events"])
            loss.extend(data["windows"])
        for lag in (0,1,3,5,10,20):
            for k in ("all","40+"):
                w = [r for r in loss if r["lag"]==lag and (k=="all" or r["final_length"]>=40)]
                windows.append(dict(group=group,lag=lag,final_length=k,n=len(w),
                                    **{key:mean(r[key] for r in w) if w else None
                                       for key in ("free","tail","safe","split")}))
        for label in ["all",*SEEDS]:
            rows = [r for r in fixed if group==r["group"] and label in ("all",r["policy"][-1])]
            assert len(rows)==(500 if label=="all" else 100)
            assert {r["seed"] for r in rows}==set(range(2000000,2000100))
            subset = [b for b in bands if label in ("all",b["name"][-1])]
            s = stats(rows)
            summaries.append(dict(group=group,label=label,**s))
            for k in [*BANDS,"30+","40+","all"]:
                sp = (dict(spatial([b for b in subset if b["length"]>=40],"all"),band=k)
                      if k=="40+" else spatial(subset,k))
                if k=="all":
                    assert all(sp[f]==s[f] for f in ("avoidable","forced","steps"))
                escapes.append(dict(group=group,label=label,**sp))
            pool = [e for e in events if label in ("all",e["label"])]
            assert sum(e["taken"] for e in pool)==sum(r["food_eaten"] for r in rows)
            misses.extend(pass_rows(group,label,1000000,pool,"fixed"))
    assert summaries[0]["score"]==32.014 and summaries[6]["score"]==30.788
    for key,data in (("summary",summaries),("escape",escapes),("before_trap",windows),
                     ("passes",misses),("branches",branches)):
        table(key,data)
    paired(summaries,escapes)
    branch_stats(branches,misses)
    return fixed,summaries,escapes,misses


def reweight(rows,misses):
    """Undo unequal sampling fractions for distinct skip events. Not a policy estimate."""
    weighted = []
    for m in ("AS1","AS2"):
        strata = {(r["label"],r["band"]):r["passed"] for r in misses
                  if r["unique"] and r["group"]==m and r["label"]!="all"
                  and r["band"]!="all" and r["passed"]}
        for label in [*SEEDS,"all"]:
            sample = []
            for (letter,k),n in strata.items():
                if label not in ("all",letter):
                    continue
                sub = [r for r in rows if r["name"]==m+"-"+letter and r["band"]==k]
                assert len(sub)==min(n,PLAN["counterfactual"]["max_per_stratum"])
                sample.extend((n/len(sub),r) for r in sub)
            if not sample:
                continue
            total = sum(w for w,r in sample)
            result = dict(group=m,label=label,sampled=len(sample),distinct=round(total))
            for f in ("gain","survival","collision","loop","tail_steps"):
                for arm in ("actual","bite"):
                    result[arm+"_"+f] = sum(w*r[arm+"_"+f] for w,r in sample)/total
                result["delta_"+f] = result["actual_"+f]-result["bite_"+f]
            weighted.append(result)
    return weighted


def branch_stats(rows,misses):
    results = []
    for m in ("AS1","AS2"):
        for label in ["all",*SEEDS]:
            for k in ["all",*BANDS]:
                pool = [r for r in rows if r["name"][:3]==m and label in ("all",r["name"][-1])
                        and k in ("all",r["band"])]
                if not pool:
                    continue
                stats_ = {}
                for x in ("actual","bite"):
                    for f in ("q","gain","survival","collision","loop","tail_steps","won"):
                        stats_[x+"_"+f] = mean(r[x+"_"+f] for r in pool)
                    stats_[x+"_tail_rate"] = ratio(stats_[x+"_tail_steps"],stats_[x+"_survival"])
                for f in ("gain","survival","tail_steps"):
                    diffs = [r["actual_"+f]-r["bite_"+f] for r in pool]
                    stats_[f+"_better"] = sum(d>0 for d in diffs)
                    stats_[f+"_worse"] = sum(d<0 for d in diffs)
                results.append(dict(group=m,label=label,band=k,n=len(pool),**stats_))
    table("branch_summary",results)
    table("branch_weighted",reweight(rows,misses))


def paired(summaries,escapes):
    raw,ci,adjusted = [],[],[]
    lookup = {(r["group"],r["label"]):r for r in summaries}
    space = {(r["group"],r["label"],r["band"]):r for r in escapes}
    for a,b in PAIRS:
        diffs = []
        for k,seed in SEEDS.items():
            x,y = lookup[a,k],lookup[b,k]
            d = {f:x[f]-y[f] for f in ("score","survival","efficiency","reach40","reach50",
                                        "reach60","loop","body","wall","occupancy")}
            for f in ("tail_rate","lost_1k","collisions_1k"):
                d[f] = space[a,k,"30+"][f]-space[b,k,"30+"][f]
            raw.append(dict(pair=a+"-"+b,letter=k,seed=seed,left=x["score"],right=y["score"],**d))
            diffs.append(d)
        for f in diffs[0]:
            values = [d[f] for d in diffs]
            low,high = bootstrap(values)
            ci.append(dict(pair=a+"-"+b,metric=f,delta=mean(values),positive=sum(v>0 for v in values),
                           low=low,high=high))
    for start in (30,40):
        for k in [*SEEDS,"all"]:
            weights = {l:min(space[g,k,l]["steps"] for g in GROUPS) for l in BANDS if l>=start}
            n = sum(weights.values())
            for g in GROUPS:
                fields = {f:ratio(sum(w*space[g,k,l][f] for l,w in weights.items() if w),n)
                          for f in ("tail_rate","split_rate","free_mean","lost_1k","collisions_1k")}
                adjusted.append(dict(group=g,label=k,start=start,common=n,
                                     **{f"n{l}":weights.get(l,0) for l in BANDS[3:]},**fields))
    table("pairs",raw)
    table("bootstrap",ci)
    table("standardized",adjusted)

def learning():
    dev = read(OLD/"development.json")
    logs,probes,details,costs,food,unstable = [],[],[],[],[],[]
    for name in TRIALS:
        path = ROOT/name
        group = name[:3]
        elapsed = 0.
        times = []
        for step in range(10000,1000001,10000):
            r = read(path/f"log-{step}.json")
            r.update(terminal_fraction=1-r["valid"]/(64*r["attempts"]))
            logs.append(r)
            times.append(r)
            if step%100000:
                continue
            d = read(path/f"dev-{step}.json")
            rows = d["rows"]
            assert len(rows)==50 and [row["seed"] for row in rows]==list(range(1000000,1000050))
            elapsed += d["seconds"]
            dev.append(dict(group=group,name=name,step=step,n=len(rows),score=mean(row["food_eaten"] for row in rows),
                            survival=mean(row["survival_steps"] for row in rows)))
            analysis = read(path/f"probe-{step}.json")
            probes.append(analysis["probe"])
            food.extend(pass_rows(group,name[-1],step,analysis["events"],"dev"))
        assert times[-1]["updates"]==247501
        last = probes[-3:]
        unstable.append(dict(name=name,inactive=all(r["inactive"] for r in last),
                             single=all(r["single"] for r in last),
                             nonfinite=not all(np.isfinite([r["loss"],r["grad"],r["prediction"]]).all() for r in times),
                             max_grad=max(r["grad"] for r in times)))
        detail = dict(name=name,seconds=sum(r["seconds"] for r in times),
                      dev_s=elapsed,save_s=sum(r["save_s"] or 0 for r in times),
                      calls=sum(r["greedy"] for r in times),updates=times[-1]["updates"],
                      valid=sum(r["valid"] for r in times),min_commit=min(min(r["min_commit_mib"],r["commit_free_mib"]) for r in times),
                      rss=max(r["rss_mib"] for r in times),vram=max(r["vram_used_mib"] for r in times))
        details.append(detail)
    assert not any(r["nonfinite"] for r in unstable)
    prior = csv_rows("docs/phase4-results/performance.csv")
    for letter in SEEDS:
        base = next(r for r in prior if r["trial"]=="Wide-"+letter)
        order = next(r for r in read(OLD/"runtime.json") if r["name"]=="Order-"+letter)
        a,b = [r for r in details if r["name"][-1]==letter]
        assert a["calls"]==b["calls"]
        for g,r in zip(GROUPS,(base,order,a,b),strict=True):
            count = a["calls"]
            seconds = float(r["seconds"])
            updates = int(r["updates"])
            costs.append(dict(group=g,label=letter,seconds=seconds,speed=1000000/seconds,updates=updates,
                              greedy_calls=count,source="measured" if g.startswith("AS") else "same exploration stream",
                              inference_values=3*count,teacher_values=3*64*updates,
                              inference_boards=count*(3 if g.startswith("AS") else 1),
                              online_next_boards=64*updates*(3 if g.startswith("AS") else 1)))
    curves,thresholds = [],[]
    for g in GROUPS:
        for step in range(100000,1000001,100000):
            at = [r for r in dev if r["group"]==g and r["step"]==step]
            assert len(at)==5
            curves.append(dict(group=g,step=step,score=mean(r["score"] for r in at),
                               survival=mean(r["survival"] for r in at)))
        for threshold in (5,10,20,30,40,50,60):
            first = next((r["step"] for r in curves if r["group"]==g and r["score"]>=threshold),None)
            thresholds.append(dict(group=g,threshold=threshold,first=first))
    for stem,rows in (("development",dev),("curves",curves),("thresholds",thresholds),("stability",probes),
                      ("training",logs),("runtime",details),("costs",costs),("failures",unstable),
                      ("development_passes",food)):
        table(stem,rows)
    return curves,food,costs,probes


def references():
    rows = [dict(category="Longer DDQN",name=r["method"],n=r["episodes"],score=r["score_mean"],
                 median=r["score_median"],maximum=r["score_max"],survival=r["survival_mean"])
            for r in read(Path("docs/phase9_0_1-results/comparison.json"))
            if r["mode"]=="M0" and r["transitions_per_trial"]>1000000]
    for r in csv_rows("docs/phase1-results/summary.csv")[2:]:
        rows.append(dict(category="Rule",name=r["policy"]+" "+r["name"],n=int(r["episodes"]),
                         score=float(r["score_mean"]),median=float(r["score_median"]),
                         maximum=int(r["score_max"]),survival=float(r["survival_steps_mean"])))
    assert len(rows)==8
    table("references",rows)


def figures(fixed,summaries,escapes,misses,curves,food,costs,probes):
    def chart(titles):
        fig = Figure(figsize=(12,4.8),layout="constrained")
        axes = fig.subplots(1,2)
        for ax,title in zip(axes,titles,strict=True):
            style(ax,title)
        return fig,*axes

    def save(fig,stem):
        fig.savefig(PUBLIC/(stem+".png"),dpi=145)

    f,x,y = chart(["Development score  /  250 episodes per point","Fixed score distribution  /  500 per model family"])
    for g,c in zip(GROUPS,COLORS):
        points = [r for r in curves if r["group"]==g]
        x.plot(range(1,11),[r["score"] for r in points],"o-",label=g,color=c)
        vals = sorted(r["food_eaten"] for r in fixed if r["group"]==g)
        y.step(vals,np.arange(1,501)/5,label=g,color=c)
    x.legend(frameon=False)
    x.set_xlabel("Real transitions (100k)")
    y.set(xlabel="Food eaten",ylabel="Cumulative %")
    save(f,"learning")
    f,x,y = chart(["Matched final scores  /  fixed M0","Length reached  /  % of episodes"])
    for g,c in zip(GROUPS,COLORS):
        x.plot(list(SEEDS),[r["score"] for r in summaries if r["group"]==g and r["label"]!="all"],
               "o-",color=c,label=g)
        row = next(r for r in summaries if r["group"]==g and r["label"]=="all")
        y.plot(PLAN["reach"][:6],[100*row[f"reach{k}"] for k in PLAN["reach"][:6]],"o-",color=c)
    x.legend(frameon=False,ncol=2)
    save(f,"scores")
    f,x,y = chart(["Lost tail paths per 1,000 decisions","Static tail connectivity  /  %"])
    for g,c in zip(GROUPS,COLORS):
        sub = [r for r in escapes if r["group"]==g and r["label"]=="all" and r["band"] in BANDS]
        labels = ["3–9","10s","20s","30s","40s","50s","60+"]
        x.plot(labels,[r["lost_1k"] for r in sub],"o-",color=c,label=g)
        y.plot(labels,[100*r["tail_rate"] if r["steps"] else None for r in sub],"o-",color=c)
    x.legend(frameon=False)
    save(f,"escape")
    f,x,y = chart(["Development  /  skipped food, %","Fixed  /  skipped food, %"])
    for j,(g,c) in enumerate(zip(GROUPS,COLORS)):
        if j>=2:
            for unique,mark in ((False,"o-"),(True,"s--")):
                points = []
                for i in range(1,11):
                    sub = [r for r in food if r["band"]=="all" and r["group"]==g and r["unique"]==unique and r["step"]==i*100000]
                    points.append(100*sum(r["passed"] for r in sub)/sum(r["opportunities"] for r in sub))
                x.plot(range(1,11),points,mark,color=c,label=g+(" unique" if unique else " raw"))
        values = [r["rate"]*100 for r in misses if r["label"]=="all" and r["group"]==g and r["band"]=="all"]
        y.bar(np.arange(2)+(j-1.5)*.19,values,.18,color=c,label=g)
    y.set_xticks([0,1],["Raw","Deduplicated"])
    x.set_xlabel("Real transitions (100k)")
    for a in (x,y):
        a.legend(frameon=False)
    save(f,"food")
    f,x,y = chart(["Training seconds  /  1M transitions","Final hidden layer  /  active %"])
    for g,c in zip(GROUPS,COLORS):
        runs = [r["seconds"] for r in costs if r["group"]==g]
        x.bar(g,mean(runs),color=c)
        x.scatter([g]*5,runs,color="#10253b",s=16)
        if g.startswith("AS"):
            y.plot(range(1,11),[100*mean(r["activation"] for r in probes if r["name"][:3]==g and r["step"]==i*100000)
                                for i in range(1,11)],"o-",label=g,color=c)
    y.legend(frameon=False)
    y.set_xlabel("Real transitions (100k)")
    save(f,"performance")


def publish(p):
    p.stage("aggregation",detail="対応 bootstrap と体長構成調整・図表出力")
    guard(p,600)
    PUBLIC.mkdir(exist_ok=True)
    write_json(PUBLIC/"design.json",read(ROOT/"design.json"))
    references()
    figures(*compare(),*learning())
