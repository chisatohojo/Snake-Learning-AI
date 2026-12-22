"""Budget-matched comparisons, length-matched exposures and one-step counterfactuals."""
from collections import Counter,defaultdict
from statistics import mean

from matplotlib.figure import Figure
import numpy as np

from .comparison import write_table
from .training_report import style
from .phase100_report import ratio,spatial,summary
from .phase102_report import passes
from .phase103 import PLAN,ROOT,PUBLIC,NAMES,guard,old,read,write_json
from .phase103_analysis import GROUPS,BASE,FIRST,SECOND

COLORS = ("#697d96","#168786","#d36126")
BANDS = old.PLAN["bands"]


def table(name,rows):
    write_table(PUBLIC/name,rows)


def bootstrap(diff,spec=PLAN["bootstrap"]):
    assert len(diff)==5
    draws = np.random.default_rng(spec["seed"]).choice(diff,(spec["draws"],5))
    return np.quantile(draws.mean(axis=1),[.025,.975]).tolist()


def describe(rows):
    result = summary(rows)
    result.update(minimum=min(r["food_eaten"] for r in rows))
    for k in PLAN["reach"]:
        n = sum(r["length"]>=k for r in rows)
        result[f"n{k}"] = n
        result[f"reach{k}"] = n/len(rows)
        if 40<=k<=100:
            result[f"p{k}"] = ratio(n,result[f"n{k-10}"])
    return result


def standardize(groups,low):
    """Match exact pre-action length by minimum observed exposure on common support."""
    support = set.intersection(*(set(x) for x in groups.values()))
    n = sum(min(x[l]["steps"] for x in groups.values()) for l in sorted(support) if l>=low)
    for group in groups:
        totals = Counter()
        for l in sorted(support):
            if l<low:
                continue
            w = min(x[l]["steps"] for x in groups.values())
            row = groups[group][l]
            for f in ("tail","split","free","lost","avoidable","forced"):
                totals[f] += row.get(f,0)*w/row["steps"]
        yield dict(group=group,minimum=low,common=n,tail=ratio(totals["tail"],n),
                   split=ratio(totals["split"],n),free=ratio(totals["free"],n),
                   lost_1k=ratio(totals["lost"]*1000,n),
                   collisions_1k=ratio((totals["avoidable"]+totals["forced"])*1000,n))


def historical(group):
    return ROOT


def comparisons(groups=GROUPS,archive=historical,emit=table,plan=PLAN,expected=36.714):
    fixed,stats,bands,paired,ci = [],[],[],[],[]
    lengths = {g:defaultdict(Counter) for g in groups}
    for g in groups:
        records = []
        for name in NAMES:
            d = read(archive(g)/name/(g+".json"))
            fixed.extend(d["fixed"])
            records.extend(d["bands"])
        for length in records:
            for k,v in length.items():
                if k not in ("name","seed","length"):
                    lengths[g][length["length"]][k] += v
        for label in ["all",*NAMES]:
            rows = [r for r in fixed if r["group"]==g and (label=="all" or r["train_seed"]==NAMES[label])]
            assert len(rows)==(500 if label=="all" else 100)
            info = describe(rows)
            stats.append(dict(group=g,label=label,**info))
            pool = [r for r in records if label in ("all",r["name"])]
            for lo,hi in [(3,10),*((l,l+10) for l in range(10,80,10)),(80,401),
                          (30,401),(40,401),(50,401),(60,401),(70,401),(3,401)]:
                summary_ = spatial([r for r in pool if lo<=r["length"]<hi],"all")
                if (lo,hi)==(3,401):
                    assert all(summary_[k]==info[k] for k in ("steps","avoidable","forced"))
                bands.append(dict(group=g,label=label,**dict(summary_,band=f"{lo}+" if hi==401 else f"{lo}-{hi-1}")))
    lookup = {(r["group"],r["label"]):r for r in stats}
    assert lookup[groups[0],"all"]["score"]==expected and lookup[FIRST,"all"]["score"]==39.410
    assert lookup[FIRST,"all"]["forced"]==461
    for ref in (groups[-2],groups[0]):
        deltas = []
        for name,seed in NAMES.items():
            left,right = lookup[groups[-1],name],lookup[ref,name]
            values = {k:left[k]-right[k] for k in ("score","survival","efficiency","reach40","reach50",
                                                    "reach60","body","wall","loop","occupancy","forced")}
            deltas.append(values)
            paired.append(dict(reference=ref,trial=name,seed=seed,old=right["score"],new=left["score"],**values))
        for key in deltas[0]:
            d = [r[key] for r in deltas]
            low,high = bootstrap(d,plan["bootstrap"])
            ci.append(dict(reference=ref,metric=key,delta=mean(d),positive=sum(x>0 for x in d),low=low,high=high))
    adjusted = [row for k in (30,40,50,60,70) for row in standardize(lengths,k)]
    if len(groups)>3:
        # A smaller Base maximum must not silently remove the long AS1 tails.
        for match in (groups[1:],groups[-2:]):
            adjusted.extend(dict(row,scope="/".join(match)) for k in (40,50,60,70)
                            for row in standardize({g:lengths[g] for g in match},k))
        adjusted = [dict(scope="/".join(groups),**r) if "scope" not in r else r for r in adjusted]
    ref = read(old.PUBLIC/"references.json")
    for r in read(old.PUBLIC/"summary.json"):
        if r["label"]=="all":
            ref.append(dict(category="1M",name=r["group"],n=r["n"],score=r["score"],median=r["median"],
                            maximum=r["maximum"],survival=r["survival"]))
    for stem,rows in (("fixed",fixed),("summary",stats),("escape",bands),("pairs",paired),
                      ("intervals",ci),("standardized",adjusted),("references",ref)):
        emit(stem,rows)
    return fixed,stats,bands


def food(groups=(FIRST,SECOND),archive=historical,emit=table):
    data,outcomes,sample,weighted = [],[],[],[]
    for group in groups:
        events,arms = [],[]
        for name in NAMES:
            d = read(archive(group)/name/(group+".json"))
            events.extend(dict(trial=name,**r) for r in d["events"])
            # Archived 1M branches predate the cycle-origin flag. Join to the
            # replayed event at exactly the same decision for both horizons.
            lookup = {(e["seed"],e["i"]):e for e in d["events"]}
            for r in d["branches"]:
                event = lookup[r["seed"],r["i"]]
                assert all(event[k]==r[k] for k in ("a","b","band","unique","taken"))
                arms.append(dict(r,group=group,precycle=event["precycle"]))
        sample.extend(arms)
        sizes = Counter((e["trial"],e["band"]) for e in events if e["unique"] and not e["taken"])
        counts = Counter((e["name"],e["band"]) for e in arms)
        limit = old.PLAN["counterfactual"]["max_per_stratum"]
        assert counts=={k:min(v,limit) for k,v in sizes.items()}
        for label in ("all",*NAMES):
            pool = [e for e in events if label in ("all",e["trial"])]
            for k in ("all",*BANDS):
                part = [e for e in pool if k in ("all",e["band"])]
                for mode in ("raw","unique","precycle"):
                    r = passes([e for e in part if mode=="raw" or e[mode]])
                    data.append(dict(group=group,trial=label,band=k,mode=mode,**r,
                                     hit_rate=ratio(r["hit"],r["passed"]),loop_rate=ratio(r["loop"],r["passed"])))
                sub = [r for r in arms if label in ("all",r["name"]) and k in ("all",r["band"])]
                if not sub:
                    continue
                for adjust,results in ((False,outcomes),(True,weighted)):
                    weights = [sizes[r["name"],r["band"]]/counts[r["name"],r["band"]] if adjust else 1 for r in sub]
                    stats = dict(group=group,trial=label,band=k,n=len(sub),population=round(sum(weights)))
                    for f in ("gain","survival","collision","loop","tail_steps"):
                        for arm in ("actual","bite"):
                            stats[arm+"_"+f] = float(np.average([r[arm+"_"+f] for r in sub],weights=weights))
                        stats["delta_"+f] = stats["actual_"+f]-stats["bite_"+f]
                    results.append(stats)
    assert abs(weighted[0]["delta_gain"]+.503287292817677)<1e-8
    emit("passes",data)
    emit("skip_samples",sample)
    emit("skip_raw",outcomes)
    emit("skip_weighted",weighted)
    return data


def followup(arm,required):
    if arm["survival"]>=required or arm["won"]:
        return True
    return False if arm["collision"] else None


def traps(groups=(FIRST,SECOND),archive=historical,emit=table,public=PUBLIC,*,censor=False):
    details,series,earliest = [],[],[]
    for g in groups:
        all_points = []
        for name in NAMES:
            d = read(archive(g)/name/(g+".json"))
            points = {(r["seed"],r["lag"]):r for r in d["points"]}
            assert len(points)*3==len(d["arms"])
            alternatives = defaultdict(list)
            for arm in d["arms"]:
                r = points[arm["seed"],arm["lag"]]
                delta = arm["survival"]-r["lag"]
                tests = {key:followup(arm,r["lag"]+n) if censor else delta>=n
                         for key,n in (("beyond",1),("extra10",10),("extra50",50))}
                if not arm["selected"]:
                    alternatives[arm["seed"],arm["lag"]].append(tests)
                details.append(dict(group=g,trial=name,i=r["i"],length=r["length"],original=r["chosen"],
                                    extension=delta,**tests,
                                    gain_delta=arm["gain"]-r["actual_gain"],**arm))
            if censor:
                for key,r in points.items():
                    a,b = alternatives[key]
                    for metric in a:
                        values = (a[metric],b[metric])
                        r[metric] = True if any(values) else None if None in values else False
            all_points.extend(dict(trial=name,**r) for r in points.values())
            for fix in d["fixed"]:
                if not fix["forced"]:
                    continue
                subset = [r for (seed,lag),r in points.items() if seed==fix["seed"]]
                earliest.append(dict(group=g,trial=name,seed=fix["seed"],length=fix["length"],
                                     **{k:min((r["lag"] for r in subset if r[k]),default=None)
                                        for k in ("safe_alt","beyond","extra10","extra50")}))
        for label in ("all",*NAMES):
            for lag in PLAN["lags"]:
                rows = [r for r in all_points if r["lag"]==lag and label in ("all",r["trial"])]
                counts = {k:sum(bool(r[k]) for r in rows) for k in ("safe_alt","beyond","extra10","extra50")}
                valid = {k:sum(r[k] is not None for r in rows) for k in counts}
                series.append(dict(group=g,trial=label,lag=lag,n=len(rows),**counts,
                                   **{k+"_n":v for k,v in valid.items()},
                                   **{k+"_rate":ratio(v,valid[k]) for k,v in counts.items()},
                                   **{k:mean(r[k] for r in rows) if rows else None for k in
                                      ("free","safe","tail","split","extension","gain_delta")}))
    emit("trap_windows",series)
    emit("closest_escape",earliest)
    # Full branch rows are local. Publish a compact CSV with every decision.
    from .training_report import write_csv
    write_csv(public/"trap_arms.csv",details)
    return series

def moving(curve,window):
    for i,r in enumerate(curve):
        r["moving"] = mean(x["score"] for x in curve[i+1-window:i+1]) if i+1>=window else None


def learning(run=None,emit=table,previous=old.PUBLIC):
    from .phase103 import RUN
    run = run or RUN
    start,stop = run.start,run.stop
    dev = [r for r in read(previous/"development.json") if r["group"]=="AS1"]
    probes = [r for r in read(previous/"stability.json") if r["name"].startswith("AS1")]
    logs,costs,failures = [],[],[]
    for name in NAMES:
        path = run.root/name
        seconds = 0.
        for step in run.steps:
            data = read(path/f"dev-{step}.json")
            seconds += data["seconds"]
            rows = data["rows"]
            assert len(rows)==50
            dev.append(dict(group="AS1",name=name,step=step,n=len(rows),score=mean(r["food_eaten"] for r in rows),
                            survival=mean(r["survival_steps"] for r in rows)))
            probes.append(read(path/f"probe-{step}.json"))
        blocks = [read(path/f"log-{s}.json") for s in range(start+10000,stop+1,10000)]
        for r in blocks:
            r["terminal_fraction"] = 1-r["valid"]/(64*r["attempts"])
        logs.extend(blocks)
        end = blocks[-1]
        saved = read(path/"finished.json")
        assert saved["attempts"]==1+(stop-10000)//4 and saved["updates"]==end["updates"]
        train = sum(r["seconds"] for r in blocks)
        costs.append(dict(name=name,seconds=train,rate=(stop-start)/train,updates=end["updates"],
                          inference=3*sum(r["greedy"] for r in blocks),
                          teacher=192*sum(r["attempts"]-r["skipped"] for r in blocks),
                          valid=sum(r["valid"] for r in blocks),skipped=saved["skipped"],
                          dev_s=seconds,save_s=sum(r["save_s"] or 0 for r in blocks),
                          fixed_s=read(path/"fixed.json")["seconds"],repeat_s=read(path/"reproduced.json")["seconds"],
                          rss=max(r["rss_mib"] for r in blocks),vram=max(r["vram_used_mib"] for r in blocks),
                          commit_min=min(r["min_commit_mib"] for r in blocks)))
        tail = probes[-3:]
        failures.append(dict(name=name,inactive=all(r["inactive"] for r in tail),
                             single=all(r["single"] for r in tail),
                             failed=mean(r["food_eaten"] for r in read(path/"fixed.json")["rows"])<1,
                             nonfinite=not np.isfinite([[r["grad"],r["loss"],r["prediction"]] for r in blocks]).all()))
    curve,thresholds = [],[]
    for step in range(100000,stop+1,100000):
        rows = [r for r in dev if r["step"]==step]
        assert len(rows)==5
        curve.append(dict(step=step,score=mean(r["score"] for r in rows),
                          survival=mean(r["survival"] for r in rows)))
    window = run.plan.get("moving_window")
    if window:
        moving(curve,window)
    for k in run.plan["thresholds"]:
        thresholds.append(dict(score=k,first=next((r["step"] for r in curve if r["score"]>=k),None)))
        if window:
            thresholds[-1]["first_moving"] = next((r["step"] for r in curve
                                                    if r["moving"] is not None and r["moving"]>=k),None)
    for stem,rows in (("development",dev),("curve",curve),("thresholds",thresholds),("training",logs),
                      ("stability",probes),("runtime",costs),("failures",failures)):
        emit(stem,rows)
    return dev,curve,probes,costs


def plots(fixed,stats,bands,food_rows,traps_,dev,curve,probes,costs,*,public=PUBLIC,groups=GROUPS,colors=COLORS):
    def panels(a,b):
        fig = Figure(figsize=(12,4.8),layout="constrained")
        x,y = fig.subplots(1,2)
        style(x,a)
        style(y,b)
        return fig,x,y

    def save(fig,key):
        fig.savefig(public/(key+".png"),dpi=145)

    fig,x,y = panels("AS1 development  /  5 runs × 50 episodes","Fixed score distribution  /  500 each")
    for name in NAMES:
        rows = sorted((r for r in dev if r["name"]==name),key=lambda r:r["step"])
        x.plot(range(1,len(curve)+1),[r["score"] for r in rows],color="#abc6c7",lw=1)
    x.plot(range(1,len(curve)+1),[r["score"] for r in curve],"o-",color=COLORS[1],label="Mean")
    if "moving" in curve[0]:
        x.plot(range(1,len(curve)+1),[r["moving"] for r in curve],color="#b74921",label="Trailing 3")
        x.axvline(20,color="#93a6ae",ls="--")
        x.legend(frameon=False)
    x.axvline(10,color="#93a6ae",ls="--")
    x.set_xlabel("Real transitions (100k)")
    for g,c in zip(groups,colors):
        y.step(sorted(r["food_eaten"] for r in fixed if r["group"]==g),np.arange(1,501)/5,color=c,label=g)
    y.set(xlabel="Food eaten",ylabel="Cumulative %")
    y.legend(frameon=False)
    save(fig,"learning")
    fig,x,y = panels("Fixed scores by training seed","Probability of reaching length  /  %")
    for g,c in zip(groups,colors):
        values = [r for r in stats if r["group"]==g]
        x.plot(list("ABCDE"),[r["score"] for r in values[1:]],"o-",label=g,color=c)
        y.plot(PLAN["reach"][:8],[values[0][f"reach{k}"]*100 for k in PLAN["reach"][:8]],"o-",color=c)
    x.legend(frameon=False)
    save(fig,"fixed")
    fig,x,y = panels("Lost tail paths per 1,000 decisions","Collisions per 1,000 decisions")
    for g,c in zip(groups,colors):
        rows = [r for r in bands if r["group"]==g and r["label"]=="all" and r["band"]!="3+" and
                (r["band"]=="80+" or "-" in r["band"])]
        for ax,k in ((x,"lost_1k"),(y,"collisions_1k")):
            ax.plot([r["band"] for r in rows],[r[k] for r in rows],"o-",label=g,color=c)
            ax.tick_params(axis="x",rotation=35)
    x.legend(frameon=False)
    save(fig,"escape")
    fig,x,y = panels("Alternative survived past original collision  /  %","Skipped food by length  /  distinct states, %")
    for g,c in zip(groups[1:],colors[1:]):
        series = [r for r in traps_ if r["group"]==g and r["trial"]=="all"]
        for k,ls in (("beyond","-"),("extra10","--"),("extra50",":")):
            x.plot([str(r["lag"]) for r in series],[None if r[k+"_rate"] is None else r[k+"_rate"]*100 for r in series],label=g+" "+k,color=c,ls=ls)
        values = [r for r in food_rows if r["group"]==g and r["trial"]=="all" and r["band"]!="all" and r["mode"]=="unique"]
        y.plot(["3–9","10s","20s","30s","40s","50s","60+"],
               [100*r["rate"] if r["rate"] is not None else None for r in values],"o-",label=g,color=c)
    x.set_xlabel("Decisions before collision action")
    x.legend(frameon=False,fontsize=8)
    y.legend(frameon=False)
    save(fig,"decisions")
    fig,x,y = panels("AS1 training  /  steps per second","Hidden layer activation  /  %")
    x.bar(list("ABCDE"),[r["rate"] for r in costs],color=COLORS[1])
    for name in NAMES:
        rows = sorted((r for r in probes if r["name"]==name),key=lambda r:r["step"])
        y.plot(range(1,len(curve)+1),[r["activation"]*100 for r in rows],label=name)
    y.set_xlabel("Real transitions (100k)")
    y.legend(frameon=False,ncol=2)
    save(fig,"performance")


def publish(p):
    p.stage("aggregation",detail="試行対応差・体長構成調整・分岐集計")
    guard(p,1024)
    PUBLIC.mkdir(exist_ok=True)
    write_json(PUBLIC/"design.json",read(ROOT/"design.json"))
    plots(*comparisons(),food(),traps(),*learning())
