"""Episode-weighted outcomes, opportunity denominators and five paired training seeds."""
from collections import Counter
from statistics import mean
from time import perf_counter

from .phase121_run import compact
from collections import defaultdict
from .phase122_analysis import CONDITIONS,measures,ratio
from .phase123_analysis import interval
from .phase124_analysis import stats as summary_stats
from .phase127_data import count_decisions
from .phase128_run import (ROOT,PUBLIC,LABELS,ALL,read,table,guarded,path,write_table,save,BANDS,old,sha)

from .phase121_label import replay,masks,NEXT,TURNS

EFFECTS = {"U3-U2":(0,0,-1,1),"U1-U0":(-1,1,0,0),"U2-U1":(0,-1,1,0),
           "U2-U0":(-1,0,1,0),"U3-U0":(-1,0,0,1)}


def stats(group,v):
    result = summary_stats(group,v)
    for n in (*BANDS,150,400):
        reached = sum(g["food_eaten"]+3>=n for g in group)
        result[f"reach_{n}"] = reached/len(group)
        result[f"cases_{n}"] = reached
    return result


def standardize(rows,assist=False,*,methods=ALL,conditions=CONDITIONS):
    """Direct standardization on common support, conditional rates weighted by exposure at risk."""
    aggregate = defaultdict(Counter)
    for row in rows:
        v = aggregate[row["split"],row["mode"],row["method"],row["band"]]
        v.update({k:x for k,x in row.items() if k not in ("split","mode","method","name","seed","band")})
    bands,adjusted = [],[]
    for split,mode in conditions:
        values = {}
        for (s,k,m,b),v in sorted(aggregate.items()):
            if s!=split or k!=mode:
                continue
            rates = ({j+"1k":1000*v[j]/v["steps"] for j in ("total","immediate","retreat")}
                     if assist else measures(v))
            # A missing event counter is a zero count. Only a rate with no
            # denominator is undefined.
            if not assist:
                for field in ("loss","repeat","preventable","ate_loss","recovered","relost",
                              "observed10","observed30","observed50","hit10","hit30","hit50"):
                    v.setdefault(field,0)
            bands.append(dict(split=s,mode=k,method=m,band=b,**v,**rates))
            values[m,b] = v,rates
        for metric in rates:
            exposure = {"recovery_rate":"loss","reloss_rate":"recovered","meal_loss":"meals",
                        "maintained_loss":"maintainable","opportunity_loss":"opportunities",
                        **{f"collision{w}":f"observed{w}" for w in (10,30,50)}}.get(metric,"steps")
            for low in (3,40,60):
                support = [b for b in sorted({j for _,j in values}) if b>=low and
                           all((m,b) in values and values[m,b][1][metric] is not None for m in methods)]
                weight = {b:sum(values[m,b][0][exposure] for m in methods) for b in support}
                for m in methods:
                    adjusted.append(dict(split=split,mode=mode,method=m,minimum=low,metric=metric,
                        adjusted=ratio(sum(weight[b]*values[m,b][1][metric] for b in support),sum(weight.values())),
                        support=" ".join(map(str,support)),exposure=exposure,pooled=sum(weight.values())))
    return bands,adjusted


def contrast(values,weights):
    return sum(a*b for a,b in zip(values,weights,strict=True))


def paired(trials):
    index = {(x["split"],x["mode"],x["name"]):x for x in trials}
    raw,ci = [],[]
    for s,k in CONDITIONS:
        for effect,weights in EFFECTS.items():
            tag = dict(split=s,mode=k,comparison=effect)
            metrics = ("score","life","steps_per_food","early_rate","reach_40","reach_60","reach_80","reach_100","reach_120","reach_150",
                       "avoidable","trapped","wall_collision","self_collision","loop_rate","rate","clear",
                       "opportunity_loss","path_fraction","per1k","repeat1k","first1k","trap1k","avoid1k","high_trap1k","high_first1k","high_repeat1k")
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
    long_runs,by_seed = [],[]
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
                archive = method=="U0" and split=="fixed"
                cache = ROOT/"analysis"/target.name
                if archive:
                    assert target.exists() and sha(target)==signatures[str(target)][2]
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
                seed_bands = defaultdict(Counter)
                trial = Counter()
                high = Counter()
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
                        seed_bands[int(band)].update(v)
                        trial.update(v)
                        if int(band)>=60:
                            high.update(v)
                        visits.append(dict(**tag,band=int(band),**v))
                    if mode=="M0":
                        assert mode=="M0"
                        row["assists"] = [(bands.get(str(k),{}).get("steps",0),0,0) for k in BANDS]
                    assert sum(x[0] for x in row["assists"])==row["steps"]
                    for low,(n,imm,ret) in zip(BANDS,row["assists"],strict=True):
                        if n:
                            actions.append(dict(**tag,band=low,steps=n,immediate=imm,retreat=ret,total=imm+ret))
                            seed_bands[low].update(dict(mask1=imm,mask2=ret))
                for low,totals in seed_bands.items():
                    rates = measures(totals)
                    for key in ("loss","repeat","preventable","ate_loss","recovered","relost","mixed","mixed_keep",
                                "observed10","observed30","observed50","hit10","hit30","hit50"):
                        totals.setdefault(key,0)
                    by_seed.append(dict(**tag,name=name,band=low,**totals,**rates,
                        keep_when_mixed=ratio(totals["mixed_keep"],totals["mixed"])))
                assert trial["steps"]==sum(g["steps"] for g in episodes)
                assert trial["loss"]==sum(len(g["losses"]) for g in episodes)
                high_rates = measures(high)
                trial_stats = stats(episodes,trial)
                trial_stats.update({"high_"+k:high_rates[k] for k in ("trap1k","first1k","repeat1k")})
                trials.append(dict(**tag,name=name,**trial_stats))
                long_runs.append(dict(**tag,name=name,steps=high["steps"],trapped=high["trapped"],
                                loss=high["loss"],repeat=high["repeat"],**high_rates))
                overall.update(trial)
                group.extend(episodes)
                p.update(evaluated=len(games))
            summary = stats(group,overall)
            h = [x for x in long_runs if all(x[k]==v for k,v in tag.items())]
            exposure = sum(x["steps"] for x in h)
            for k in ("trap1k","first1k","repeat1k"):
                summary["high_"+k] = sum(x["steps"]*x[k] for x in h)/exposure
            results.append(dict(**tag,**summary))
    table("high",long_runs)
    table("seed_bands",by_seed)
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
        x.update(loop_rate=ratio(x["loops"],x["episodes"]),steps_per_food=ratio(x["steps"],x["meals"]),
                 first=x["loss"]-x["repeat"],wall1k=1000*x["wall"]/x["steps"],
                 self1k=1000*(x["collisions"]-x["wall"])/x["steps"],
                 avoidable_rate=ratio(x["avoidable"],x["safe_options"]),
                 mixed_keep_rate=ratio(x["mixed_keep"],x["mixed"]),
                 keep_rate=ratio(x["kept"],x["available"]))
    reach = []
    for row in results:
        n = 500
        for low in (*BANDS,150,400):
            k = row[f"cases_{low}"]
            reach.append(dict(split=row["split"],mode=row["mode"],method=row["method"],band=low,
                              reached=k,rate=k/500,previous=n,conditional=ratio(k,n)))
            n = k
    table("reach",reach)
    table("bands",bands)
    for split,mode in CONDITIONS:
        for low in (3,40,60):
            for metric,den in (("wall1k","steps"),("loop_rate","episodes"),("steps_per_food","meals"),("self1k","steps"),("avoidable_rate","safe_options"),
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
    effects = []
    for rec in trials:
        if rec["mode"]=="M0":
            continue
        baseline = next(t for t in trials if t["name"]==rec["name"] and t["mode"]=="M0" and t["split"]=="fixed")
        effects.append(dict(name=rec["name"],mode=rec["mode"],score=rec["score"],m0=baseline["score"],
            gain=rec["score"]-baseline["score"],rate=rec["rate"],immediate=rec["immediate"],retreat=rec["retreat"]))
    table("gains",effects)
    rounds = []
    dev = read(PUBLIC/"development.json")
    for r in (1,2,3):
        delta = []
        for l in LABELS:
            v = {rec["name"][:2]:rec["score"] for rec in dev if rec["name"][-1]==l and rec["round"]==r}
            delta.append(v["U3"]-v["U2"])
            rounds.append(dict(round=r,letter=l,**v,delta=delta[-1]))
    table("round_pairs",rounds)
