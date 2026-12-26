"""Reconstruct event rates in five-episode blocks and compare paired checkpoints."""
from collections import Counter,defaultdict
from statistics import mean
from time import perf_counter

from .phase121_run import compact
import numpy as np
from .phase122_analysis import measures,ratio
from .phase123_analysis import interval
from .phase1210_events import count_decisions
from .phase128_analysis import stats,standardize,causes,contrast
from .phase1210_run import (ROOT,PUBLIC,LABELS,ALL,read,table,guarded,path,write_table,save,BANDS,sha)

CONDITIONS = (("fixed","M0"),("fixed","M1"),("fixed","M2"),("newA","M0"),("newB","M0"),("combined","M0"))
EFFECTS = {"W3-W1":(0,-1,0,1),"W1-W0":(-1,1,0,0),"W2-W1":(0,-1,1,0),
           "W3-W2":(0,0,-1,1),"W3-W0":(-1,0,0,1),"W2-W0":(-1,0,1,0)}


def crossed(delta,reps=50000):
    """Bootstrap rows and columns independently, keeping model comparisons paired."""
    m,n = delta.shape
    rng = np.random.default_rng(1210)
    out = []
    for j in range(0,reps,1000):
        k = min(1000,reps-j)
        a = rng.multinomial(m,[1/m]*m,k)
        b = rng.multinomial(n,[1/n]*n,k)
        out.extend(np.einsum("ij,ij->i",a@delta,b)/(m*n))
    lo,hi = np.percentile(out,(2.5,97.5))
    return dict(mean=float(delta.mean()),lower=float(lo),upper=float(hi),resamples=reps,models=m,environments=n)


def sensitivity(games,p):
    out = []
    scores = {(x["name"],x["seed"]):x["food_eaten"] for x in games if x["mode"]=="M0"}
    p.stage("aggregation",detail="学習seedと環境の二方向再標本化",evaluated=0,total_evaluations=24)
    for s in ("fixed","newA","newB","combined"):
        seeds = sorted({x["seed"] for x in games if x["split"]==s or (s=="combined" and x["split"].startswith("new"))})
        for effect in EFFECTS:
            m,k = effect.split("-")
            delta = np.array([[scores[m+"-"+l,i]-scores[k+"-"+l,i] for i in seeds] for l in LABELS])
            out.append(dict(split=s,comparison=effect,**crossed(delta)))
            p.update(evaluated=len(out),detail=f"{s} {effect} 対応差")
    table("crossed",out)


def paired(trials):
    index = {(x["split"],x["mode"],x["name"]):x for x in trials}
    raw,ci = [],[]
    for s,k in CONDITIONS:
        for effect,weights in EFFECTS.items():
            tag = dict(split=s,mode=k,comparison=effect)
            metrics = ("score","life","steps_per_food","early_rate","length_under30","reach_40","reach_60","reach_80","reach_100","reach_120","reach_150",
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


def cached(p,pool,target,episodes,offset,tag,start):
    for k in range(0,len(episodes),5):
        guarded(p)
        cache = ROOT/"analysis"/target.stem/f"{k}.json"
        group = episodes[k:k+5]
        if not cache.exists():
            save(cache,list(pool.map(count_decisions,group)))
        done = offset+k+len(group)
        speed = done/(perf_counter()-start)
        p.update(detail=f"{tag} 退路と衝突 {speed:.1f}局/秒",evaluated=done,speed=speed,remaining_s=(14000-done)/speed)
        yield from read(cache)


def analyze(p,pool):
    p.stage("aggregation",detail="終了と退路の各機会を再構成",evaluated=0,total_evaluations=14000)
    trials,games,results,visits,actions = [],[],[],[],[]
    long_runs,by_seed = [],[]
    signatures = read(ROOT/"protected.json")
    factors = []
    start = perf_counter()
    offset = 0
    for split,mode in CONDITIONS:
        for method in ALL:
            tag = dict(split=split,mode=mode,method=method)
            overall,group = Counter(),[]
            for l in LABELS:
                name = method+"-"+l
                episodes,info = [],[]
                for part in (("newA","newB") if split=="combined" else (split,)):
                    target = path(part,name,mode)
                    batch = read(target)["rows"]
                    if method=="W0" and split=="fixed":
                        assert sha(target)==signatures[str(target)][2]
                        for t,values in zip(batch,read(ROOT/"legacy"/(name+"-"+mode+".json"))["bins"],strict=True):
                            t["assists"] = values
                    info.extend(cached(p,pool,target,batch,offset,f"{name} {split} {mode}",start))
                    episodes.extend(batch)
                    offset += len(batch)
                seed_bands = defaultdict(Counter)
                trial = Counter()
                high = Counter()
                for row,(events,bands,period) in zip(episodes,info,strict=True):
                    assert [e["step"] for e in events]==row["losses"]
                    row.update(name=name,loop=int(period is not None),period=period)
                    if mode=="M0" and split!="combined":
                        factors.extend(causes(row,events,tag))
                    summary = compact(row)
                    summary.pop("assists",None)
                    if split!="combined":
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
                    for key in ("duration","loss","repeat","preventable","ate_loss","recovered","relost","mixed","mixed_keep",
                                "observed10","observed30","observed50","hit10","hit30","hit50"):
                        totals.setdefault(key,0)
                    by_seed.append(dict(**tag,name=name,band=low,**totals,**rates,
                        recovery_steps=ratio(totals["duration"],totals["recovered"]),keep_when_mixed=ratio(totals["mixed_keep"],totals["mixed"])))
                assert trial["steps"]==sum(g["steps"] for g in episodes)
                assert trial["loss"]==sum(len(g["losses"]) for g in episodes)
                high_rates = measures(high)
                trial_stats = stats(episodes,trial)
                trial_stats["recovery_steps"] = ratio(trial["duration"],trial["recovered"])
                trial_stats["length_under30"] = sum(g["food_eaten"]<27 for g in episodes)
                trial_stats.update({"high_"+k:high_rates[k] for k in ("trap1k","first1k","repeat1k")})
                trials.append(dict(**tag,name=name,**trial_stats))
                long_runs.append(dict(**tag,name=name,steps=high["steps"],trapped=high["trapped"],
                                loss=high["loss"],repeat=high["repeat"],**high_rates))
                overall.update(trial)
                group.extend(episodes)
                p.update(evaluated=offset)
            summary = stats(group,overall)
            summary["recovery_steps"] = ratio(overall["duration"],overall["recovered"])
            summary["length_under30"] = sum(g["food_eaten"]<27 for g in group)
            h = [x for x in long_runs if all(x[k]==v for k,v in tag.items())]
            exposure = sum(x["steps"] for x in h)
            for k in ("trap1k","first1k","repeat1k"):
                summary["high_"+k] = sum(x["steps"]*x[k] for x in h)/exposure
            results.append(dict(**tag,**summary))
    table("high",long_runs)
    table("seed_bands",by_seed)
    pool.shutdown()
    assert len(games)==10000 and offset==14000
    for k,v in (("trials",trials),("results",results)):
        # No B2-prefix planning was performed in the new evaluation.
        for rec in v:
            for unused in ("diff_games","gap","first_diff"):
                rec.pop(unused,None)
        table(k,v)
    write_table(ROOT/"episodes",games)
    table("causes",factors)
    paired(trials)
    sensitivity(games,p)
    bands,adjusted = standardize(visits,methods=ALL,conditions=CONDITIONS)
    for x in bands:
        x.setdefault("mixed",0)
        x.setdefault("mixed_keep",0)
        x.update(recovery_steps=ratio(x.get("duration",0),x["recovered"]),loop_rate=ratio(x["loops"],x["episodes"]),steps_per_food=ratio(x["steps"],x["meals"]),
                 first=x["loss"]-x["repeat"],wall1k=1000*x["wall"]/x["steps"],
                 self1k=1000*(x["collisions"]-x["wall"])/x["steps"],
                 avoidable_rate=ratio(x["avoidable"],x["safe_options"]),
                 mixed_keep_rate=ratio(x["mixed_keep"],x["mixed"]),
                 keep_rate=ratio(x["kept"],x["available"]))
    reach = []
    for row in results:
        n = row["n"]
        for low in (*BANDS,200,400):
            k = row[f"cases_{low}"] if low!=200 else row["n_200"]
            reach.append(dict(split=row["split"],mode=row["mode"],method=row["method"],band=low,
                              reached=k,rate=k/row["n"],previous=n,conditional=ratio(k,n)))
            n = k
    table("reach",reach)
    table("bands",bands)
    for split,mode in CONDITIONS:
        for low in (3,40,60):
            for metric,den in (("recovery_steps","recovered"),("wall1k","steps"),("loop_rate","episodes"),("steps_per_food","meals"),("self1k","steps"),("avoidable_rate","safe_options"),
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
    raw,std = standardize(actions,True,methods=ALL,conditions=CONDITIONS)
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
            v["W0"] = mean(x["food_eaten"] for x in read(path("dev","W0-"+l,"M0"))["rows"])
            delta.append(v["W3"]-v["W1"])
            rounds.append(dict(round=r,letter=l,**v,delta=delta[-1]))
    table("round_pairs",rounds)

def precache(p):
    """Cold CPU pass on complete games. No inference, no outcome feedback."""
    from .phase1210_run import jobs
    targets = [path("fixed","W0-"+l,k) for l in LABELS for k in ("M0","M1","M2")]
    targets.extend(path(*v) for v in jobs() if path(*v).exists())
    n = len(targets)*100
    p.stage("aggregation",detail="CPU 退路履歴再構成",evaluated=0,total_evaluations=n)
    start = perf_counter()
    for j,target in enumerate(targets):
        group = read(target)["rows"]
        for i in range(0,100,5):
            guarded(p)
            cache = ROOT/"analysis"/target.stem/f"{i}.json"
            if not cache.exists():
                save(cache,list(map(count_decisions,group[i:i+5])))
            done = j*100+i+5
            speed = done/(perf_counter()-start)
            p.update(detail=f"CPU 退路履歴 {done}/{n}",evaluated=done,speed=speed,remaining_s=(n-done)/speed)
