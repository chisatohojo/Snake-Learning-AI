"""Exposure-weighted phase 13 endpoints and paired seed statistics."""
from collections import Counter,defaultdict
from statistics import mean,median,stdev
from time import perf_counter
import numpy as np
from .phase113 import save
from .phase122_analysis import measures,ratio
from .phase123_analysis import interval
from .phase130_tasks import BANDS,SEEDS,TRIALS,ROOT,MARKS,table,read,rows,guarded,stage
from .phase130_events import count_decisions
from .phase130_eval import jobs,path

METHODS=("X0","X1")
CUTS=(*BANDS,200,400)
def crossed(delta,reps=50000):
    """Bootstrap rows and columns independently, keeping model comparisons paired."""
    m,n = delta.shape
    rng = np.random.default_rng(130)
    out = []
    for j in range(0,reps,1000):
        k = min(1000,reps-j)
        a = rng.multinomial(m,[1/m]*m,k)
        b = rng.multinomial(n,[1/n]*n,k)
        out.extend(np.einsum("ij,ij->i",a@delta,b)/(m*n))
    lo,hi = np.percentile(out,(2.5,97.5))
    return dict(mean=float(delta.mean()),lower=float(lo),upper=float(hi),resamples=reps,models=m,environments=n)



def reference(v):
    if None in v:
        return dict(valid=sum(x is not None for x in v))
    return dict(valid=5,**interval(v),**{"omit_"+l:mean(v[:i]+v[i+1:]) for i,l in enumerate(SEEDS)})


def rates(v):
    keys=("steps meals collisions wall trapped avoidable held opportunities preventable available kept mixed "
          "mixed_keep loss repeat recovered duration ate_loss relost episodes loops mask1 mask2 "
          "observed10 observed30 observed50 hit10 hit30 hit50").split()
    return dict(**{k:v[k] for k in keys},**measures(v),first=v["loss"]-v["repeat"],
                recovery_steps=ratio(v["duration"],v["recovered"]),mixed_rate=ratio(v["mixed_keep"],v["mixed"]),
                food1k=1000*v["meals"]/v["steps"],steps_per_meal=ratio(v["steps"],v["meals"]),
                self1k=1000*(v["collisions"]-v["wall"])/v["steps"],wall1k=1000*v["wall"]/v["steps"],
                assist1k=1000*(v["mask1"]+v["mask2"])/v["steps"])


def results(group,v):
    s=[x["score"] for x in group]
    n=len(s)
    assert v["steps"]==sum(x["steps"] for x in group)
    assert v["meals"]==sum(s)
    counts=Counter(x["reason"] for x in group)
    res=dict(n=n,score=mean(s),median=median(s),best=max(s),minimum=min(s),
             life=mean(x["life"] for x in group),under30=sum(y<30 for y in s),
             steps_per_food=mean(x["steps"]/x["score"] for x in group if x["score"]),
             clear=counts["board_filled"],timeout=counts["no_food_limit"],self_collision=counts["self_collision"],
             loop_rate=v["loops"]/n,**rates(v))
    prev=n
    for k in CUTS:
        c=sum(y+3>=k for y in s)
        res.update({f"cases_{k}":c,f"reach_{k}":c/n,f"cond_{k}":ratio(c,prev)})
        prev=c
    return res


def measure(p):
    cache=ROOT/"analysis"
    games=[]
    bins=defaultdict(Counter)
    p.stage("aggregation",detail="各行動の退路・衝突・介入",evaluated=0,total_evaluations=8000)
    start=perf_counter()
    for name,i,s,m in jobs():
        target=path(name,i,s,m)
        records=read(target)["rows"]
        for pos in range(0,len(records),5):
            guarded(p)
            f=cache/target.stem/f"{pos}.json"
            batch=records[pos:pos+5]
            if not f.exists():
                save(f,[count_decisions(row) for row in batch])
            for row,(events,bands,period) in zip(batch,read(f),strict=True):
                assert row["losses"]==[x["step"] for x in events]
                games.append(dict(name=name,stage=stage(i),split=s,mode=m,seed=row["seed"],
                             score=row["food_eaten"],steps=row["steps"],life=row["survival_steps"],period=period,
                             losses=len(events),reason=row["end_reason"]))
                for b,(steps,a,r) in zip(BANDS,row["assists"],strict=True):
                    if steps:
                        v=bands[str(b)]
                        assert steps==v["steps"]
                        bins[name,i,s,m,b].update(v)
                        bins[name,i,s,m,b].update(mask1=a,mask2=r)
            speed=len(games)/(perf_counter()-start)
            p.update(detail=f"{name} {s} {m} 退路と衝突",evaluated=len(games),speed=speed,
                     remaining_s=(8000-len(games))/speed)
    assert len(games)==8000
    table("episodes",games)
    return games,bins


def standardize(pool):
    effects=[]
    for minimum in (3,60,70):
        for measure,weight in dict(trap1k="steps",per1k="steps",first1k="steps",repeat1k="steps",path_fraction="steps",
               opportunity_loss="opportunities",recovery_rate="loss",food1k="steps",assist1k="steps",
               collision10="observed10",collision30="observed30",collision50="observed50").items():
            weights={b:sum(pool[x,b][weight] for x in METHODS) for b in BANDS
                     if b>=minimum and all(pool.get((x,b),{}).get(weight) for x in METHODS)}
            for x in METHODS:
                adjusted=ratio(sum(pool[x,b][measure]*v for b,v in weights.items()),sum(weights.values()))
                effects.append(dict(method=x,minimum=minimum,metric=measure,den=weight,adjusted=adjusted,
                                    pooled=sum(weights.values()),support=" ".join(map(str,weights))))
    return effects

def summary(p):
    games,bins=measure(p)
    trials,out,by_length,per_seed,reach,adjusted,raw,ci,dual=[],[],[],[],[],[],[],[],[]
    metrics=("score","life","steps_per_food","path_fraction","opportunity_loss","per1k","cond_60","cond_70",
             "cond_80","cond_90","assisted_gain","assist1k","high_trap1k","late_trap1k","late_per1k","efficiency")
    dev=rows("learning")
    for i,s,m in [*((k,"fixed","M0") for k in MARKS[1:]),(17,"fixed","M1"),(17,"fixed","M2"),
                  (17,"newA","M0"),(17,"newB","M0"),(17,"combined","M0")]:
        tag=dict(stage=stage(i),split=s,mode=m)
        parts=("newA","newB") if s=="combined" else (s,)
        pool={}
        scores=[]
        for x in METHODS:
            group=[g for g in games if g["stage"]==stage(i) and g["split"] in parts and g["mode"]==m and g["name"][:2]==x]
            scores.append([g["score"] for g in sorted(group,key=lambda r:(r["name"],r["seed"]))])
            subgroup=[]
            for letter in [*SEEDS,None]:
                name=x+"-"+letter if letter else x
                records=[g for g in group if g["name"]==name] if letter else group
                cut=defaultdict(Counter)
                for (n,j,a,k,b),v in bins.items():
                    if n.startswith(name) and j==i and a in parts and k==m:
                        cut[b].update(v)
                rec=results(records,sum(cut.values(),Counter()))
                for low,prefix in [(60,"high"),(70,"late")]:
                    tall=sum((v for b,v in cut.items() if b>=low),Counter())
                    for key in ["steps","loss","repeat","trapped","meals","trap1k","per1k","food1k","repeat1k"]:
                        rec[prefix+"_"+key]=rates(tall)[key] if tall else None
                    if not letter and tall:
                        by_length.append(dict(**tag,method=x,band=str(low)+"+",**rates(tall)))
                for b,v in sorted(cut.items()):
                    result=rates(v)
                    if letter:
                        per_seed.append(dict(**tag,name=name,band=b,**result))
                    else:
                        pool[x,b]=result
                        by_length.append(dict(**tag,method=x,band=str(b),**result))
                if letter:
                    rec["hours"]=sum(d["seconds"] for d in dev if d["name"]==name and d["block"]<=i)/3600
                    rec["efficiency"]=rec["score"]/rec["hours"]
                    rec["assisted_gain"]=0 if m=="M0" else rec["score"]-next(
                        t["score"] for t in trials if t["mode"]=="M0" and t["stage"]==5 and t["name"]==name)
                    subgroup.append(rec["score"])
                    trials.append(dict(**tag,name=name,**rec))
                else:
                    out.append(dict(**tag,method=x,sd=stdev(subgroup),**rec))
                    last=len(group)
                    for b in CUTS:
                        num=rec[f"cases_{b}"]
                        reach.append(dict(**tag,method=x,band=b,n=num,episodes=len(group),rate=num/len(group),
                                          previous=last,conditional=ratio(num,last)))
                        last=num
        adjusted.extend(dict(**tag,**r) for r in standardize(pool))
        diff=np.subtract(scores[1],scores[0]).reshape(5,-1)
        dual.append(dict(**tag,**crossed(diff)))
        for j,l in enumerate(SEEDS):
            pair=[next(t for t in trials if all(t[k]==v for k,v in tag.items()) and t["name"]==x+"-"+l) for x in METHODS]
            a,b=pair
            delta={k:b[k]-a[k] if None not in (a[k],b[k]) else None for k in metrics}
            assert abs(diff[j].mean()-delta["score"])<1e-10
            raw.append(dict(**tag,seed=SEEDS[l],X0=a["score"],X1=b["score"],**delta))
        for k in metrics:
            ci.append(dict(**tag,metric=k,**reference([r[k] for r in raw[-5:]])))
    for k,data in dict(results=out,trials=trials,bands=by_length,seed_bands=per_seed,reach=reach,
                       standardized=adjusted,paired=raw,intervals=ci,crossed=dual).items():
        table(k,data)
