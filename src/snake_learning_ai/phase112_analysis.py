"""Descriptive body geometry, score hazards and paired contrasts."""
from collections import Counter, defaultdict

import numpy as np

from .phase112 import (BANDS, BITS, FULL, INF, ORDER, PLAN, PUBLIC, ROOT, SEEDS,
                       TRIALS, guard, jobs, old, path, read, table)
from .phase906_space import neighbors, flood


def ratio(x,n):
    return float(x/n) if n else None


def effects(scores):
    """Bootstrap each axis separately, conditional on the observed other axis."""
    rng=np.random.default_rng(PLAN["bootstrap"]["seed"])
    env=rng.integers(0,100,(50000,100),dtype=np.int16)
    trials=rng.integers(0,5,(50000,5))
    h00,h10,h01,h11=(scores[k] for k in ("P0","H10","H01","H11"))
    diffs={"H10-H00":h10-h00,"H01-H00":h01-h00,"H11-H01":h11-h01,
           "H11-H10":h11-h10,"interaction":h11-h10-h01+h00,
           "H11-H00":h11-h00,"A_mean":(h10-h00+h11-h01)/2,
           "B_mean":(h01-h00+h11-h10)/2}
    out=[]
    for label,x in diffs.items():
        diff=x.mean(1)
        def interval(v,indices):
            return np.percentile(v[indices].mean(1),[2.5,97.5]).tolist()
        lo,hi=interval(x.mean(0),env)
        ml,mh=interval(diff,trials)
        out.append(dict(contrast=label,estimate=float(x.mean()),env_lo=lo,env_hi=hi,
                        model_lo=ml,model_hi=mh,**dict(zip(TRIALS,diff.tolist()))))
    return out


def color(x):
    return (x//20+x%20)%2


def heads(t):
    delta=np.array([-20,1,20,-1])[t["dir"]]
    # Direction at time i is the direction used to enter head i.
    return np.r_[208,209,210,210+np.cumsum(delta[1:])]


def geometry(t):
    """Maintain connected components of empty cells including the food, excluding the head."""
    track=heads(t)
    turns=np.r_[0,0,0,np.cumsum(t["action"]!=0)]
    pos=np.arange(len(t))+2
    bends=turns[pos]-turns[pos-t["length"]+2]
    empty=FULL ^ (BITS[210]|BITS[209]|BITS[208])
    blobs=[empty]
    sizes=[]
    for x,y,ate in zip(track[3:].tolist(),track[pos-t["length"]+1].tolist(),
                       (np.diff(t["length"])>0).tolist()):
        sizes.append((len(blobs),max(blobs,key=int.bit_count).bit_count()))
        if x==y:
            continue
        here=BITS[x]
        idx=next(i for i,b in enumerate(blobs) if here&b)
        fragment=blobs.pop(idx)^here
        adj=neighbors(here)&fragment
        while adj:
            if not adj&(adj-1):
                blobs.append(fragment)
                break
            part=flood(adj & -adj,fragment)
            blobs.append(part)
            adj &= ~part
            fragment ^= part
        if not ate:
            new=BITS[y]
            adj=neighbors(new)
            for i in range(len(blobs)-1,-1,-1):
                if adj&blobs[i]:
                    new |= blobs.pop(i)
            blobs.append(new)
    sizes.append((len(blobs),max(blobs,key=int.bit_count).bit_count()))
    return bends,*np.array(sizes).T


def exposure(t):
    bend,components,largest=geometry(t)
    length=t["length"]
    straight=t["action"]==0
    blocked=t["bfs"]==INF
    eat=t["reward"][np.arange(len(t)),t["action"]]==1
    starts=np.flatnonzero(blocked & ~np.r_[False,blocked[:-1]])
    ends=np.flatnonzero(~blocked & np.r_[False,blocked[:-1]])
    assert np.array_equal(length[starts[:len(ends)]],length[ends])
    def counts(mask=None):
        return np.bincount(length if mask is None else length[mask],minlength=400)
    def sums(w):
        return np.bincount(length,weights=w,minlength=400)
    return dict(steps=counts(),straight=counts(straight),
        runs=counts(straight & np.r_[True,~straight[:-1]]),
        bends=sums(bend),density=sums(bend/(length-2)),components=sums(components),largest=sums(largest),
        blocked=counts(blocked),closings=np.bincount(length[starts],minlength=400),
        openings=np.bincount(length[ends],minlength=400),
        wait=np.bincount(length[ends],weights=ends-starts[:len(ends)],minlength=400),
        escape=counts(t["tail"]),eaten=counts(eat),food_steps=sums((t["hunger"]+1)*eat))


def metrics(v):
    steps=v["steps"]
    return dict(steps=steps,straight=ratio(v["straight"],steps),run_length=ratio(v["straight"],v["runs"]),
        bends=ratio(v["bends"],steps),density=ratio(v["density"],steps),
        components=ratio(v["components"],steps),largest=ratio(v["largest"],steps),
        blocked=ratio(v["blocked"],steps),openings=v["openings"],censored=v["closings"]-v["openings"],
        reopen_steps=ratio(v["wait"],v["openings"]),tail=ratio(v["escape"],steps),
        eaten=v["eaten"],food_steps=ratio(v["food_steps"],v["eaten"]))


def parity(t,row):
    track=heads(t)
    length=int(t["length"][-1])
    h=int(track[-1])
    tail=int(track[-length])
    f=int(t["food"][-1])
    assert color(h)^color(tail)==(length-1)%2
    zero=200-length//2-(length%2 and color(h)==0)
    repeat=np.flatnonzero((t["origin"]>=0)&(t["length"]==length))
    i=len(t)-1
    start=i-int(t["hunger"][i])
    mask=sum(BITS[j] for j in track[start+3-length:start+3])
    seen={}
    position_repeat=0
    adjacent=0
    for j in range(start,i+1):
        if j>start:
            mask ^= BITS[track[j+2]] ^ BITS[track[j+2-length]]
        if mask in seen:
            position_repeat+=1
        seen[mask]=j
        adjacent+=int(old.manhattan(int(track[j+2]),int(track[j+3-length]))==1)
    assert mask==sum(BITS[j] for j in track[-length:])
    segment=t[start:]
    return dict(mode=row["mode"],trial=row["trial"],seed=row["seed"],score=row["food_eaten"],
                parity=row["food_eaten"]%2,reason=row["end_reason"],length=length,
                head=color(h),tail=color(tail),food=color(f),empty0=zero,empty1=400-length-zero,
                candidates=int(t["paths"][i].sum()),bfs=int(t["bfs"][i]) if t["bfs"][i]<INF else None,
                adjacent=old.manhattan(h,tail)==1,revisits=len(repeat),
                period=int(repeat[0]-t["origin"][repeat[0]]) if len(repeat) else None,
                last_segment_steps=len(segment),adjacent_steps=adjacent,shape_revisits=position_repeat,
                route_steps=int((segment["bfs"]!=INF).sum()),
                tail_steps=int(segment["tail"].sum()),preserving_actions=int(segment["paths"].sum()),
                timeout_tail_chase=bool(row["end_reason"]=="no_food_limit" and adjacent==400))


def describe(rows):
    scores=np.array([r["food_eaten"] for r in rows])
    counts=Counter(r["end_reason"] for r in rows)
    mode=rows[0]["mode"]
    return dict(mode=mode,n=len(rows),average=float(scores.mean()),median=float(np.median(scores)),
        maximum=int(scores.max()),minimum=int(scores.min()),wins=counts["board_filled"],
        timeout=counts["no_food_limit"],collisions=counts["self_collision"]+counts["wall_collision"],
        clear_rate=counts["board_filled"]/len(rows),timeout_rate=counts["no_food_limit"]/len(rows),
        collision_rate=(counts["self_collision"]+counts["wall_collision"])/len(rows),
        speed=sum(r["steps"] for r in rows)/sum(r["seconds"] for r in rows))


def group(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["mode"]].append(r)
    return groups


def secondary():
    """Descriptive associations only. Never pass these data into action selection."""
    stats=read(PUBLIC/"episode_geometry.json")
    correlations=[]
    for mode,rows in {"all":stats,**group(stats)}.items():
        values=np.array([[x[k] for k in ("score","straight","density","components")] for x in rows])
        straight,bends,parts=np.corrcoef(values.T)[0,1:].tolist()
        correlations.append(dict(mode=mode,n=len(rows),straight=straight,density=bends,components=parts))
    table("correlations",correlations)
    shape=[]
    for m,rows in group(read(PUBLIC/"terminal.json")).items():
        timeouts=[r for r in rows if r["reason"]=="no_food_limit"]
        n=len(timeouts)
        assert all(x["last_segment_steps"]==400 for x in timeouts)
        def total(k):
            return sum(r[k] for r in timeouts)
        shape.append(dict(mode=m,n=n,steps=n*400,adjacent=total("adjacent_steps"),
                          shape_revisits=total("shape_revisits"),tail=total("tail_steps"),
                          food_route=total("route_steps"),preserving=total("preserving_actions"),
                          adjacent_full=total("timeout_tail_chase"),
                          period_equals_length=sum(x["period"]==x["length"] for x in timeouts)))
    table("timeout_shape",shape)


def analyze(p):
    p.stage("aggregation",detail="2×2 対応比較・終盤探索")
    raw=[]
    searches=[]
    for j,(m,trial,seeds,check) in enumerate(jobs()):
        if check:
            continue
        for seed in seeds:
            r=read(ROOT/"jobs"/str(j)/f"{seed}.json")
            study=r.pop("search")
            if study:
                searches.append(dict(split=r["split"],seed=seed,**study))
            raw.append(r)
    table("search",searches)
    fixed=group([r for r in raw if r["split"]=="fixed"])
    scores={k:np.array([r["food_eaten"] for r in v]).reshape(-1,100) for k,v in fixed.items()}
    table("effects",effects(scores))
    paired=[]
    for split in ("fixed","validation"):
        rows=[r for r in raw if r["split"]==split]
        table(split,rows)
        subsets=group(rows)
        table(split+"_summary",[describe(v) for v in subsets.values()])
        for a,b in zip(subsets["P0"],subsets["E"],strict=True):
            assert a["seed"]==b["seed"] and b["food_eaten"]>=a["food_eaten"]
            paired.append(dict(split=split,seed=a["seed"],baseline=a["food_eaten"],search=b["food_eaten"],
                before=a["end_reason"],after=b["end_reason"],gain=b["food_eaten"]-a["food_eaten"]))
    table("paired_endgame",paired)
    table("models",[dict(trial=t,**describe([r for r in fixed[m] if r["trial"]==t]))
                    for m in ("H10","H01","H11") for t in TRIALS])
    p.stage("aggregation",detail="身体配置・経路再開通・市松模様")
    stats=[]
    states=[]
    totals={}
    from time import perf_counter
    start=perf_counter()
    for m in (*ORDER,"H11"):
        total={}
        for r in fixed[m]:
            guard(p,768)
            t,end=old.load(path(m,r["trial"],r["seed"]))
            states.append(parity(t,r))
            if m!="H11":
                v=exposure(t)
                stats.append(dict(mode=m,seed=r["seed"],score=r["food_eaten"],
                                  **metrics({k:float(x.sum()) for k,x in v.items()})))
                for k,x in v.items():
                    total[k]=total.get(k,0)+x
            n=len(states)
            elapsed=perf_counter()-start
            p.update(detail=f"身体配置・偶奇 {n}/1100件 {n/elapsed:.2f}件/秒",
                     remaining_s=elapsed/n*(1100-n))
        totals[m]=total
    table("episode_geometry",stats)
    table("terminal",states)
    common={k:np.minimum.reduce([totals[m][k] for m in ORDER]) for k in ("steps","eaten","openings")}
    lengths=[]
    for m in ORDER:
        v=totals[m]
        for lo,hi in [(3,400),*zip(BANDS,BANDS[1:]+[400])]:
            lengths.append(dict(mode=m,start=lo,stop=hi-1,**metrics({k:float(x[lo:hi].sum()) for k,x in v.items()})))
        adj={}
        for k,x in v.items():
            unit="eaten" if k in ("food_steps","eaten") else "openings" if k in ("wait","openings","closings") else "steps"
            adj[k]=float((x*common[unit]/np.maximum(v[unit],1)).sum())
        lengths.append(dict(mode=m,start="matched",stop=399,**metrics(adj)))
    table("geometry",lengths)
    risks=[]
    colors=[]
    for m,rows in group(states).items():
        for s in range(398):
            reached=sum(r["score"]>=s for r in rows)
            stops=[r for r in rows if r["score"]==s]
            starved=sum(r["reason"]=="no_food_limit" for r in stops)
            risks.append(dict(mode=m,score=s,length=s+3,reached=reached,ended=len(stops),
                hazard=ratio(len(stops),reached),timeout=starved,timeout_hazard=ratio(starved,reached)))
        for odd in range(2):
            subset=[r for r in rows if r["parity"]==odd]
            endings=[r for r in subset if r["reason"]=="no_food_limit"]
            colors.append(dict(mode=m,odd_score=odd,total=len(subset),timeout=len(endings),
                collision=sum(r["reason"].endswith("_collision") for r in subset),
                wins=sum(r["reason"]=="board_filled" for r in subset),
                same_food=sum(r["head"]==r["food"] for r in endings),
                adjacent=sum(r["adjacent"] for r in endings),cycles=sum(bool(r["period"]) for r in endings),
                blocked=sum(r["bfs"] is None for r in endings),
                mean_options=ratio(sum(r["candidates"] for r in endings),len(endings))))
    table("hazard",risks)
    table("parity",colors)
    secondary()
    p.update(remaining_s=None)
    from .phase112_media import plots
    plots()
