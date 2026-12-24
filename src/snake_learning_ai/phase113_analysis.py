"""Statistics use one paired observation per environment and per method."""
from collections import Counter,deque
from math import sqrt
from statistics import mean, median, stdev

import numpy as np

from .phase113 import (ROOT, PUBLIC, SPLITS, TARGETS, SPEC, frozen, read, folder,
                       table, guarded)
from .phase113_search import (START, TURNS, NEXT, WIDTH, spaces, moves, cells,
                               exact, guarantee, spatial)


def ratio(num,den):
    return num/den if den else None


def wilson(wins,n):
    z=1.95996398454
    mid=(wins+z*z/2)/(n+z*z)
    radius=z*sqrt(wins*(1-wins/n)+z*z/4)/(n+z*z)
    return max(0.,mid-radius),min(1.,mid+radius)


def summary(split,m,rows):
    points=[x["food_eaten"] for x in rows]
    wins=[r["steps"] for r in rows if r["won"]]
    count=Counter(r["end_reason"] for r in rows)
    lo,hi=wilson(len(wins),len(rows))
    steps=sum(r["steps"] for r in rows)
    return dict(split=split,mode=m,n=len(rows),score=mean(points),median=median(points),
        maximum=max(points),minimum=min(points),sd=stdev(points),wins=len(wins),
        win_rate=len(wins)/len(rows),lo=lo,hi=hi,
        survival=mean(r["survival_steps"] for r in rows),win_steps=mean(wins) if wins else None,
        per_food=mean(r["steps"]/r["food_eaten"] for r in rows if r["food_eaten"]),
        distance=sum(r["survival_steps"]-r["steps_without_food"] for r in rows)/sum(points),
        timeout=count["no_food_limit"]/len(rows),self_rate=count["self_collision"]/len(rows),
        wall_rate=count["wall_collision"]/len(rows),occupancy=mean(r["occupancy"] for r in rows),
        us_step=sum(r["seconds"] for r in rows)*1e6/steps,
        us_decision=sum(r["decision"] for r in rows)*1e6/steps,
        peak_mib=max(r["peak_mib"] for r in rows))


def paired(split,m,b,rows,base,draws):
    assert [x["seed"] for x in rows]==[x["seed"] for x in base]
    result=dict(split=split,mode=m,baseline=b)
    for field in ("food_eaten","won"):
        diff=np.array([int(x[field])-int(y[field]) for x,y in zip(rows,base)])
        lo,hi=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist()
        result.update({field:float(diff.mean()),field+"_lo":lo,field+"_hi":hi,
                       field+"_up":int((diff>0).sum()),field+"_down":int((diff<0).sum())})
    return result


def milestones(row):
    """Recover the spatial states immediately after each draw from the recorded actions."""
    body=START
    d=1
    apple=row["apples"][0]
    states={3:(body,d,apple,0)}
    for i,c in enumerate(row["actions"]):
        d=(d+TURNS[int(c)])%4
        x=NEXT[body[0]][d]
        if x==apple:
            body=(x,)+body
            if len(body)==400:
                break
            apple=row["apples"][len(body)-3]
            states[len(body)]=(body,d,apple,i+1)
        else:
            body=(x,)+body[:-1]
    return states


def routes(body,d,apple,kind,*,limit=30000):
    """Exhaust the bounded next-apple problem, relaxing one tail condition at a time."""
    q=deque([(body,d,spaces(body),0)])
    visited={body}
    total=0
    while q:
        if total>=limit:
            return "limit",total,None
        b,face,free,h=q.popleft()
        total+=1
        for a,x,nd,left,eat in moves(b,face,free,apple):
            if kind=="strict" or (kind=="post" and eat):
                if not spatial(x,b[-1 if eat else -2],left,apple)[1]:
                    continue
            if eat:
                return "found",total,h+1
            if h<399:
                new=(x,)+b[:-1]
                if new not in visited:
                    visited.add(new)
                    q.append((new,nd,left,h+1))
    return "exhausted",total,None


def delayed(state,actual):
    """Probe first visits to alternative bodies up to ten moves later. No RNG used."""
    b,d,apple,_=state
    q=deque([(b,d,spaces(b),0)])
    visited={b}
    tested=partial=n=0
    limited=False
    while q and n<16000 and tested<64:
        body,face,free,h=q.popleft()
        n+=1
        if h>=min(400,actual+10):
            continue
        for a,x,nd,left,eat in moves(body,face,free,apple):
            if eat and h+1>actual:
                tested+=1
                targets=[exact((x,)+body,nd,f)[1] for f in cells(left)]
                limited |= "limit" in targets
                if all(s=="solved" for s in targets):
                    return tested,partial,h+1-actual,limited
                partial+=int("solved" in targets)
            elif not eat:
                nxt=(x,)+body[:-1]
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt,nd,left,h+1))
    return tested,partial,None,limited or bool(q)


def diagnosis(row):
    states=milestones(row)
    length=row["length"]
    # A forced collision after a non-preserving meal is attributed to that meal.
    prev=length-1 if row["end_reason"].endswith("_collision") else length
    b,d,apple,start=states[prev]
    case=dict(seed=row["seed"],score=row["food_eaten"],reason=row["end_reason"],length=prev,
              lag=(states[length][3] if prev!=length else row["steps"])-start)
    call=next(x for x in row["logs"] if x["kind"]=="beam" and x["length"]==prev)
    assert call["status"]=="miss"
    case.update(trigger=call["trigger"],pruned=call["pruned"])
    for kind in ("strict","post","free"):
        status,count,depth=routes(b,d,apple,kind)
        case.update({kind:status,kind+"_nodes":count,kind+"_depth":depth})
    for k in (2,3):
        log=next((x for x in row["logs"] if x["kind"]==f"exact{k}"),{})
        case[f"exact{k}"]=log.get("status")
    case.update(other=None,delay_n=None,delay_partial=None,delay_guarantee=None,delay_limit=None,
                four=None,four_partial=None,deep3=None,possible3=None,deep3_candidates=None,
                remaining_legal=None)
    if 397 in states:
        # Post hoc only: lift the 24-meal cutoff without changing the evaluated policy.
        audit=guarantee(*states[397][:3],node_limit=24000,meal_limit=128)[1]
        case.update(deep3=audit["status"],deep3_candidates=len(audit["meals"]),
                    possible3=any("solved" in x["outcomes"] for x in audit["meals"]))
    if row["end_reason"].endswith("_collision"):
        x,face,f,_=states[length]
        case["remaining_legal"]=len(list(moves(x,face,spaces(x),f)))
    if 398 in states:
        x,face,f,_=states[398]
        other,=set(cells(spaces(x)))-{f}
        case["other"]=exact(x,face,other)[1]
        tested,partial,delay,limited=delayed(states[397],states[398][3]-states[397][3])
        case.update(delay_n=tested,delay_partial=partial,delay_guarantee=delay,delay_limit=limited)
    if 396 in states:
        report=guarantee(*states[396][:3])[1]
        case.update(four=report["status"],four_partial=report["partial"])
    return case


def analyze(p):
    config=frozen()
    modes=config["selected"]
    summary_rows=[]
    paired_rows=[]
    reach=[]
    costs=[]
    hc=[]
    failures=[]
    all_events=[]
    p.stage("aggregation",detail="対応差・制覇率・条件付き到達率")
    rng=np.random.default_rng(SPEC["bootstrap"]["seed"])
    for split,seeds in SPLITS.items():
        guarded(p)
        groups={m:[read(folder(split,m,s)) for s in seeds] for m in modes}
        table(split,[{k:v for k,v in r.items() if k not in ("actions","apples","logs")}
                     for rows in groups.values() for r in rows])
        draws=rng.integers(0,100,(50000,100),dtype=np.int16)
        for m,rows in groups.items():
            summary_rows.append(summary(split,m,rows))
            events=[dict(split=split,mode=m,seed=r["seed"],**x) for r in rows for x in r["logs"]]
            for e in events:
                all_events.append({k:e.get(k) for k in ("split","mode","seed","kind","start","length",
                    "status","expanded","seconds","partial","limited","calls","stop","trigger","pruned")})
            for kind in ("beam","exact2","exact3","exact4","all"):
                calls=[x for x in events if kind=="all" or x["kind"]==kind]
                counts=Counter(x["status"] for x in calls)
                ok=sum(counts[k] for k in ("found","guaranteed","solved"))
                costs.append(dict(split=split,mode=m,kind=kind,calls=len(calls),success=ok,
                    rate=ratio(ok,len(calls)),miss=counts["miss"],partial=counts["partial"],
                    exhaustive=counts["exhausted"],limited=counts["limit"],seconds=sum(x["seconds"] for x in calls),
                    expanded=sum(x["expanded"] for x in calls)))
            for threshold in TARGETS:
                n=sum(x["food_eaten"]>=threshold for x in rows)
                wins=sum(x["won"] for x in rows)
                reach.append(dict(split=split,mode=m,score=threshold,n=n,rate=n/len(rows),wins=wins,
                                  conditional=ratio(wins,n)))
            if m!="HC":
                for ref in dict.fromkeys(["B0","B1","B2","HC"]):
                    if ref!=m:
                        paired_rows.append(paired(split,m,ref,rows,groups[ref],draws))
                for only in (False,True):
                    pairs=[(r,h) for r,h in zip(rows,groups["HC"]) if not only or r["won"] and h["won"]]
                    if not pairs:
                        continue
                    record=dict(split=split,mode=m,subset="both_won" if only else "all",n=len(pairs))
                    for i,key in enumerate(("method","HC")):
                        summary_row=summary(split,key,[p[i] for p in pairs])
                        for field in ("survival","per_food","distance","us_step","us_decision"):
                            record[key+"_"+field]=summary_row[field]
                    record.update(mean_step_delta=mean(r["steps"]-h["steps"] for r,h in pairs),
                                  shorter=sum(r["steps"]<h["steps"] for r,h in pairs))
                    hc.append(record)
        for row in groups["B2"]:
            if row["won"]:
                continue
            guarded(p,1024)
            p.update(detail=f'{split} B2 失敗診断 {row["seed"]} / 計{len(failures)+1}件')
            failures.append(dict(split=split,**diagnosis(row)))
    for key,rows in (("summary",summary_rows),("paired",paired_rows),("reach",reach),("costs",costs),
                     ("hamiltonian",hc),("failures",failures),("events",all_events)):
        table(key,rows)
    from .phase113_media import plots
    plots()
