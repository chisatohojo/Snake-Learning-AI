"""Counterfactual controls: same original state and RNG for both continuations."""
from statistics import mean
from time import perf_counter
from collections import defaultdict
from copy import deepcopy
import numpy as np
from .phase1210_branch import restore,ev,change
from .phase121_label import masks
from .phase132_panel import gamefile
from .phase132_eval import model
from .phase132_data import ROOT,SEEDS as LABELS,read,table,rows,save
from .phase132 import guarded

ALL=("Z0","Z1","Z2","Z3")


def factorial(block):
    # Each action is generated once per continuation policy.
    decisions = {m:g[0]["student"] for m,g in block.items()}
    def at(first,follow):
        return next(row for row in block[follow] if row["action"]==decisions[first])
    for method in ALL[1:]:
        group = change(at("Z0","Z0"),at(method,method))
        for first,follow,arm in [("Z0","Z0","00"),(method,"Z0","10"),("Z0",method,"01"),(method,method,"11")]:
            yield dict(method=method,group=group,arm=arm,**at(first,follow))


def simulate(policy,states):
    live=[]
    for snap,g in states:
        for a in range(3):
            live.append((deepcopy(g),dict(seed=snap["seed"],at=snap["at"],legal=snap["legal"],
                length=snap["length"],action=a,recovered=None,trapped=0,collision=0)))
    reports=[]
    for t in range(1,101):
        if not live:
            break
        logits=policy([g for g,x in live])
        next_batch=[]
        for (g,x),z in zip(live,logits,strict=True):
            legal,paths=masks(g.body,g.g.direction,g.food,g.free)
            a=x["action"] if t==1 else int(z.argmax())
            if t==1:
                assert legal==x["legal"]
                x.update(student=int(z.argmax()),kept=int(bool(paths&(1<<a))))
                if not x["kept"] and legal&(1<<a):
                    x["recovered"]=0
            elif x["recovered"]==0 and paths&(1<<a):
                x["recovered"]=1
            g.advance("M0",np.eye(3)[a])
            end=g.g.end_reason
            if not legal:
                x["trapped"]=1
            if end and end.endswith("collision"):
                x["collision"]=1
            if end or t==100 or t in (10,50):
                gain=len(g.body)-x["length"]
                for h in (10,50,100):
                    if h==t or end and h>t:
                        missing=end=="no_food_limit" and h>t
                        x[f"alive{h}"]=None if missing else 1-x["collision"]
                        x[f"gain{h}"]=None if missing else gain
            if end or t==100:
                x.update(end=end or "horizon",live=t-x["collision"],gain=gain,
                         drop_trapped=x["trapped"] if x["recovered"] is not None else None)
                reports.append(x)
            else:
                next_batch.append((g,x))
        live=next_batch
    return reports


METRICS=("gain","kept","collision","trapped","live","alive10","alive50","alive100",
         "gain10","gain50","gain100","recovered","drop_trapped")


def contrast(p):
    cases=read(ROOT/"cases.json")
    p.stage("aggregation",detail="初手と後続を独立に交換",evaluated=0,total_evaluations=len(cases)*20)
    original={}
    for key in {(x["letter"],x["split"]) for x in cases}:
        for row in read(gamefile(*key))["rows"]:
            original[key,row["seed"]]=row
    start,done=perf_counter(),0
    summary=defaultdict(list)
    logs=[]
    for tag in sorted({x["context"] for x in cases}):
        selected=[x for x in cases if x["context"]==tag]
        states=[(x,restore(original[(x["letter"],x["split"]),x["seed"]],x)) for x in selected]
        for l in LABELS:
            index=defaultdict(lambda:defaultdict(list))
            for m in ALL:
                name=m+"-"+l
                policy=ev.BatchPolicy(model(name))
                for j in range(0,len(states),20):
                    guarded(p)
                    target=ROOT/"branches"/f"{tag}-{name}-{j}.json"
                    chunk=states[j:j+20]
                    if not target.exists():
                        save(target,simulate(policy,chunk))
                    results=read(target)
                    assert len(results)==3*len(chunk)
                    for x in results:
                        index[x["seed"]][m].append(dict(context=tag,letter=l,**x))
                    done+=len(chunk)
                    speed=done/(perf_counter()-start)
                    p.update(evaluated=done,detail=f"{tag} {name}",speed=speed,remaining_s=(len(cases)*20-done)/speed)
                del policy
            for block in index.values():
                for row in factorial(block):
                    logs.append(row)
                    for key in (row["group"],"all"):
                        summary[tag,row["method"],key,row["arm"]].append(row)
    assert len(logs)==len(cases)*5*12
    assert all(r["action"]==r["student"] for r in logs if r["arm"] in ("00","11"))
    save(ROOT/"branches.json",logs)
    report=[]
    for (tag,m,key,arm),group in sorted(summary.items()):
        info=dict(source=tag,method=m,group=key,arm=arm,n=len(group))
        for k in METRICS:
            valid=[x[k] for x in group if x[k]!=None]
            info[k]=mean(valid) if valid else None
            info[k+"_n"]=len(valid)
        report.append(info)
    table("counterfactual",report)
