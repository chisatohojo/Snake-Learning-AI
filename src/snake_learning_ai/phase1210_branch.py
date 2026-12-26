"""Paired, single intervention rollouts from fixed M0 decisions (no retraining)."""
from copy import deepcopy
from statistics import mean
from time import perf_counter
import numpy as np
import torch

from .phase1210_run import (prev,ALL,ROOT,LABELS,read,save,table,guarded,path,model,ev)
from .phase121_label import replay,masks,query
from .phase113_search import spaces,spatial


from .phase128_branch import restore,metrics
from .phase129_branch import shared_cases as original
from .phase1210_mix import change
from collections import defaultdict


def shared_cases():
    wanted = {x["seed"]:x for x in read(ROOT/"common.json")}
    for l in LABELS:
        for row in read(prev.archive("U2-"+l,ROOT)/"roll.json")["rows"]:
            if row["seed"] not in wanted:
                continue
            site = wanted[row["seed"]]
            for i,b,d,f,h,free,a in replay(row):
                if i==site["at"]:
                    legal,tails = masks(b,d,f,free)
                    assert a==site["collected"] and tails and tails!=legal and legal&(1<<site['teacher'])
                    yield row,dict(**site,kind="U2",valid=True,legal=legal,tails=tails,length=len(b),
                                   hunger=h,body=list(b),face=d,food=f)
                    break


def common(policy,name,snapshots):
    active = []
    for row,x in snapshots:
        original = restore(row,x)
        for a in range(3):
            active.append((row,deepcopy(original),dict(**x,model=name,action=a,frames=[])))
    assert 0<len(active)<=100
    results = []
    for t in range(100):
        if not active:
            break
        scores = policy([g for _,g,_ in active])
        future = []
        for (row,g,x),logits in zip(active,scores,strict=True):
            probs = np.exp(logits-logits.max())
            probs /= probs.sum()
            action = x["action"] if not t else int(logits.argmax())
            if not t:
                x["probabilities"] = probs.tolist()
                x["student"] = int(logits.argmax())
            legal,paths = masks(g.body,g.g.direction,g.food,g.free)
            x["frames"].append(dict(b=list(g.body),f=g.food,a=action,safe=bool(legal&(1<<action)),
                                    path=bool(paths&(1<<action)),p=probs.tolist()))
            g.advance("M0",np.eye(3)[action])
            if g.g.end_reason or t==99:
                x.update(end=g.g.end_reason or "horizon",duration=t+1,
                         score=g.g.info()["food_eaten"]+3-x["length"])
                results.append(x)
            else:
                future.append((row,g,x))
        active = future
    return results


def factorial(block):
    # Each action is generated once per continuation policy.
    decisions = {m:g[0]["student"] for m,g in block.items()}
    def at(first,follow):
        return next(row for row in block[follow] if row["action"]==decisions[first])
    for method in ALL[1:]:
        group = change(at("W0","W0"),at(method,method))
        for first,follow,arm in [("W0","W0","00"),(method,"W0","10"),("W0",method,"01"),(method,method,"11")]:
            yield dict(method=method,group=group,arm=arm,**at(first,follow))


def contrast(p):
    p.stage("aggregation",detail="独立L1・U2共通盤面の2×2分岐",evaluated=0,total_evaluations=400)
    start,done = perf_counter(),0
    summary = defaultdict(list)
    for context,cases in (("L1",list(original())),("U2",list(shared_cases()))):
        assert len(cases)==200 and len({g["seed"] for g,_ in cases})==200
        raw = []
        for l in LABELS:
            index = defaultdict(lambda:defaultdict(list))
            for m in ALL:
                name = m+"-"+l
                policy = ev.BatchPolicy(model(name,3))
                for j in range(10):
                    guarded(p)
                    target = ROOT/"branches"/f"{context}-{name}-{j}.json"
                    if not target.exists():
                        save(target,common(policy,name,cases[j*20:j*20+20]))
                    results = read(target)
                    assert len(results)==60
                    for x in results:
                        compact = dict(context=context,letter=l,seed=x["seed"],student=x["student"],teacher=x["teacher"],
                            legal=x["legal"],paths=x["tails"],action=x["action"],length=x["length"],at=x["at"],**metrics(x))
                        index[x["seed"]][m].append(compact)
                    done += 1
                    rate = done/(perf_counter()-start)
                    p.update(evaluated=done,detail=f"{context} {name} 初手と後続の分離",speed=rate,remaining_s=(400-done)/rate)
                del policy
            for block in index.values():
                for row in factorial(block):
                    raw.append(row)
                    for group in (row["group"],"all"):
                        summary[context,row["method"],group,row["arm"]].append(row)
        assert len(raw)==12000
        table("branches_"+context,raw)
    report = []
    for (source,method,key,arm),group in sorted(summary.items()):
        info = dict(source=source,method=method,group=key,arm=arm,n=len(group))
        for k in ("gain","kept","ate","self_hit","wall","collision","live","timeout","alive10","alive50","alive100","recovered"):
            good = [x[k] for x in group if x[k] is not None]
            info[k] = mean(good) if good else None
            info[k+"_n"] = len(good)
        report.append(info)
    table("counterfactual",report)
    delta = []
    for (s,m,k,arm),group in sorted(summary.items()):
        if arm!="00":
            continue
        cells = [summary[s,m,k,i] for i in ("00","10","01","11")]
        for metric in ("gain","alive100","alive50","alive10","ate","self_hit","wall","kept"):
            valid = [v for v in zip(*[[x[metric] for x in cell] for cell in cells],strict=True) if None not in v]
            if valid:
                a,b,c,d = map(sum,zip(*valid))
                delta.append(dict(source=s,method=m,group=k,metric=metric,n=len(valid),first=b-a,
                               follow=c-a,total=d-a,interaction=d-b-c+a))
    table("branch_change",delta)
