"""Paired, single intervention rollouts from fixed M0 decisions (no retraining)."""
from copy import deepcopy
from statistics import mean
from time import perf_counter
import numpy as np
import torch

from .phase129_run import (prev,ALL,ROOT,LABELS,read,save,table,guarded,path,model,ev)
from .phase121_label import replay,masks,query
from .phase113_search import spaces,spatial


from .phase128_branch import select,restore,metrics,compare,play


def shared_cases():
    wanted = {x["seed"]:x for x in read(ROOT/"common.json")}
    for l in LABELS:
        for row in read(prev.archive("L1-"+l)/"roll.json")["rows"]:
            if row["seed"] not in wanted:
                continue
            site = wanted[row["seed"]]
            for i,b,d,f,h,free,a in replay(row):
                if i==site["at"]:
                    legal,tails = masks(b,d,f,free)
                    assert a==site["collected"] and legal&~tails&(1<<a) and tails&(1<<site["teacher"])
                    yield row,dict(**site,kind="L1",valid=True,legal=legal,tails=tails,length=len(b),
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
                if not (x["legal"] & (1<<action)) and action!=x["student"]:
                    continue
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


def contrast(p):
    cases = list(shared_cases())
    assert len(cases)==200
    p.stage("aggregation",detail="独立200盤面と自律初回混在から分岐",evaluated=0,total_evaluations=220)
    raw,pairs,summary = [],[],[]
    start = perf_counter()
    done = 0
    for name in (m+"-"+l for m in ALL for l in LABELS):
        policy = ev.BatchPolicy(model(name,3))
        for j in range(-1,10):
            guarded(p)
            context = "own" if j<0 else "common"
            target = ROOT/"branches"/((name if j<0 else f"shared-{name}-{j}")+".json")
            if not target.exists():
                results = (play(policy,name,read(path("fixed",name,"M0"))["rows"]) if j<0 else
                           common(policy,name,cases[j*20:j*20+20]))
                save(target,results)
            results = read(target)
            pairs.extend(dict(context=context,**x) for x in compare(results))
            for x in results:
                small = {k:v for k,v in x.items() if k not in ("frames","body","probabilities","letter","collected")}
                raw.append(dict(context=context,collected=x.get("collected"),**small,
                           confidence=max(x["probabilities"]),**metrics(x)))
            done += 1
            rate = done/(perf_counter()-start)
            p.update(evaluated=done,detail=f"{name} {context} {len(raw)}分岐",speed=rate,remaining_s=(220-done)/rate)
        del policy
        torch.cuda.empty_cache()
    for context in ("own","common"):
        for m in ALL:
            for tag in ("teacher-student","keep-drop"):
                group = [x for x in pairs if x["context"]==context and x["comparison"]==tag and x["name"].startswith(m)]
                for metric in metrics(results[0]):
                    a,b = "left_"+metric,"right_"+metric
                    good = [x for x in group if x[a] is not None and x[b] is not None]
                    left,right = [mean(x[k] for x in good) if good else None for k in (a,b)]
                    summary.append(dict(context=context,method=m,comparison=tag,metric=metric,n=len(good),missing=len(group)-len(good),
                         left=left,right=right,delta=left-right if good else None,
                         higher=sum(x[a]>x[b] for x in good),lower=sum(x[a]<x[b] for x in good)))
    table("branches",raw)
    table("contrasts",pairs)
    table("counterfactual",summary)
    paired_outcomes(raw)


def paired_outcomes(raw):
    # Same states across methods. Condition on choosing a retained path
    # instead of V0's safe drop, with each branch continuing its own M0.
    games = {(v["model"],v["seed"]):v for v in raw if v["context"]=="common" and v["action"]==v["student"]}
    assert len(games)==4000
    table("common_student",list(games.values()))
    rows = []
    for (name,seed),x in games.items():
        y = games["V0-"+name[-1],seed]
        rows.append(dict(name=name,seed=seed,corrected=int(y["legal"]&(1<<y["action"])!=0 and not y["kept"] and x["kept"]),
                         kept=x["kept"],alive100=x["alive100"],gain=x["gain"],base_alive=y["alive100"],
                         base_gain=y["gain"],same=int(x["action"]==y["action"])))
    table("common_changes",rows)
