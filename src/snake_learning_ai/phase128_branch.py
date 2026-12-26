"""Paired, single intervention rollouts from fixed M0 decisions (no retraining)."""
from copy import deepcopy
from statistics import mean
from time import perf_counter
import numpy as np
import torch

from .phase128_run import (ALL,ROOT,LABELS,read,save,table,guarded,path,model,ev)
from .phase121_label import replay,masks,query
from .phase113_search import spaces,spatial


def select_first(row):
    seen = set()
    for i,b,d,f,h,free,a in replay(row):
        if not h:
            seen.clear()
        legal,tails = masks(b,d,f,free)
        if tails and tails!=legal:
            route,kind,meta = query(b,d,f,h,seen)
            return dict(seed=row["seed"],at=i,student=a,teacher=route[0],kind=kind,
                        valid=meta["outcome"]=="valid",legal=legal,tails=tails,length=len(b),hunger=h,
                        body=list(b),face=d,food=f)
        seen.add(b)


def select(rows):
    counts = {True:20,False:10}
    result = []
    for row in rows:
        decision = select_first(row)
        if not decision or not decision["valid"]:
            continue
        disagree = decision["student"]!=decision["teacher"]
        if counts[disagree]:
            result.append((row,decision))
            counts[disagree] -= 1
        if not sum(counts.values()):
            break
    return result


def restore(row,site):
    game = ev.Track(row["seed"],False)
    for a in row["actions"][:site["at"]]:
        game.advance("M0",np.eye(3)[int(a)])
    assert not game.g.end_reason and list(game.body)==site["body"]
    assert (game.food,game.g.direction,game.g.steps_without_food)==(site["food"],site["face"],site["hunger"])
    return game


def play(policy,name,episodes):
    snapshots = select(episodes)
    active = []
    for row,x in snapshots:
        original = restore(row,x)
        for a in range(3):
            if (1<<a)&x["legal"] or a==x["student"]:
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
                assert logits.argmax()==x["student"]
            legal,paths = masks(g.body,g.g.direction,g.food,g.free)
            if x["action"]==x["student"]:
                assert int(row["actions"][x["at"]+t])==action and row["apples"][len(g.body)-3]==g.food
            x["frames"].append(dict(b=list(g.body),f=g.food,a=action,safe=bool(legal&(1<<action)),
                                    path=bool(paths&(1<<action)),p=probs.tolist()))
            g.advance("M0",np.eye(3)[action])
            if g.g.end_reason or t==99:
                if x["action"]==x["student"]:
                    assert min(row["steps"]-x["at"],100)==t+1
                    if row["steps"]-x["at"]<=100:
                        assert row["end_reason"]==g.g.end_reason
                x.update(end=g.g.end_reason or "horizon",duration=t+1,
                         score=g.g.info()["food_eaten"]+3-x["length"])
                results.append(x)
            else:
                future.append((row,g,x))
        active = future
    return results


def metrics(x):
    hit = x["end"].endswith("collision")
    kept = x["frames"][0]["path"]
    summary = dict(gain=x["score"],ate=int(x["score"]>0),kept=int(kept),
              recovered=int(any(v["path"] for v in x["frames"][1:])) if not kept and x["frames"][0]["safe"] else None,
              live=x["duration"]-int(hit),collision=int(hit),wall=int(x["end"]=="wall_collision"),
              self_hit=int(x["end"]=="self_collision"),timeout=int(x["end"]=="no_food_limit"))
    for horizon in (10,50,100):
        summary[f"alive{horizon}"] = (None if summary["timeout"] and x["duration"]<horizon else
                                      int(not hit or x["duration"]>horizon))
    return summary


def compare(results):
    """One vote per board, including when there are two safe actions of one type."""
    by_seed = {}
    for x in results:
        by_seed.setdefault(x["seed"],[]).append(x)
    for seed,group in by_seed.items():
        x = group[0]
        def arm(a):
            return [v for v in group if v["action"]==a]
        for tag,left,right in (
            ("teacher-student",arm(x["teacher"]),arm(x["student"])),
            ("keep-drop",[v for v in group if v["frames"][0]["path"]],
                [v for v in group if v["frames"][0]["safe"] and not v["frames"][0]["path"]])):
            if tag=="teacher-student" and x["teacher"]==x["student"]:
                continue
            rec = dict(name=x["model"],seed=seed,comparison=tag)
            for k in metrics(x):
                for prefix,subset in (("left",left),("right",right)):
                    values = [metrics(v)[k] for v in subset]
                    rec[prefix+"_"+k] = mean(values) if None not in values else None
            yield rec


def contrast(p):
    p.stage("aggregation",detail="固定M0の初回混在から分岐",evaluated=0,total_evaluations=20)
    raw,pairs,summary = [],[],[]
    start = perf_counter()
    for j,name in enumerate((m+"-"+l for m in ALL for l in LABELS),1):
        guarded(p,0)
        target = ROOT/"branches"/(name+".json")
        if not target.exists():
            results = play(ev.BatchPolicy(model(name,3)),name,read(path("fixed",name,"M0"))["rows"])
            save(target,results)
            torch.cuda.empty_cache()
        results = read(target)
        pairs.extend(compare(results))
        for x in results:
            small = {k:v for k,v in x.items() if k not in ("frames","body","probabilities")}
            raw.append(dict(**small,confidence=max(x["probabilities"]),**metrics(x)))
        p.update(evaluated=j,detail=f"{name} 単手変更 {len(raw)}分岐",remaining_s=(20-j)*(perf_counter()-start)/j)
    for m in ALL:
        for tag in ("teacher-student","keep-drop"):
            group = [x for x in pairs if x["comparison"]==tag and x["name"].startswith(m)]
            for metric in metrics(results[0]):
                a,b = "left_"+metric,"right_"+metric
                good = [x for x in group if x[a] is not None and x[b] is not None]
                left,right = [mean(x[k] for x in good) if good else None for k in (a,b)]
                summary.append(dict(method=m,comparison=tag,metric=metric,n=len(good),missing=len(group)-len(good),
                     left=left,right=right,delta=left-right if good else None,
                     higher=sum(x[a]>x[b] for x in good),lower=sum(x[a]<x[b] for x in good)))
    table("branches",raw)
    table("contrasts",pairs)
    table("counterfactual",summary)
