"""Paired, history-preserving counterfactuals at collisions and tail-path losses."""
from copy import deepcopy
import json
from statistics import mean
from time import perf_counter

import numpy as np

from . import phase105, phase106, phase108
from .afterstate import OrderObservation, Scorer
from .phase103 import guard, load_protocol, read, replace_result
from .phase107_analysis import loss_windows
from .phase108_branch import snapshot, body_of, simulate, compare
from .phase109 import ROOT, RUN, PLAN, STOP, NAMES
from .phase109_eval import METHODS, SEEDS, records

LAGS = PLAN["branch"]["lags"]
assert PLAN["branch"]["horizon"]==100


def positions(t,end):
    impacts = {}
    if end["length"]>=60 and end["end_reason"].endswith("_collision"):
        impacts = {len(t)-1-lag:lag for lag in LAGS}
        assert min(impacts)>=0
    losses = np.flatnonzero(loss_windows(t,end["end_reason"])[0] & (t["length"]>=60))-1
    return impacts,set(losses.tolist())


def preserve(rows):
    """Use original Q only among alternative actions with a path after one step."""
    candidates = [r for r in rows if not r["actual"] and r["tail_after"]]
    return max(candidates,key=lambda r:(r["q"],-r["action"]),default=None)


def forks(env,seed,scorer,trace,end):
    impacts,losses=positions(trace,end)
    obs,_=env.reset(seed=seed)
    game=env.unwrapped._game
    history,arrays={},{}
    outcomes,choices=[],[]
    for i,action in enumerate(trace["action"]):
        if i in impacts or i in losses:
            saved=snapshot(game)
            rows=[]
            try:
                for a in range(3):
                    env.unwrapped._game=deepcopy(game)
                    t,info,row=simulate(env,obs.copy(),history.copy(),scorer,a,recovery=True)
                    np.testing.assert_array_equal(t["q"][0],trace["q"][i])
                    if a==action:
                        np.testing.assert_array_equal(t,trace[i:i+100])
                        if len(trace)-i<=100:
                            assert info==end
                        if i in impacts:
                            assert row["life"]==impacts[i]
                    if i in impacts:
                        arrays[f"l{impacts[i]}a{a}"]=t
                    rows.append(dict(row,lag=len(trace)-1-i,start=i,length=len(game.snake),
                                     seed=seed,end_length=end["length"],q=float(t["q"][0,a])))
            finally:
                env.unwrapped._game=game
            assert saved==snapshot(game)
            compare(rows,int(action))
            if i in impacts:
                outcomes.extend(rows)
            if i in losses:
                assert rows[action]["tail_before"] and not rows[action]["tail_after"]
                chosen=preserve(rows)
                choices.extend(dict(r,preserving=r is chosen,loss_length=int(trace["length"][i+1]))
                               for r in rows)
        phase106.visit(history,body_of(game),game.direction,int(obs[2].argmax()),i)
        obs,r,done,cut,info=env.step(int(action))
        phase106.reset_history(history,r,done or cut)
    assert info==end and len(outcomes)==3*len(impacts) and len(choices)==3*len(losses)
    return arrays,outcomes,choices


def branch(p):
    assert read(ROOT/"fixed-verified.json")==dict(exact=2000)
    p.stage("aggregation",detail="体長60以上の衝突と退路喪失を全抽出")
    targets={}
    n=0
    for method in METHODS:
        for name in NAMES:
            trial=method+name[3:]
            targets[trial]=[]
            for seed in SEEDS:
                t,end=records(4,trial,seed)["F0"]
                impacts,losses=positions(t,end)
                total=len(losses|set(impacts))*3
                if total:
                    targets[trial].append((seed,total))
                    n+=total
    start=perf_counter()
    done=0
    for trial,seeds in targets.items():
        folder=ROOT/"branches"/trial
        folder.mkdir(parents=True,exist_ok=True)
        guard(p,1024)
        model=phase105.RUN if trial.startswith("AS1") else RUN
        scorer=Scorer(model.load(trial,STOP),"cuda")
        with OrderObservation(load_protocol().make_env()) as env:
            for seed,size in seeds:
                guard(p,768)
                path=folder/f"{seed}.npz"
                if not path.exists():
                    t,end=records(4,trial,seed)["F0"]
                    arrays,rows,losses=forks(env,seed,scorer,t,end)
                    tmp=path.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream,rows=json.dumps(rows),losses=json.dumps(losses),**arrays)
                    replace_result(tmp,path)
                done+=size
                p.update(trial=trial,seed=NAMES["AS2-"+trial[-1]],detail=f"衝突・退路喪失前 {done:,}/{n:,}分岐",
                         remaining_s=(n-done)*(perf_counter()-start)/done+250)
        del scorer


def avg(group,key):
    values=[r[key] for r in group if r[key] is not None]
    return mean(values) if values else None


def aggregate(data,output):
    rows,losses=[],[]
    for (method,m,f,letter,s),rec in data.items():
        if m!=4 or f!="F0" or rec["length"]<60:
            continue
        trial=rec["trial"]
        impacts,starts=positions(*records(4,trial,s)["F0"])
        if not (impacts or starts):
            continue
        with np.load(ROOT/"branches"/trial/f"{s}.npz",allow_pickle=False) as z:
            hits=json.loads(z["rows"].item())
            lost=json.loads(z["losses"].item())
            assert len(hits)==len(impacts)*3 and len(lost)==len(starts)*3
            rows.extend(dict(method=method,trial=trial,**r) for r in hits)
            losses.extend(dict(method=method,trial=trial,**r) for r in lost)
    output("branches",rows)
    output("before_loss",losses)
    prior=read(phase108.PUBLIC/"branches.json")
    assert len(prior)==5280
    for r in prior:
        ref=data[r["method"],3,"F0",r["trial"][-1],r["seed"]]
        assert ref["length"]==r["end_length"] and ref["steps"]-1==r["start"]+r["lag"]
        if r["actual"]:
            assert r["life"]==r["lag"] and r["reason"]==ref["end_reason"]
    summary=[]
    preservation=[]
    for method in METHODS:
        events=[x for x in losses if x["method"]==method and x["actual"]]
        chosen=[x for x in losses if x["method"]==method and x["preserving"]]
        preservation.append(dict(method=method,events=len(events),available=len(chosen),
            rate=len(chosen)/len(events) if events else None,
            improved=sum(x["passed"] for x in chosen),worse=sum(x["life_delta"]<0 for x in chosen),
            **{k:avg(chosen,k) for k in ("life","gain","life_delta","food_delta","kept","survived100")}))
        for m,sample in ((3,prior),(4,rows)):
            for lag in LAGS:
                group=[r for r in sample if r["method"]==method and r["lag"]==lag]
                for rule in ("actual","best","alternative"):
                    selected=[r for r in group if r[rule]]
                    assert len(selected)*3==len(group)
                    summary.append(dict(method=method,m=m,lag=lag,rule=rule,n=len(selected),
                        spatial_n=sum(r["free_after"] is not None for r in selected),
                        timeouts=sum(r["reason"]=="no_food_limit" for r in selected),
                        clears=sum(r["reason"]=="board_filled" for r in selected),
                        recoveries=sum(r["recovery"] is not None for r in selected) if m==4 else None,
                        **{k:avg(selected,k) for k in ("passed","plus10","plus50","survived100","life","life_delta",
                            "gain","food_delta","tail_before","tail_after","tail_delta","tail_rate","kept",
                            "free_before","free_after","free_delta","free_mean")}))
    output("preservation",preservation)
    output("branch_summary",summary)
    return [x for x in summary if x["m"]==4]
