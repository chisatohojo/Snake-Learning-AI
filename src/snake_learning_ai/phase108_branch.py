"""One forced move at a high-length decision, followed by frozen F0."""
from copy import deepcopy
import json
from statistics import mean
from time import perf_counter

import numpy as np

from . import phase104, phase106
from .afterstate import OrderObservation, Scorer, candidates
from .phase103 import guard, load_protocol, read, replace_result
from .phase108 import ROOT, PLAN, RUN, STOP, NAMES
from .phase108_eval import METHODS, SEEDS, records

LAGS = PLAN["branch"]["lags"]
HORIZON = PLAN["branch"]["horizon"]


def snapshot(game):
    return (game.info(),tuple(game.snake),game.direction,game.board.tobytes(),
            deepcopy(game.rng.bit_generator.state))


def body_of(game):
    return tuple(y*20+x for x,y in game.snake)


def simulate(env,obs,seen,scorer,first,*,recovery=False):
    """Run from a private game clone, preserving even the pre-fork repeat history."""
    rows=[]
    areas=[]
    tails=[]
    game=env.unwrapped._game
    for i in range(HORIZON):
        body=body_of(game)
        origin=phase106.visit(seen,body,game.direction,int(obs[2].argmax()),game.steps)
        bs=candidates(obs,game.steps_without_food)
        actions,values=phase106.decide(bs,scorer.infer(bs),origin>=0)
        a=actions[0] if i else first
        rows.append((*values,a,origin,len(body),*phase106.space(body)))
        obs,r,done,cut,info=env.step(a)
        assert (r,done,cut)==(bs[a].reward,bs[a].terminated,bs[a].truncated)
        phase106.reset_history(seen,r,done or cut)
        if r!=-1:
            free,tail,_=phase106.space(body_of(game))
            areas.append(free)
            tails.append(tail)
        if done or cut:
            break
    t=np.array(rows,dtype=phase106.TRACE)
    area=areas[0] if areas else None
    tail=tails[0] if tails else None
    row=dict(action=first,life=len(areas),gain=info["length"]-int(t[0]["length"]),
             reason=info["end_reason"] or "horizon",free_before=int(t[0]["free"]),
             tail_before=bool(t[0]["tail"]),free_after=area,tail_after=tail,
             free_delta=area-int(t[0]["free"]) if areas else None,
             tail_delta=int(tail)-int(t[0]["tail"]) if tails else None,
             tail_rate=mean(tails) if tails else None,kept=all(tails) if tails else None,
             free_mean=mean(areas) if areas else None)
    if recovery:
        connected=[row["tail_before"],*tails]
        row.update(recovery=next((i for i in range(1,len(connected))
                                  if connected[i] and not connected[i-1]),None))
    return t,info,row


def rank(row):
    return row["life"],row["gain"],-row["action"]


def compare(rows,actual):
    factual=rows[actual]
    best=max(rows,key=rank)
    alternative=max((r for r in rows if r is not factual),key=rank)
    for r in rows:
        extra=r["life"]-factual["life"]
        r.update(actual=r is factual,best=r is best,alternative=r is alternative,
                 life_delta=extra,food_delta=r["gain"]-factual["gain"],
                 passed=extra>0,plus10=extra>=10,plus50=extra>=50,
                 survived100=r["life"]>=100)


def forks(env,seed,scorer,trace,end):
    obs,_=env.reset(seed=seed)
    game=env.unwrapped._game
    history={}
    arrays={}
    outcomes=[]
    for i,action in enumerate(trace["action"]):
        lag=len(trace)-1-i
        if lag in LAGS:
            saved=snapshot(game)
            rows=[]
            try:
                for a in range(3):
                    env.unwrapped._game=deepcopy(game)
                    t,info,row=simulate(env,obs.copy(),history.copy(),scorer,a)
                    np.testing.assert_array_equal(t["q"][0],trace["q"][i])
                    if a==action:
                        np.testing.assert_array_equal(t,trace[i:])
                        assert info==end and row["life"]==lag
                    arrays[f"l{lag}a{a}"]=t
                    rows.append(dict(row,lag=lag,start=i,length=len(game.snake),seed=seed,
                                     end_length=end["length"],q=float(t["q"][0,a])))
            finally:
                env.unwrapped._game=game
            assert saved==snapshot(game)
            compare(rows,int(action))
            outcomes.extend(rows)
        if lag<=max(LAGS):
            assert len(game.snake)==trace["length"][i]
        phase106.visit(history,body_of(game),game.direction,int(obs[2].argmax()),i)
        obs,r,done,cut,info=env.step(int(action))
        phase106.reset_history(history,r,done or cut)
    assert info==end and len(outcomes)==3*len(LAGS)
    return arrays,outcomes


def branch(p):
    assert read(ROOT/"fixed-verified.json")==dict(exact=2000)
    p.stage("aggregation",detail="体長60以上の全衝突を抽出")
    started=perf_counter()
    targets={}
    for method in METHODS:
        for name in NAMES:
            trial=method+name[3:]
            targets[trial]=[]
            for s in SEEDS:
                _,end=records(3,trial,s)["F0"]
                if end["length"]>=60 and end["end_reason"].endswith("_collision"):
                    targets[trial].append(s)
    n=sum(map(len,targets.values()))
    done=0
    for trial,seeds in targets.items():
        folder=ROOT/"branches"/trial
        folder.mkdir(parents=True,exist_ok=True)
        guard(p,1024)
        model=phase104.RUN if trial.startswith("AS1") else RUN
        scorer=Scorer(model.load(trial,STOP),"cuda")
        with OrderObservation(load_protocol().make_env()) as env:
            for s in seeds:
                guard(p,768)
                path=folder/f"{s}.npz"
                if not path.exists():
                    trace,end=records(3,trial,s)["F0"]
                    arrays,rows=forks(env,s,scorer,trace,end)
                    tmp=path.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream,rows=json.dumps(rows),**arrays)
                    replace_result(tmp,path)
                done+=1
                p.update(trial=trial,seed=NAMES["AS2-"+trial[-1]],detail=f"反実仮想 {done}/{n}件・{done*24:,}分岐",
                         remaining_s=(n-done)*(perf_counter()-started)/done+180)
        del scorer


def aggregate_branches(data,output):
    rows=[]
    for (method,m,f,letter,s),rec in data.items():
        if m!=3 or f!="F0" or rec["length"]<60 or not rec["end_reason"].endswith("_collision"):
            continue
        trial=rec["trial"]
        with np.load(ROOT/"branches"/trial/f"{s}.npz",allow_pickle=False) as z:
            sample=json.loads(z["rows"].item())
            assert len(sample)==len(LAGS)*3
            rows.extend(dict(method=method,trial=trial,**r) for r in sample)
    output("branches",rows)
    summary=[]
    for method in METHODS:
        for lag in LAGS:
            group=[r for r in rows if r["method"]==method and r["lag"]==lag]
            for rule in ("actual","best","alternative"):
                chosen=[r for r in group if r[rule]]
                assert len(chosen)*3==len(group)
                def avg(k):
                    values=[r[k] for r in chosen if r[k] is not None]
                    return mean(values) if values else None
                summary.append(dict(method=method,lag=lag,rule=rule,n=len(chosen),
                    at_least60=sum(r["length"]>=60 for r in chosen),
                    spatial_n=sum(r["free_after"] is not None for r in chosen),
                    timeouts=sum(r["reason"]=="no_food_limit" for r in chosen),
                    clears=sum(r["reason"]=="board_filled" for r in chosen),
                    **{k:avg(k) for k in ("passed","plus10","plus50","survived100","life","life_delta",
                        "gain","food_delta","tail_before","tail_after","tail_delta","tail_rate","kept",
                        "free_before","free_after","free_delta","free_mean")}))
    output("branch_summary",summary)
    return summary
