"""Measure first recovery of the static tail path, independently of later collisions."""
from collections import defaultdict
import json
from statistics import median

import numpy as np

from .game import SnakeGame
from .phase103 import guard, load_protocol
from .phase106 import SEEDS
from .phase106_analysis import ratio
from .phase107_analysis import bands, loss_windows
from .phase109 import NAMES, PLAN
from .phase109_eval import METHODS, location

HORIZONS = PLAN["recovery"]["horizons"]


def events(trace, reason):
    """Time zero is the first disconnected decision following a connected one."""
    tail = trace["tail"]
    actions = trace["action"]
    ate = trace["reward"][np.arange(len(trace)), actions] == 1
    restores = np.flatnonzero(~tail[:-1] & tail[1:]) + 1
    for i in np.flatnonzero(loss_windows(trace, reason)[0]).tolist():
        j = int(restores.searchsorted(i))
        recovered = j < len(restores)
        end = int(restores[j]) if recovered else len(trace)
        outcome = ("recovered" if recovered else "collision" if reason.endswith("_collision")
                   else "timeout" if reason == "no_food_limit" else "clear")
        row = dict(start=i, length=int(trace["length"][i]), free=int(trace["free"][i]),
                   safe=int((trace["reward"][i]!=-1).sum()), duration=end-i,
                   latency=end-i if recovered else None, outcome=outcome,
                   food=int(ate[i:end].sum()), collision=outcome=="collision",
                   timeout=outcome=="timeout", recovered=recovered)
        for h in HORIZONS:
            row[f"after{h}"] = outcome if end-i <= h else "open"
        yield row


def replay(trace, info, seed, config):
    losses = {r["start"]:r for r in events(trace, info["end_reason"])}
    game = SnakeGame(config, np.random.default_rng(seed))
    for i, action in enumerate(trace["action"]):
        if i in losses:
            food = int(game.board.argmax())
            row = losses[i]
            assert len(game.snake)==row["length"]
            row.update(food_x=food%20, food_y=food//20, since_food=game.steps_without_food)
        game.advance(int(action))
    assert dict(game.info(),seed=seed)==info
    return list(losses.values())


def summarize(rows, counts):
    """Use event support common to both families and budgets at each exact length."""
    summary = []
    for (method,m),group in rows.items():
        for band,sl in bands():
            selected = [r for r in group if r["length"] in range(*sl.indices(401))]
            for matched in (False,True):
                w = np.array([min(x[r["length"]] for x in counts.values()) /
                              counts[method,m][r["length"]] if matched else 1. for r in selected])
                n = float(w.sum())
                def total(key, value=True):
                    return sum(v for v,r in zip(w,selected) if r[key]==value)
                recover = total("recovered")
                lat = sorted((r["latency"],v) for v,r in zip(w,selected) if r["recovered"] and v>0)
                median_latency = None
                if lat:
                    if not matched:
                        median_latency = median(a for a,_ in lat)
                    else:
                        med_idx = np.searchsorted(np.cumsum([v for _,v in lat]),recover/2)
                        median_latency = lat[med_idx][0]
                row = dict(method=method,m=m,band=band,matched=matched,n=round(n),
                           recovered=round(recover,6),recovery_rate=ratio(recover,n),
                           latency=ratio(sum(a*v for a,v in lat),recover),median=median_latency,
                           collisions=round(total("collision"),6),collision_rate=ratio(total("collision"),n),
                           timeout=round(total("timeout"),6),ate=round(sum(v for v,r in zip(w,selected) if r["food"]),6))
                for h in HORIZONS:
                    for outcome in ("recovered","collision","timeout","open","clear"):
                        value = total(f"after{h}",outcome)
                        row[f"{outcome}{h}"] = round(value,6)
                        row[f"{outcome}{h}_rate"] = ratio(value,n)
                summary.append(row)
    return summary


def diagnose(p,output,space):
    rows = defaultdict(list)
    stats = defaultdict(lambda:np.zeros((10,401),dtype=np.int64))
    config = load_protocol().config
    for m in (3,4):
        for method in METHODS:
            for trial in NAMES:
                name = method+trial[3:]
                for j,seed in enumerate(SEEDS):
                    if j%10==0:
                        guard(p,512)
                        p.update(detail=f"退路回復 {name} {m}M {j}/100")
                    with np.load(location(m,name)/f"{seed}.npz") as z:
                        t = z["F0"]
                        info = json.loads(z["ends"][0])
                        result = replay(t,info,seed,config)
                        rows[method,m].extend(dict(method=method,m=m,trial=name,seed=seed,**r) for r in result)
                        restored = np.r_[False,~t["tail"][:-1] & t["tail"][1:]]
                        assert restored.sum()==sum(r["recovered"] for r in result)
                        changed = ((z["order"]["action"]!=t["action"][:,None]) if method=="AS2"
                                   else np.zeros((len(t),2),bool))
                        fields = (np.ones(len(t)),restored,changed[:,0]&restored,changed[:,1]&restored,
                                  (~t["terminal"]).sum(1),((t["u"] < -1)&~t["terminal"]).sum(1),
                                  (t["reward"]!=-1).sum(1),((t["q"] < -1)&(t["reward"]!=-1)).sum(1),
                                  t["bounded"]!=t["action"], t["reward"][np.arange(len(t)),t["action"]]==1)
                        for k,x in enumerate(fields):
                            stats[method,m][k]+=np.bincount(t["length"],weights=x,minlength=401).astype(np.int64)
    counts = {k:np.bincount([x["length"] for x in v],minlength=401) for k,v in rows.items()}
    probes=[]
    for (method,m),a in stats.items():
        for label,sl in bands():
            n,returns,zeros,reverse,valid,u,safe,q,flips,food=map(int,a[:,sl].sum(1))
            probes.append(dict(method=method,m=m,band=label,n=n,returns=returns,
                zero_rate=ratio(zeros,returns) if method=="AS2" else None,
                reverse_rate=ratio(reverse,returns) if method=="AS2" else None,
                valid=valid,u_low=u,u_rate=ratio(u,valid),safe=safe,q_low=q,q_rate=ratio(q,safe),
                f1_changes=flips,f1_rate=ratio(flips,n)))
    for r in space:
        if r["m"]>=3 and r["mode"]=="F0" and r["letter"]=="all" and not r["matched"] and r["band"]=="all":
            assert r["lost"]==len(rows[r["method"],r["m"]])
    summary=summarize(rows,counts)
    output("recovery_events",[r for group in rows.values() for r in group])
    output("recovery",summary)
    output("value",probes)
    return summary
