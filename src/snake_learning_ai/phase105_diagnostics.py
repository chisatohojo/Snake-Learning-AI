"""Read-only lower-bound audit of fixed AS1 trajectories, with first-action forks."""
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np

from .afterstate import GAMMA, OrderObservation, candidates, evaluate_branches
from .phase101 import episode
from .phase102_analysis import fork
from .phase103 import guard, load_protocol
from .phase104_analysis import loop_details
from .phase105 import PLAN
from .phase906_space import options, static

TOL = PLAN["tolerance"]


def band(n):
    return 3 if n<10 else min(100,n//10*10)


def lower(reward,terminal):
    """At most one negative reward, at termination. A reset is not another reward."""
    return reward if terminal else reward-GAMMA


def compare(q,safe,action):
    assert action==int(np.argmax(q)) and action not in safe and q[action]==-1
    best = max(safe,key=lambda a:q[a])
    gap = float(q[action])-float(q[best])
    assert gap>=0
    return best,gap,"tie" if gap==0 else "near" if gap<=TOL else "strict"


def measure(totals,frame):
    """Contribution of one decision. No rounding before exact comparisons."""
    totals["states"] += 1
    for b in frame["branches"]:
        q,u,r = b["q"],b["u"],b["r"]
        if u is None:
            assert q==r
            totals["terminal"] += 1
            continue
        assert r in (0,1) and np.isfinite(q) and np.isfinite(u)
        du = max(0.,-1.-u)
        dq = max(0.,lower(r,False)-q)
        totals["valid"] += 1
        totals["u_below"] += int(du>0)
        totals["u_clear"] += int(du>TOL)
        totals["q_below_bound"] += int(dq>0)
        totals["q_clear"] += int(dq>TOL)
        totals["q_below_collision"] += int(q<-1)
        totals["q_equal_collision"] += int(q==-1)
        totals["u_sum"] += u
        totals["q_sum"] += q
        totals["du"] += du
        totals["dq"] += dq
        totals["max_du"] = max(totals["max_du"],du)
        totals["max_dq"] = max(totals["max_dq"],dq)
        for k,v in (("tiny",0<du<=TOL),("small",TOL<du<=.01),("medium",.01<du<=.1),("large",du>.1)):
            totals[k] += int(v)


def alternative(env,game,scorer,action):
    """After the first action the rollout always uses the unmodified greedy network."""
    before = deepcopy(game)
    frames = []
    out,moves = fork(env,game,scorer,action,frames)
    assert game.snake==before.snake and game.info()==before.info() and game.direction==before.direction
    assert game.rng.bit_generator.state==before.rng.bit_generator.state and np.array_equal(game.board,before.board)
    assert moves[0]==action
    blocked = all(b["r"]==-1 for b in frames[-1]["branches"])
    return dict(**out,forced=out["collision"] and blocked,
                **{f"alive{n}":out["survival"]>=n for n in (10,50,100)})


def decision(env,copy,scorer,frame,name,group,row):
    game = env.unwrapped._game
    action = frame["action"]
    body = frame["body"]
    obs = env.observation(env.unwrapped._observation(game))
    bs = candidates(obs,game.steps_without_food)
    raw = scorer.infer(bs)
    q = evaluate_branches(bs,raw)
    assert np.isfinite(raw).all() and np.array_equal(q,[b["q"] for b in frame["branches"]])
    assert action==int(q.argmax()) and bs[action].reward==-1
    safe = [a for a,b in enumerate(bs) if b.reward!=-1]
    assert sum(1<<a for a in safe)==options(body,game.direction)
    base = dict(group=group,trial=name,seed=row["seed"],i=game.steps,length=len(body),
                band=band(len(body)),food=frame["food"],head=body[0],direction=game.direction,
                selected=action,reason=row["end_reason"],n_safe=len(safe))
    records = []
    for a,b in enumerate(bs):
        branch = frame["branches"][a]
        assert branch["r"]==b.reward and (branch["u"] is None)==b.terminated
        check = deepcopy(game)
        event = check.advance(a)
        assert b.reward=={"food":1,"move":0,"collision":-1}[event] and b.reason==check.end_reason
        position = [y*20+x for x,y in check.snake]
        assert position==branch["body"]
        spatial = static(position,check.direction,branch["food"]) if a in safe else {}
        u = branch["u"]
        bound = lower(b.reward,b.terminated)
        records.append(dict(**base,action=a,chosen=a==action,r=b.reward,terminated=b.terminated,
                            truncated=b.truncated,end=b.reason,raw_u=float(raw[a]),u=u,
                            future=branch["future"],q=float(q[a]),bound=bound,
                            u_shortfall=None if u is None else max(0.,-1.-u),
                            q_shortfall=max(0.,bound-float(q[a])),
                            tail=spatial.get("tail"),free=spatial.get("free"),split=spatial.get("split"),
                            safe_after=spatial.get("safe")))
    if not safe:
        return records,None,[]
    best,gap,kind = compare(q,safe,action)
    # The highest-Q safe action is frozen before examining any fork outcome.
    outcomes = {a:alternative(copy,game,scorer,a) for a in [action,*safe]}
    assert outcomes[action]["end"]==row["end_reason"] and outcomes[action]["survival"]==0
    hindsight = max(safe,key=lambda a:(outcomes[a]["survival"],outcomes[a]["gain"]))
    event = dict(**base,best_safe=best,hindsight=hindsight,gap=gap,comparison=kind,
                 safe_q=float(q[best]),safe_u=float(raw[best]),min_shortfall=min(records[a]["u_shortfall"] for a in safe))
    arms = [dict(**base,action=a,actual=a==action,best_safe=a==best,hindsight=a==hindsight,**v)
            for a,v in outcomes.items()]
    return records,event,arms


def audit(p,name,group,rows,scorer):
    totals = defaultdict(Counter)
    results = dict(choices=[],events=[],arms=[],losses=[],cycles=[],phases=[])
    protocol = load_protocol()
    with OrderObservation(protocol.make_env()) as env,OrderObservation(protocol.make_env()) as copy:
        for j,row in enumerate(rows):
            guard(p,384)
            p.update(detail=f"{name} {group} U・Q 完全軌跡照合 {j+1}/100")
            result,frames = episode(env,row["seed"],scorer,capture=True)
            assert result==row
            collision = row["end_reason"].endswith("_collision")
            tail = None
            for i,f in enumerate(frames):
                last = collision and i==len(frames)-1
                kind = ("avoidable" if row["counts"]["avoidable"] else "forced") if last else "ordinary"
                n = len(f["body"])
                measure(totals[kind,band(n)],f)
                path = static(f["body"],f["direction"],f["food"])["tail"]
                if tail and not path:
                    results["losses"].append(dict(group=group,trial=name,seed=row["seed"],i=i,length=n,
                        band=band(n),delay=len(frames)-i if collision else None,followed=len(frames)-i))
                tail = path
            if row["loop"]:
                summary,series = loop_details(group,name,row["seed"],frames)
                results["cycles"].append(summary)
                results["phases"].extend(series)
            if collision:
                env.reset(seed=row["seed"])
                for a in row["actions"][:-1]:
                    env.step(a)
                candidates_,item,arms = decision(env,copy,scorer,frames[-1],name,group,row)
                assert bool(item)==bool(row["counts"]["avoidable"])
                results["choices"].extend(candidates_)
                if item:
                    results["events"].append(item)
                    results["arms"].extend(arms)
    results["bins"] = [dict(group=group,trial=name,kind=k,band=l,counts=dict(c)) for (k,l),c in totals.items()]
    return results
