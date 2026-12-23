"""Small development-only follow-up. No access to the future apple or environment RNG."""
from .phase112 import (PILOT, ROOT, PUBLIC, Progress, guard, read, run, search,
                       table, TURNS, FULL, BITS, moves)
from .phase112_analysis import heads

LIMIT=2000
MAX_CALLS=64


def advance_path(body,direction,apple,plan):
    empty=FULL ^ sum(BITS[i] for i in body)
    for i,a in enumerate(plan):
        rewards,targets=moves(body,direction,apple,empty)
        eat=rewards[a]
        assert eat==int(i==len(plan)-1)
        x=targets[a]
        empty &= ~BITS[x]
        if not eat and x!=body[-1]:
            empty |= BITS[body[-1]]
        body=(x,)+(body if eat else body[:-1])
        direction=(direction+TURNS[a])%4
    return body,direction,empty


def chance(body,d,apple):
    """Equal mass for all possible placements, following a fixed next-apple plan.

    A limited subtree contributes only to the upper bound. These are bounds on
    success of this prescribed policy, not on the optimal control problem.
    """
    from collections import deque
    q=deque([(body,d,apple,1.)])
    success=failed=unknown=0.
    visited=calls=0
    while q and calls<MAX_CALLS:
        b,heading,f,mass=q.popleft()
        last=len(b)==398
        result=search(b,heading,f,0,limit=LIMIT,next_food_only=not last)
        calls+=1
        visited+=result["visited"]
        if result["status"]=="limit":
            unknown+=mass
        elif result["status"]=="exhausted":
            failed+=mass
        elif last:
            success+=mass
        else:
            new,direction,free=advance_path(b,heading,f,result["plan"])
            probability=mass/free.bit_count()
            while free:
                bit=free & -free
                q.append((new,direction,bit.bit_length()-1,probability))
                free ^= bit
    unknown+=sum(x[-1] for x in q)
    assert abs(success+failed+unknown-1)<1e-8
    return dict(calls=calls,visited=visited,success=success,failure=failed,unknown=unknown,
                guaranteed=abs(success-1)<1e-10)


def experiment(p):
    p.stage("pilot",detail="開発環境のみ・未知の次餌配置に確率分岐")
    rows=[]
    for seed in PILOT:
        guard(p,768)
        t,*_=run("P0",seed)
        track=heads(t)
        for i in ((t["length"]>=390)&(t["length"]<=397)&(t["hunger"]==0)).nonzero()[0].tolist():
            n=int(t["length"][i])
            body=tuple(track[i+3-n:i+3].tolist()[::-1])
            rows.append(dict(seed=seed,empty=400-n,**chance(body,int(t["dir"][i]),int(t["food"][i]))))
    assert [(r["seed"],r["empty"]) for r in rows]==[(r["seed"],r["empty"]) for r in read(PUBLIC/"feasibility.json")]
    table("chance",rows)


if __name__=="__main__":
    with Progress(ROOT,"11.2",resume=True) as progress:
        experiment(progress)
