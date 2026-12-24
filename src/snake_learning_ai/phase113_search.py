"""Search on immutable spatial states only. Food generation belongs to SnakeGame."""
from collections import deque
from dataclasses import dataclass
from time import perf_counter
import os
import psutil

from .phase906_space import BITS, FULL, neighbors

INF=65535
TURNS=(0,-1,1)
ORDER=(0,1,2)
START=(210,209,208)
NEXT=tuple(tuple(x+delta if 0<=x+delta<400 and abs((x+delta)%20-x%20)<=1 else -1
                 for delta in (-20,1,20,-1)) for x in range(400))
FOUR=dict(nodes=40000,calls=128,seconds=5,mib=192)
WIDTH={"B3":32,"B4":64}


def spaces(body):
    return FULL ^ sum(BITS[x] for x in body)


def cells(mask):
    while mask:
        bit=mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def spatial(head,tail,free,apple):
    """Distance to current food and reachability of a tail neighbour."""
    reached=BITS[head]
    goal=BITS[apple]
    dist=0 if head==apple else INF
    depth=0
    while True:
        adj=neighbors(reached)
        route=bool(adj & BITS[tail])
        if route and dist<INF:
            return dist,True
        new=reached | (adj & free)
        if reached==new:
            return dist,route
        depth+=1
        if dist==INF and new & goal:
            dist=depth
        reached=new


def moves(body,d,free,apple):
    for a,turn in enumerate(TURNS):
        face=(d+turn)%4
        x=NEXT[body[0]][face]
        if x<0 or not (free & BITS[x] or x==body[-1]):
            continue
        eat=x==apple
        left=(free if eat else free | BITS[body[-1]]) & ~BITS[x]
        yield a,x,face,left,eat


def anticipate(body,d,apple,order=ORDER):
    """P0/P1 until the first food, collision or timeout. Never draw an apple."""
    free=spaces(body)
    seen=set()
    actions=[]
    for _ in range(400):
        repeat=body in seen
        seen.add(body)
        best=None
        for a,x,face,left,eat in moves(body,d,free,apple):
            dist,tail=spatial(x,body[-1 if eat else -2],left,apple)
            forced=eat and (len(body)==399 or repeat)
            key=(-1 if forced else 0 if tail else 1,dist if tail else INF,order.index(a))
            if best is None or key<best[0]:
                best=key,a,x,face,left,eat,tail
        if best is None:
            return actions+[0],"collision"
        _,a,x,d,free,eat,tail=best
        actions.append(a)
        if eat:
            return actions,"safe" if tail or len(body)==399 else "lost"
        body=(x,)+body[:-1]
    return actions,"timeout"


def diverse(ranked,width):
    """Keep one per distinct head first, then fill in stable key order."""
    chosen,other,heads=[],[],set()
    for key,state in sorted(ranked,key=lambda r:r[0]):
        x=state[0][0]
        if x in heads:
            other.append(state)
        else:
            heads.add(x)
            chosen.append(state)
            if len(chosen)==width:
                break
    return chosen+other[:width-len(chosen)]


def beam(body,d,apple,width=16,*,frames=None,steps=400):
    active=[(body,d,spaces(body),b"")]
    seen=set()
    expanded=pruned=0
    for _ in range(steps):
        if frames is not None:
            frames.append([node[0][0] for node in active])
        ranked=[]
        level=set()
        for b,face,free,path in active:
            seen.add(b)
            expanded+=1
            for a,x,nd,left,eat in moves(b,face,free,apple):
                nxt=(x,)+(b if eat else b[:-1])
                if nxt in seen or nxt in level:
                    continue
                dist,route=spatial(x,nxt[-1],left,apple)
                if not route:
                    continue
                if eat:
                    return list(path)+[a],expanded,pruned
                level.add(nxt)
                man=abs(x//20-apple//20)+abs(x%20-apple%20)
                ranked.append(((dist,man,a),(nxt,nd,left,path+bytes([a]))))
        if not ranked:
            break
        active=diverse(ranked,width)
        pruned+=len(ranked)-len(active)
    return [],expanded,pruned


@dataclass
class Budget:
    """Root-wide bounds include all descendants. Timer/RAM are emergency stops."""
    nodes:int=0
    calls:int=0
    limited:bool=False
    start:float=0
    reason:str=""
    rss:int=0

    def check(self):
        if self.nodes>=FOUR["nodes"]:
            self.reason="nodes"
        elif perf_counter()-self.start>=FOUR["seconds"]:
            self.reason="time"
        elif not self.nodes%64 and psutil.Process(os.getpid()).memory_info().rss-self.rss >= (FOUR["mib"]-2)*2**20:
            self.reason="memory"
        if self.reason:
            self.limited=True
        return self.limited


def exact(body,d,apple,hunger=0,*,limit=100000,budget=None):
    """Phase 11.2 BFS with an optional shared four-cell search budget."""
    assert len(body)==398 and 0<=hunger<400 and apple not in body
    q=deque([(body,d,apple,hunger,spaces(body),b"")])
    seen={(body,d,apple):hunger}
    count=0
    while q:
        if budget is not None:
            if budget.check():
                return [],"limit",count
            budget.nodes+=1
        b,d,f,h,free,path=q.popleft()
        count+=1
        for a,x,face,left,eat in moves(b,d,free,f):
            if eat:
                if not left:
                    return list(path)+[a],"solved",count
                assert left.bit_count()==1
                nxt=(x,)+b
                food,wait=left.bit_length()-1,0
            else:
                if h==399:
                    continue
                nxt=(x,)+b[:-1]
                food,wait=f,h+1
            key=(nxt,face,food)
            if seen.get(key,400)<=wait:
                continue
            if len(seen)>=limit:
                return [],"limit",count
            seen[key]=wait
            q.append((nxt,face,food,wait,left,path+bytes([a])))
    return [],"exhausted",count


def guarantee(body,d,apple,*,budget=None,node_limit=8000,meal_limit=24):
    """A single path ending at this food, then a contingent plan per possible placement."""
    assert len(body) in (396,397) and apple not in body
    if len(body)==396 and budget is None:
        budget=Budget(start=perf_counter(),rss=psutil.Process().memory_info().rss)
    root=len(body)==396
    free=spaces(body)
    queue=deque([(body,d,free,b"")])
    seen={body}
    explored=children=0
    meals=[]
    limited=False

    def result(plan,status):
        outcomes=[s for m in meals for s in m["outcomes"]]
        partial=any(s in ("solved","guaranteed","partial") for s in outcomes)
        return plan,dict(status=status,expanded=explored+children,own=explored,
                         meals=meals,partial=partial and not plan,limited=limited,
                         calls=budget.calls if root else None,stop=budget.reason if root else "")

    while queue:
        if explored>=node_limit or (budget and budget.check()):
            limited=True
            break
        b,face,free,path=queue.popleft()
        explored+=1
        if budget:
            budget.nodes+=1
        for a,x,nd,left,eat in moves(b,face,free,apple):
            if not eat:
                if len(path)<399:
                    nxt=(x,)+b[:-1]
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt,nd,left,path+bytes([a])))
                continue
            grown=(x,)+b
            outcomes=[]
            for possible in cells(left):
                if budget and (budget.check() or budget.calls>=FOUR["calls"]):
                    budget.reason=budget.reason or "calls"
                    budget.limited=limited=True
                    outcomes.append("limit")
                    continue
                if budget:
                    budget.calls+=1
                if root:
                    _,r=guarantee(grown,nd,possible,budget=budget)
                    status=r["status"]
                    children+=r["expanded"]
                else:
                    _,status,n=exact(grown,nd,possible,budget=budget)
                    children+=n
                outcomes.append(status)
                limited |= status=="limit"
            meals.append(dict(depth=len(path)+1,outcomes=outcomes))
            if all(v in ("solved","guaranteed") for v in outcomes):
                return result(list(path)+[a],"guaranteed")
            if len(meals)>=meal_limit:
                limited=True
                return result([],"limit")
    r=result([],"limit" if limited else "exhausted")
    if not limited and r[1]["partial"]:
        r[1]["status"]="partial"
    return r
