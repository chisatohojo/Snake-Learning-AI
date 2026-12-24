"""CPU-only replay sampling and B2 queries. A query cannot see a future apple."""
import numpy as np

from .phase113_search import (START, NEXT, TURNS, BITS, spaces, moves, spatial,
                              exact, guarantee, beam)
from .phase120_data import p0

GROUPS = ("loss","collision","early","multiple","ordinary","fill")
KINDS = ("P0","beam","exact2","exact3","fallback")
OUTCOME = ("valid","blocked","failure","limit","fallback")
FIELDS = np.dtype([(k,"u4") for k in ("seed","step","expanded","pruned")] +
                  [(k,"u2") for k in ("length","food","hunger","duration","history")] +
                  [(k,"u1") for k in ("face","act","student","agree","legal","tails","kind",
                                      "outcome","limit","ate","repeat","group")])


def masks(body,d,food,free):
    legal = tails = 0
    for a,x,_,left,eat in moves(body,d,free,food):
        legal |= 1<<a
        if spatial(x,body[-1 if eat else -2],left,x)[1]:
            tails |= 1<<a
    return legal,tails


def query(body,d,food,h,history):
    """Instrument the 12.0 replan algorithm; count P0 steps and expanded nodes."""
    assert 0<=h<400 and food not in body
    route = []
    expanded = pruned = 0
    limited = False
    if len(body)==398:
        route,status,expanded = exact(body,d,food,h)
        limited = status=="limit"
        kind = "exact2"
    if len(body)==397:
        route,info = guarantee(body,d,food)
        if len(route)>400-h:
            route = []
        expanded,limited = info["expanded"],info["limited"]
        kind = "exact3"
    if not route:
        b,face,free = body,d,spaces(body)
        seen = set(history)
        fallback = []
        for _ in range(400-h):
            a,_ = p0(b,face,food,free,b in seen)
            expanded += 1
            seen.add(b)
            fallback.append(a)
            opt = next((m for m in moves(b,face,free,food) if m[0]==a),None)
            if not opt:
                break
            _,x,face,free,ate = opt
            if ate:
                if len(b)==399 or spatial(x,b[-1],free,x)[1]:
                    route,kind = fallback,"P0"
                break
            b = (x,)+b[:-1]
        if not route:
            route,n,pruned = beam(body,d,food,steps=400-h)
            expanded += n
            if route:
                kind = "beam"
            else:
                kind,route = "fallback",fallback
    # Validate the witness, stopping at the current meal even for a two-cell plan.
    b,face,free = body,d,spaces(body)
    legal,tails = masks(b,d,food,free)
    ate = False
    for step,a in enumerate(route,1):
        assert h+step<=400
        opt = next((m for m in moves(b,face,free,food) if m[0]==a),None)
        if not opt:
            break
        _,x,face,free,ate = opt
        if ate:
            break
        b = (x,)+b[:-1]
    if kind!="fallback":
        assert ate
        outcome = "valid"
    elif not legal:
        outcome = "blocked"
    elif ate:
        outcome = "fallback"
    elif limited or pruned or h+step==400:
        outcome = "limit"
    else:
        outcome = "failure"
    return route,kind,dict(outcome=outcome,limit=bool(limited or pruned or (not ate and h+step==400)),
                           expanded=expanded,pruned=pruned,duration=step,ate=ate,legal=legal,tails=tails)


def replay(row):
    b,d,free,h = START,1,spaces(START),0
    for i,c in enumerate(row["actions"]):
        f = row["apples"][len(b)-3]
        a = int(c)
        yield i,b,d,f,h,free,a
        d = (d+TURNS[a])%4
        x = NEXT[b[0]][d]
        if x!=f:
            free |= BITS[b[-1]]
            b = b[:-1]
            h += 1
        else:
            h = 0
        if x>=0:
            b = (x,)+b
            free &= ~BITS[x]


def sample(row):
    """First observed loss and terminal collision take precedence over random strata."""
    gen = np.random.default_rng([121,row["seed"]])
    early,multi,ordinary = [],[],[]
    first = None
    ok = True
    for i,b,d,f,h,free,a in replay(row):
        legal = sum(1<<m[0] for m in moves(b,d,free,f))
        many = legal.bit_count()>=2
        if first is None and legal & (1<<a):
            tail = bool(masks(b,d,f,free)[1] & (1<<a))
            if ok and not tail:
                first = i
            ok = tail
        if len(b)<30 and (a or many):
            early.append(i)
        if many:
            multi.append(i)
        ordinary.append(i)
    hit = i if row["end_reason"].endswith("collision") else None
    selected = {}
    shortage = {}
    def take(label,items,count):
        missing = count
        for j in items:
            if j>=0 and j not in selected:
                selected[int(j)] = label
                missing -= 1
                if not missing:
                    break
        shortage[label] = missing
    for k,at in (("loss",first),("collision",hit)):
        take(k,[] if at is None else [at-j for j in (0,1,5,10)],4)
    take("early",gen.permutation(early),6)
    take("multiple",gen.permutation(multi),6)
    take("ordinary",gen.permutation(ordinary),12)
    fill = 32-len(selected)
    if fill:
        take("fill",gen.permutation(ordinary),fill)
    shortage["filled"] = fill-shortage.pop("fill",0)
    shortage["short"] = 32-len(selected)
    return selected,shortage


def annotate(row, *, selection=None):
    indices,shortage = sample(row) if selection is None else selection
    seen = set()
    unique = set()
    records,coords = [],[]
    for i,b,d,f,h,free,a in replay(row):
        if not h:
            seen.clear()
        if i in indices:
            # (body, food, direction, hunger) cannot repeat inside a game:
            # after every hunger reset, body length strictly increases.
            sig = b,d,f,h
            assert sig not in unique
            unique.add(sig)
            route,kind,r = query(b,d,f,h,seen)
            records.append((row["seed"],i+1,r["expanded"],r["pruned"],len(b),f,h,r["duration"],
                            len(seen),d,route[0],a,a==route[0],r["legal"],r["tails"],
                            KINDS.index(kind),OUTCOME.index(r["outcome"]),r["limit"],r["ate"],
                            b in seen,(GROUPS+("focus",)).index(indices[i])))
            coords.extend(reversed(b))
        seen.add(b)
    return np.array(records,dtype=FIELDS),np.array(coords,dtype=np.uint16),shortage
