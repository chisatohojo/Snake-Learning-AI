"""One-pass episode measurements with separate 80–89 and 90–99 bands."""
from bisect import bisect_right
from collections import Counter,defaultdict
from .phase121_label import masks,replay

from .phase130_tasks import BANDS


def band(n):
    return BANDS[bisect_right(BANDS,n)-1]


def count_decisions(row):
    """Times in events are 1-based actions. A collision never creates a loss."""
    from .phase113_search import NEXT,TURNS
    kept = True
    events = []
    visits = defaultdict(Counter)
    seen = {}
    period = None
    hit = row["end_reason"].endswith("collision")
    for i,b,d,f,h,free,a in replay(row):
        step = i+1
        if row["end_reason"]=="no_food_limit":
            if not h:
                seen.clear()
                period = None
            if (b,d) in seen and period is None:
                period = i-seen[b,d]
            seen[b,d] = i
        legal,paths = masks(b,d,f,free)
        can = legal.bit_count()>=2 and bool(paths) and paths!=legal
        ok = bool(paths & (1<<a))
        alive = bool(legal & (1<<a))
        eating = NEXT[b[0]][(d+TURNS[a])%4]==f
        won = eating and len(b)==399
        v = visits[BANDS[bisect_right(BANDS,len(b))-1]]
        v["steps"] += 1
        v["held"] += kept
        v["opportunities"] += kept and can
        v["meals"] += eating
        v["collisions"] += not alive
        v["wall"] += not alive and row["end_reason"]=="wall_collision"
        v["trapped"] += not legal
        v["avoidable"] += not alive and bool(legal)
        v["maintainable"] += kept and bool(paths)
        v["safe_options"] += bool(legal)
        v["available"] += bool(paths)
        v["kept"] += ok
        v["mixed"] += can
        v["mixed_keep"] += can and ok
        if alive and not won:
            if kept and not ok:
                event = dict(step=step,length=len(b),loss_no=len(events)+1,action=a,
                             hunger=h,eating=int(eating),alternative=int(can),recovery=None,
                             hit_in=row["steps"]-step if hit else None)
                events.append(event)
            if not kept and ok:
                events[-1]["recovery"] = step
            kept = ok
    if "losses" in row:
        assert [e["step"] for e in events]==row["losses"]
    for e in events:
        v = visits[BANDS[bisect_right(BANDS,e["length"])-1]]
        v["loss"] += 1
        v["repeat"] += e["loss_no"]>1
        v["preventable"] += e["alternative"]
        v["ate_loss"] += e["eating"]
        v["recovered"] += e["recovery"] is not None
        v["duration"] += (e["recovery"] or e["step"])-e["step"]
        v["relost"] += e["loss_no"]<len(events)
        for w in (10,30,50):
            v[f"observed{w}"] += hit or row["won"] or row["steps"]-e["step"]>=w
            v[f"hit{w}"] += hit and e["hit_in"]<=w
    for v in visits.values():
        v["episodes"] = 1
        v["loops"] = 0
    visits[band(len(b))]["loops"] = int(period is not None)
    return events,dict(visits),period
