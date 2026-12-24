"""Read-only tail-path diagnostics and label selection, without torch in workers."""
from collections import Counter, defaultdict
from bisect import bisect_right

from .phase121_label import replay, masks, query, sample, annotate, GROUPS
from .phase113_search import NEXT, TURNS

BANDS = (3,10,20,30,40,50,60,70,80,90,100,150,200,250,300,350)
OFFSETS = (0,1,3,5,10)
FOCUS = len(GROUPS)


def scan(row, *, diagnose=False, focus_only=False):
    """Times in events are 1-based actions. A collision never creates a loss."""
    kept = True
    events = []
    visits = defaultdict(Counter)
    seen = set()
    hit = row["end_reason"].endswith("collision")
    for i,b,d,f,h,free,a in replay(row):
        step = i+1
        if diagnose and not h:
            seen.clear()
        legal,paths = masks(b,d,f,free)
        can = legal.bit_count()>=2 and bool(paths) and paths!=legal
        ok = bool(paths & (1<<a))
        alive = bool(legal & (1<<a))
        eating = NEXT[b[0]][(d+TURNS[a])%4]==f
        won = eating and len(b)==399
        if not focus_only:
            v = visits[BANDS[bisect_right(BANDS,len(b))-1]]
            v["steps"] += 1
            v["held"] += kept
            v["opportunities"] += kept and can
            v["meals"] += eating
            v["collisions"] += not alive
            v["trapped"] += not legal
            v["avoidable"] += not alive and bool(legal)
            v["maintainable"] += kept and bool(paths)
        if alive and not won:
            if kept and not ok:
                event = dict(step=step,length=len(b),loss_no=len(events)+1,action=a,
                             hunger=h,eating=int(eating),alternative=int(can),recovery=None,
                             hit_in=row["steps"]-step if hit else None)
                if diagnose:
                    route,kind,meta = query(b,d,f,h,seen)
                    event.update(teacher=route[0],plan=kind,valid=int(meta["outcome"]=="valid"),
                                 saves=int(bool(paths & (1<<route[0]))))
                events.append(event)
            if not kept and ok:
                events[-1]["recovery"] = step
            kept = ok
        if diagnose:
            seen.add(b)
    if "losses" in row:
        assert [e["step"] for e in events]==row["losses"]
    if not focus_only:
        for e in events:
            v = visits[BANDS[bisect_right(BANDS,e["length"])-1]]
            v["loss"] += 1
            v["repeat"] += e["loss_no"]>1
            v["preventable"] += e["alternative"]
            v["ate_loss"] += e["eating"]
            v["recovered"] += e["recovery"] is not None
            v["relost"] += e["loss_no"]<len(events)
            for w in (10,30,50):
                v[f"observed{w}"] += hit or row["won"] or row["steps"]-e["step"]>=w
                v[f"hit{w}"] += hit and e["hit_in"]<=w
    return events,dict(visits)


def focus_indices(selected,events):
    """Cycle through eligible events, giving later losses first access at each lag."""
    out = dict(selected)
    slots = [i for i,k in selected.items() if k=="ordinary"][::-1][:4]
    eligible = sorted((e for e in events if e["length"]>=40 and e["alternative"]),
                      key=lambda e:e["loss_no"]==1)
    sources = {}
    pending = {e["step"]:[e["step"]-1-lag for lag in OFFSETS] for e in eligible}
    while slots:
        count = len(slots)
        for e in eligible:
            if not slots:
                break
            j = next((k for k in pending[e["step"]] if k>=0 and k not in selected and k not in out),None)
            if j is not None:
                del out[slots.pop(0)]
                out[j] = "focus"
                sources[j] = e
        if count==len(slots):
            break
    assert len(out)==len(selected)<=32
    return out,sources


def focused(row):
    base,info = sample(row)
    events,_ = scan(row,focus_only=True)
    indices,sources = focus_indices(base,events)
    info.update(eligible=sum(e["length"]>=40 and e["alternative"] for e in events),
                focus=len(sources),again=sum(e["loss_no"]>1 for e in sources.values()),
                direct=sum(i+1==e["step"] for i,e in sources.items()))
    return annotate(row,selection=(indices,info))


def precheck(row):
    return scan(row,diagnose=True)


def analyze_game(row):
    events,visits = scan(row)
    seen = {}
    period = None
    if row["end_reason"]=="no_food_limit":
        for i,b,d,f,h,free,a in replay(row):
            if not h:
                seen.clear()
                period = None
            key = b,d,f
            if key in seen and period is None:
                period = i-seen[key]
            seen[key] = i
    return events,visits,period
