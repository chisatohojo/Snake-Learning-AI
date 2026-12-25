"""CPU-only Phase 12.5 sampling. Selection may look back from an event, teaching cannot."""
from collections import Counter
import numpy as np
from .phase121_label import replay,masks,annotate,GROUPS

# Reuse the archived group-number field without changing the Phase 12.1 schema.
STRATA = ("collision","first","repeat","early","mixed","ordinary")
LAGS = (0,1,5,10)


def select(row,diagnostic=False):
    rng = np.random.default_rng([125,row["seed"]])
    losses,mixed,early = [],[],[]
    held = True
    for i,b,d,f,h,free,a in replay(row):
        legal,paths = masks(b,d,f,free)
        if paths and paths!=legal:
            mixed.append(i)
        if len(b)<30 and (a or legal.bit_count()>1):
            early.append((i,int(bool(a))+int(legal.bit_count()>1)))
        if (1<<a)&legal:
            after = bool((1<<a)&paths)
            if held and not after:
                losses.append((i,len(b)))
            held = after
    terminal = i if row["end_reason"].endswith("_collision") else None
    chosen,short = {},{}
    def take(k,ids,quota=4):
        n = 0
        for idx in ids:
            if n==quota:
                break
            if idx>=0 and idx not in chosen:
                chosen[int(idx)] = GROUPS[k]
                n += 1
        short[STRATA[k]] = quota-n
    take(0,[] if terminal is None else [terminal-lag for lag in LAGS])
    take(1,[t-lag for t,_ in losses[:1] for lag in LAGS])
    again = sorted(losses[1:],key=lambda item:item[1]<40)
    take(2,[t-lag for priority in (True,False) for lag in LAGS
            for t,n in again if (n>=40)==priority])
    take(3,[j for level in (2,1) for j in rng.permutation([j for j,v in early if v==level])])
    take(4,rng.permutation(mixed))
    take(5,rng.permutation(i+1),32-len(chosen))
    assert len(chosen)==min(32,i+1)
    if diagnostic:
        # Extra event coverage is for the held-out split only.
        for j in mixed+[t for t,_ in losses]+([] if terminal is None else [terminal-20]):
            if j>=0:
                chosen.setdefault(j,GROUPS[5])
    return chosen,short


def label(row,diagnostic=False):
    return annotate(row,selection=select(row,diagnostic))


def diagnostic_flags(row):
    """Keep overlapping strata and rejected query sites distinguishable."""
    held,number = True,0
    sites = []
    for i,b,d,f,h,free,a in replay(row):
        legal,paths = masks(b,d,f,free)
        ok = bool((1<<a)&legal)
        after = bool((1<<a)&paths)
        if held and ok and not after:
            number += 1
            sites.append((i+1,"first_loss" if number==1 else "repeat_loss"))
        if ok:
            held = after
    return sites


def count_decisions(row):
    """Disjoint length bands. Distinguish immediate, mixed and maintained choices."""
    from .phase122_events import analyze_game
    from bisect import bisect_right
    events,raw,period = analyze_game(row)
    counts = {}
    for band,v in raw.items():
        k = (3,30,40,60,80)[bisect_right((30,40,60,80),band)]
        counts.setdefault(k,Counter()).update(v)
    for i,b,d,f,h,free,a in replay(row):
        k = (3,30,40,60,80)[bisect_right((30,40,60,80),len(b))]
        v = counts[k]
        legal,paths = masks(b,d,f,free)
        v["safe_options"] += bool(legal)
        v["available"] += bool(paths)
        v["kept"] += bool(paths&(1<<a))
        if paths and paths!=legal:
            v["mixed"] += 1
            v["mixed_keep"] += bool(paths&(1<<a))
    return events,counts,period
