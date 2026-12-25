"""Paired offline reweighting. Index ranges refer only to this seed's J2 prefix."""
from collections import Counter
import numpy as np

from . import phase125_run as old
from .phase125_run import (TRAIN,FIXED,UPDATES,BATCH,LABELS,train,inputs,digest,STRATA,BANDS)
from .phase126 import ROOT

ALL = ("L0","L1","L2","L3")
TRIALS = [m+"-"+l for l in LABELS for m in ALL[1:]]
OFFSET = TRAIN+FIXED


def archives(letter,r):
    assert letter in LABELS and r in (1,2,3)
    return old.history("J2-"+letter,r)


def pool(letter,r):
    keys = archives(letter,r)
    y,b = train.extra(keys,old.ROOT)
    sizes = [old.read(old.ROOT/"collections"/k/"stats.json")["valid_rows"] for k in keys]
    assert sum(sizes)==len(y)
    assert y["ate"].all() and not (y["kind"]==4).any()
    return y,b,sizes


def expand(rng,start,stop,slots,counts,banned):
    """Shuffle least-used rows first, repair within-batch repeats by swaps.

    Each pass visits a row at most once. A shortage leaves the original
    fixed-corpus index in place. The common half has priority.
    """
    out = np.full(UPDATES*slots,-1,dtype=np.int32)
    if stop==start:
        return out.reshape(UPDATES,slots)
    pos = 0
    while pos<len(out):
        ids = np.arange(start,stop,dtype=np.int32)
        ids = ids[counts[ids]<8]
        if not len(ids):
            break
        rng.shuffle(ids)
        ids = ids[np.argsort(counts[ids],kind="stable")]
        n = min(len(ids),len(out)-pos)
        out[pos:pos+n] = ids[:n]
        counts[ids[:n]] += 1
        pos += n
    result = out.reshape(UPDATES,slots)
    for i in range(UPDATES):
        seen = set(banned[i])
        for j,v in enumerate(result[i]):
            if v<0:
                continue
            if v in seen:
                for shift in range(1,min(UPDATES,128)):
                    k = (i+shift)%UPDATES
                    w = result[k,j]
                    if w>=0 and w not in seen and w not in result[i] and v not in banned[k] and v not in result[k]:
                        result[i,j],result[k,j] = w,v
                        break
                else:
                    result[i,j] = -1
            seen.add(result[i,j])
    return result


def plan(method,seed,r,sizes):
    assert method in ALL and len(sizes)==r and 1<=r<=3
    n = sum(sizes)
    idx = old.draw(seed,r,n)
    rng = np.random.default_rng([126,seed,r])
    counts = np.zeros(n,np.int16)
    prefer = r>1 and method in ("L2","L3")
    boundary = n-sizes[-1]

    def half(banned):
        if prefer:
            return np.column_stack([expand(rng,boundary,n,6,counts,banned),
                                    expand(rng,0,boundary,2,counts,banned)])
        return expand(rng,0,n,8,counts,banned)

    if prefer:
        idx[:,248:] = old.draw(seed,r)[:,248:]
        chunk = half(np.empty((UPDATES,0),dtype=np.int32))
        np.copyto(idx[:,248:],chunk+OFFSET,where=chunk>=0)
    else:
        ids = idx[:,248:]-OFFSET
        np.add.at(counts,ids[ids>=0],1)
    if method in ("L1","L3"):
        chunk = half(idx[:,248:]-OFFSET)
        np.copyto(idx[:,240:248],chunk+OFFSET,where=chunk>=0)
    assert counts.max(initial=0)<=8
    return idx


def materialize(name,r):
    letter = name[-1]
    y,b,sizes = pool(letter,r)
    return plan(name[:2],LABELS[letter],r,sizes),y,b,sizes


def record(name,r,idx,y,b,sizes):
    tag = dict(name=name,round=r)
    old_plan = next(t for t in old.rows("draws") if t["name"]=="J2-"+name[-1] and t["round"]==r)
    assert digest(idx[:,:240])==old_plan["base"]
    if name[:2] in ("L0","L2"):
        assert digest(idx[:,240:248])==old_plan["old"]
    if name.startswith("L0"):
        assert digest(idx)==old_plan["draws"]
    raw = idx[:,240:]-OFFSET
    added = raw[raw>=0]
    usage = np.bincount(added,minlength=len(y))
    assert usage.max()<=8 and len(usage)==len(y)
    used = y[added]
    copies = Counter()
    for i,s in enumerate(inputs(y,b)):
        if usage[i]:
            copies[s] += int(usage[i])
    origin = np.searchsorted(np.cumsum(sizes),added,side="right")+1
    latest = int((origin==r).sum())
    dup = sum(len(t)-len(set(t)) for t in raw)
    n = len(used)
    slots = 8 if name[:2] in ("L0","L2") else 16
    folder = ROOT/"draws"
    folder.mkdir(exist_ok=True)
    target = folder/f"{name}-{r}.npz"
    if not target.exists():
        tmp = folder/"processing.npz"
        np.savez_compressed(tmp,idx=idx,origin=origin,labels=used["act"],
                            seed=used["seed"],step=used["step"],samples=usage)
        old.replace_result(tmp,target)
    with np.load(target) as f:
        assert np.array_equal(f["idx"],idx) and np.array_equal(f["labels"],used["act"])
    info = dict(**tag,base=old_plan["base"],draws=digest(idx),old_half=digest(idx[:,240:248]),
        paired=digest(idx[:,248:]),teacher=240*UPDATES,fixed=16*UPDATES-n,new=n,latest=latest,past=n-latest,
        new_fraction=n/idx.size,latest_fraction=latest/idx.size,shortage=slots*UPDATES-n,
        pool=len(y),unique_rows=int(np.count_nonzero(usage)),unique_boards=len(copies),
        max_row=int(usage.max()),max_board=max(copies.values()),same_batch=dup,
        episodes=len(np.unique(used["seed"])),disagree=int((used["agree"]==0).sum()),
        disagreement=float((used["agree"]==0).mean()),
        **{k:int((used["group"]==i).sum()) for i,k in enumerate(STRATA)},
        **{f"label_{i}":int((used["act"]==i).sum()) for i in range(3)},
        **{f"r{i}":int((origin==i).sum()) for i in (1,2,3)})
    frequency = [dict(**tag,unit=key,count=int(k),n=v)
                 for key,c in (("row",Counter(usage.tolist())),("board",Counter(copies.values())))
                 for k,v in sorted(c.items())]
    levels = [dict(**tag,band=lo,n=int(((used["length"]>=lo)&(used["length"]<hi)).sum()))
              for lo,hi in zip(BANDS,BANDS[1:]+(401,))]
    return info,frequency,levels


def stratify(rows,seed,size=100000):
    """Proportional length × action strata, largest remainder, without replacement."""
    strata = np.searchsorted(BANDS,rows["length"],side="right")*3+rows["act"]
    counts = np.bincount(strata)
    quota,rem = np.divmod(counts*size,len(rows))
    quota[np.argsort(-rem,kind="stable")[:size-quota.sum()]] += 1
    rng = np.random.default_rng([126,seed])
    ids = np.concatenate([rng.choice(np.flatnonzero(strata==k),n,replace=False)
                          for k,n in enumerate(quota) if n])
    assert len(np.unique(ids))==size
    return ids.astype(np.int32)
