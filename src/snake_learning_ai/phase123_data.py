"""Phase 12.3 offline corpus. Read each collection delta only once."""
from pathlib import Path
from collections import Counter
import hashlib

import numpy as np

from .phase122_events import scan, OFFSETS


ROOT = Path("outputs/phase12_3")
PUBLIC = Path("docs/phase12_3-results")
LABELS = dict(zip("ABCDE",(1729,2718,3141,5772,7919)))
METHODS = ("N0","N1","N2")
TRAIN = 6245241
BATCH = 256
EXTRA = 4096
UPDATES = (TRAIN+BATCH-1)//BATCH
PER_TRIAL = TRAIN*5+EXTRA*3*BATCH
NEW = range(2712300,2712400)
PROBE = range(2722300,2722310)


def windows(row):
    """Pre-action times near actual losses in the existing training rollout."""
    losses,_ = scan(row,focus_only=True)
    high = [e["step"] for e in losses if e["length"]>=40 and e["alternative"]]
    return row["seed"],{e["step"]-k for e in losses for k in OFFSETS}, {t-k for t in high for k in OFFSETS}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(letter,r):
    if r<=3:
        return Path("outputs/phase12_1/collections")/f"D2-{letter}-{r}"
    return Path("outputs/phase12_2/collections")/f"D4-{letter}-{r}"


def assemble():
    rows,coords = [],[]
    for l in "ABC":
        for r in range(1,7):
            with np.load(source(l,r)/"labels.npz") as f:
                x = f["rows"]
                ok = x["outcome"]==0
                assert x["ate"][ok].all() and (x["kind"][ok]!=4).all()
                rows.append(x[ok])
                coords.append(f["body"][np.repeat(ok,x["length"])])
    return np.concatenate(rows),np.concatenate(coords)


def inputs(rows,coords):
    pos = 0
    for r in rows:
        end = pos+int(r["length"])
        yield tuple(coords[pos:end][::-1].tolist()),int(r["face"]),int(r["food"]),int(r["hunger"])
        pos = end
    assert pos==len(coords)


def repeats(rows,coords,original,offsets):
    """Exact observation equality including ordered body. Hash only shortlists original rows."""
    index,keys = {},set()
    for state,a in zip(inputs(rows,coords),rows["act"],strict=True):
        index.setdefault(state,Counter())[int(a)] += 1
        keys.add(hash(state[:3]))
    hit = np.flatnonzero(np.isin(original["key"],np.fromiter(keys,np.int64),kind="sort"))
    common = set()
    conflicts = set()
    for i in hit:
        lo = offsets[np.searchsorted(offsets,i,side="right")-1]
        r = original[i]
        body = tuple((original["head"][max(lo,i-int(r["length"])+1):i+1][::-1].tolist()+[209,208])[:r["length"]])
        key = body,int(r["face"]),int(r["food"]),int(r["hunger"])
        if key in index:
            common.add(key)
            if set(index[key])!={int(r["act"])}:
                conflicts.add(key)
    return dict(rows=len(rows),unique=len(index),duplicates=len(rows)-len(index),
                conflicting_states=sum(len(v)>1 for v in index.values()),
                conflicting_rows=sum(sum(v.values()) for v in index.values() if len(v)>1),
                overlaps_with_original=len(common),cross_conflicts=len(conflicts))


def plan(seed,block,n):
    """PCG64 keys. B2 I0 epoch rule including the short last batch."""
    if block<=5:
        rng = np.random.default_rng([seed,block,120])
        ids = rng.choice(np.arange(TRAIN,dtype=np.int32),size=TRAIN)
        rng.shuffle(ids)
        return ids
    rng = np.random.default_rng([121,seed,block-5])
    idx = rng.integers(TRAIN,size=(EXTRA,BATCH),dtype=np.int32)
    assert n>=16*EXTRA
    idx[:,240:] = TRAIN+rng.permutation(n)[:16*EXTRA].reshape(-1,16)
    return idx.ravel()
