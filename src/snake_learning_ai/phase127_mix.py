"""Paired 240 + J2 prefix + unused student states, all sampled offline."""
from collections import Counter
import numpy as np

from . import phase126_run as old
from .phase125_run import bc, train, inputs, LABELS, TRAIN, UPDATES, digest, sha
from .phase126_mix import pool, expand, OFFSET
from .phase127_data import (ROOT, PREV, ALL, BANDS, METHODS, npz, table, rows, read,
                            guarded, NEW, J2)


def fresh(name,r):
    return train.extra([f"{name}-{i}" for i in range(1,r+1)],ROOT)


def materialize(name,r):
    with np.load(ROOT/"draws"/f"{name}-{r}.npz") as f:
        idx = f["idx"]
    y,b,sizes = pool(name[-1],r)
    a,c = fresh(name,r)
    return idx,np.concatenate([y,a]),np.concatenate([b,c]),sizes


def spatial(y,b):
    return np.fromiter((hash(x[:3]) for x in inputs(y,b)),np.int64)


def repair(rng,idx,keys,low=0):
    """Keep first occurrence. Reject even potential spatial duplicates within a batch."""
    ids = idx-low
    assert ids.min()>=0
    counts = np.bincount(ids.ravel(),minlength=len(keys))
    conflict = (np.diff(np.sort(keys[ids],axis=1),axis=1)==0).any(axis=1)
    bad = conflict | (counts[ids]>8).any(axis=1)
    changes = 0
    for i in np.flatnonzero(bad):
        used = set()
        for j,v in enumerate(ids[i]):
            if counts[v]>8 or keys[v] in used:
                counts[v] -= 1
                v = rng.integers(len(keys))
                while counts[v]>=8 or keys[v] in used:
                    v = rng.integers(len(keys))
                idx[i,j] = low+v
                counts[v] += 1
                changes += 1
            used.add(keys[v])
    assert counts.max()<=8
    return changes


def describe(name,r,source,ids,y,b):
    tag = dict(name=name,round=r,source=source)
    use = np.bincount(ids,minlength=len(y))
    assert use.max()<=8 and len(use)==len(y)
    repeated = Counter()
    for i,s in enumerate(inputs(y,b)):
        if use[i]:
            repeated[s] += int(use[i])
    sample = y[ids]
    meta = dict(**tag,pool=len(y),n=len(sample),unique_rows=int((use>0).sum()),
                boards=len(repeated),max_board=max(repeated.values()),max_row=int(use.max()),
                high=int((sample["length"]>=60).sum()),episodes=len(np.unique(sample["seed"])),
                disagree=int((sample["agree"]==0).sum()),multiple=sum(int(int(x).bit_count()>1) for x in sample["legal"]),
                **{f"times_{k}":int((use==k).sum()) for k in range(9)})
    lengths = []
    for lo,hi in zip(BANDS,(*BANDS[1:],401)):
        block = use[(y["length"]>=lo)&(y["length"]<hi)]
        lengths.append(dict(**tag,low=lo,eligible=len(block),count=int(block.sum()),distinct=int((block>0).sum())))
    return meta,lengths


def width_for(records):
    minimum = min(x["valid"] for x in records if x["key"].endswith("-1"))
    width = min(4,minimum*8//UPDATES)
    if width<1:
        raise ValueError(f"Not enough distinct R1 rows: {minimum}")
    return width


def universe(p):
    """Full ordered coordinates, direction, food and hunger, across all prefixes."""
    from .phase127_data import KEYS,source,key_of,replay
    seen = set()
    used = set()
    for key in KEYS:
        guarded(p,512)
        p.update(detail=key+" 体長60以上の試行間重複照合")
        with np.load(ROOT/"survey"/key/"sites.npz") as arc:
            mask,offset = arc["site"][:,3],arc["offset"]
        for j,g in enumerate(source(key)):
            if g["length"]<60:
                continue
            for i,b,d,f,h,_,a in replay(g):
                if len(b)>=60:
                    state = key_of(b,d,f,h)
                    seen.add(state)
                    if mask[offset[j]+i]:
                        used.add(state)
    table("unique_high",[dict(steps=sum(x["high"] for x in rows("trajectories")),
         distinct=len(seen),queried=len(used),unused=len(seen)-len(used))])


def audit(p):
    p.stage("aggregation",detail="K2・L1・J2保全、混合抽出列照合",evaluated=0,total_evaluations=60)
    assert read(ROOT/"preflight.json")["matches"]==[]
    for past in (bc.DEV,bc.FIXED,old.NEW,old.old.NEW,old.old.prev.NEW,old.old.prev.PROBE,old.old.partition()["train"]):
        assert set(NEW).isdisjoint(past)
    if not (ROOT/"unique_high.json").exists():
        universe(p)
    sources = old.rows("source")
    for row in sources:
        old.old.validate_archive(J2/row["key"],row)
    table("source",sources)
    samples = old.rows("samples")
    for row in samples:
        key = row["source"]+".npy"
        idx = np.load(PREV/key)
        assert digest(idx)==row["ids"]
        np.save(ROOT/key,idx)
    table("samples",samples)
    width = width_for(rows("collections"))
    base,_ = bc.dataset(bc.TRAIN)
    assert digest(base)==samples[0]["data"]
    keys = base["key"].copy()
    del base
    records,freq,bands,pairs = [],[],[],[]
    for l in LABELS:
        for r in (1,2,3):
            guarded(p,600)
            y,b,_ = pool(l,r)
            jkeys = spatial(y,b)
            ref = f"L1-{l}"
            assert bc.weights_id(old.model(ref,r))==bc.load(old.cp(ref,r))["record"]["finish"]
            for method in METHODS:
                record = next(x for x in rows("collections") if x["key"]==f"{method}-{l}-{r}")
                old.old.validate_archive(ROOT/"collections"/record["key"],record)
            with np.load(PREV/"draws"/f"{ref}-{r}.npz") as src:
                original = src["idx"]
            assert digest(original)==next(x["draws"] for x in old.rows("draws") if x["name"]==ref and x["round"]==r)
            common = original[:,:-width].copy()
            rng = np.random.default_rng([127,LABELS[l],r,1])
            edits = repair(rng,common[:,:240],keys)
            # For cross-source collisions, give priority to J2. The same
            # repaired base and J2 prefix are used for all three methods.
            edits_j = repair(rng,common[:,240:],jkeys,OFFSET)
            joint = np.concatenate((keys,np.zeros(OFFSET-TRAIN,np.int64),jkeys))
            edits += cross_repair(common,joint,rng)
            selected = {}
            for method in ALL:
                name = f"{method}-{l}"
                p.update(evaluated=len(records),detail=f"{name} R{r} 重複・反復・対応照合")
                idx = original
                fresh_n = 0
                if method!="T0":
                    a,c = fresh(name,r)
                    assert len(set(inputs(a,c)))==len(a)
                    k = spatial(a,c)
                    extra = expand(np.random.default_rng([127,LABELS[l],r,2]),0,len(a),width,
                                   np.zeros(len(a),np.int32),np.empty((UPDATES,0),np.int32))
                    assert extra.min()>=0
                    repair(rng,extra,k)
                    idx = np.column_stack([common,extra+OFFSET+len(y)])
                    keyset = np.column_stack([joint[common],k[extra]])
                    assert np.all(np.diff(np.sort(keyset,axis=1),axis=1)!=0)
                    npz(ROOT/"draws"/f"{name}-{r}.npz",idx=idx)
                    fresh_n = extra.size
                    row,lev = describe(name,r,"fresh",extra.ravel(),a,c)
                    freq.append(row)
                    bands.extend(lev)
                    selected[method] = set(map(int,a["seed"][extra.ravel()]))
                picked = idx[:,240:256-(0 if method=="T0" else width)]-OFFSET
                row,lev = describe(name,r,"J2",picked.ravel(),y,b)
                freq.append(row)
                bands.extend(lev)
                records.append(dict(name=name,round=r,draws=digest(idx),base=digest(idx[:,:240]),
                   shared=digest(idx[:,240:-width]),added=fresh_n,edits=edits if fresh_n else 0,
                   edits_j=edits_j if fresh_n else 0))
            assert len(set(t["base"] for t in records[-3:]))==len(set(t["shared"] for t in records[-3:]))==1
            pairs.append(dict(letter=l,round=r,t2=len(selected["T2"]),t3=len(selected["T3"]),
                              paired=len(selected["T2"]&selected["T3"])))
    for key,data in (("draws",records),("frequency",freq),("length_mix",bands),("overlap",pairs)):
        table(key,data)


def cross_repair(idx,keys,rng):
    hits = np.flatnonzero((np.diff(np.sort(keys[idx],axis=1),axis=1)==0).any(axis=1))
    if not len(hits):
        return 0
    counts = np.bincount(idx[:,:240].ravel(),minlength=TRAIN)
    changed = 0
    for i in hits:
        used = set(keys[idx[i,240:]])
        for j,v in enumerate(idx[i,:240]):
            if keys[v] in used:
                v = rng.integers(TRAIN)
                while counts[v]>=8 or keys[v] in used:
                    v = rng.integers(TRAIN)
                idx[i,j] = v
                counts[v] += 1
                changed += 1
            used.add(keys[v])
    return changed
