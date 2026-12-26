"""Fixed-prefix imitation draws and length-matched mixed-decision exposure."""
import numpy as np

from .phase125_run import (bc,train,inputs,LABELS,TRAIN,UPDATES,digest)
from .phase126_mix import pool,OFFSET
from .phase127_mix import repair,cross_repair,spatial,describe
from .phase128_data import ROOT,FLAGS,archive,load_flags,npz,read


def cohorts(y):
    return np.searchsorted([30,40,50,60,70,80],y["length"],side="right")


def spread(rng,ids,n):
    """Uniform shuffled passes without replacement within a pass."""
    assert n<=8*len(ids)
    if not n:
        return np.empty(0,np.int32)
    return np.concatenate([rng.permutation(ids) for _ in range((n+len(ids)-1)//len(ids))])[:n]


def targeted(rng,classes,mixed,counts,quota):
    """Allocate a round-wide mixed quota while retaining U2's length histogram.

    Use the nearest feasible count in the same band, then redistribute any
    underfilled bands across the remaining rows. Each row has 8 uses at most.
    """
    available = np.bincount(classes,minlength=7)*8
    targets = np.minimum(available,counts)
    short = sum(counts-targets)
    for j in np.argsort(targets-available):
        n = min(short,available[j]-targets[j])
        targets[j] += n
        short -= n
    if short:
        raise ValueError("insufficient unique teacher support")
    supply = np.bincount(classes[mixed],minlength=7)*8
    lo = np.maximum(0,targets-(available-supply))
    hi = np.minimum(targets,supply)
    want = min(hi.sum(),max(lo.sum(),quota))
    take = lo.copy()
    while take.sum()<want:
        remain = want-take.sum()
        w = np.where(take<hi,supply,0)
        alloc = remain*w/w.sum()
        inc = np.floor(alloc).astype(int)
        if not inc.any():
            inc[np.argmax(alloc)] = 1
        take = np.minimum(hi,take+inc)
    result = []
    for i in range(7):
        for flag,n in ((True,take[i]),(False,targets[i]-take[i])):
            result.append(spread(rng,np.flatnonzero((classes==i)&(mixed==flag)),n))
    return rng.permutation(np.concatenate(result))


def distinct_batches(rng,shared,extra,keys):
    """Repair spatial conflicts by swaps; preserve the exact exposure histogram."""
    occupied = keys[extra]
    mask = (np.diff(np.sort(np.column_stack([shared,occupied]),axis=1),axis=1)==0).any(axis=1)
    for i in np.flatnonzero(mask):
        used = set(shared[i])
        for j,v in enumerate(extra[i]):
            if keys[v] in used:
                for t in range(1,len(extra)):
                    k = (i+t)%len(extra)
                    w = extra[k,j]
                    if keys[w] in shared[i] or keys[w] in keys[extra[i]]:
                        continue
                    if keys[v] in shared[k] or keys[v] in keys[extra[k]]:
                        continue
                    extra[i,j],extra[k,j] = w,v
                    break
                else:
                    raise ValueError("cannot avoid same-batch duplicate")
            used.add(keys[extra[i,j]])
    assert not (np.diff(np.sort(np.column_stack([shared,keys[extra]]),axis=1),axis=1)==0).any()


def prefix(keys,l,r,root):
    folder = root/"common"
    path = folder/f"{l}-{r}.npz"
    y,b,_ = pool(l,3)
    if path.exists():
        with np.load(path) as f:
            return f["idx"],f["hashes"],y,b
    seed = [128,LABELS[l],r,int(root!=ROOT)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(TRAIN,size=(UPDATES,256),dtype=np.int32)
    idx[:,240:] = OFFSET+spread(rng,np.arange(len(y)),16*UPDATES).reshape(-1,16)
    repair(rng,idx[:,:240],keys)
    jkeys = spatial(y,b)
    repair(rng,idx[:,240:],jkeys,OFFSET)
    joint = np.concatenate([keys,np.zeros(OFFSET-TRAIN,np.int64),jkeys])
    cross_repair(idx,joint,rng)
    hashes = joint[idx]
    assert not (np.diff(np.sort(hashes,axis=1),axis=1)==0).any()
    npz(path,idx=idx,hashes=hashes)
    return idx,hashes,y,b


def archives(name,r):
    assert name[:2] in ("U2","U3") and 1<=r<=3
    return [f"{name}-{i}" for i in range(1,r+1)]


def fresh(name,r,root=ROOT):
    return train.extra(archives(name,r),root)


def sample(name,r,keys,quota,root=ROOT):
    l = name[-1]
    idx,hashes,y,b = prefix(keys,l,r,root)
    rng = np.random.default_rng([128,LABELS[l],r,int(name[1]),int(root!=ROOT)])
    detail = dict(name=name,round=r,base=digest(idx[:,:240]),common=digest(idx[:,240:248]))
    flags = []
    info,dist = [],[]
    end = 256
    if not name.startswith("U1"):
        a,c = fresh(name,r,root)
        end -= min(8,8*len(a)//UPDATES)
    detail["fresh_slots"] = 256-end
    ids = idx[:,240:end].ravel()-OFFSET
    meta,levels = describe(name,r,"J2",ids,y,b)
    def summarize(meta,y,ix):
        z = y[ix]
        mix = (z["tails"]!=0)&(z["tails"]!=z["legal"])
        meta.update(mixed=int(mix.sum()),mixed_rate=float(mix.mean()),
                    mixed_disagree=int((mix&(z["agree"]==0)).sum()),
                    held=int(((z["tails"]&(1<<z["act"]))!=0).sum()))
        return meta
    info.append(summarize(meta,y,ids))
    dist.extend(levels)
    counts = np.zeros(7,np.int64)
    if end<256:
        fg = load_flags(archives(name,r),root)
        cls = cohorts(a)
        n = (256-end)*UPDATES
        if name.startswith("U2"):
            ids = spread(rng,np.arange(len(a)),n)
        else:
            with np.load(root/"draws"/f"U2-{l}-{r}.npz") as f:
                target = f["counts"].copy()
            if target.sum()!=n:
                target = np.bincount(spread(rng,cls,n),minlength=7)
            ids = targeted(rng,cls,fg[:,0],target,quota*UPDATES)
        counts = np.bincount(cls[ids],minlength=7)
        # A total capacity shortage uses the unused part of the 16 J2 slots.
        extra = ids.reshape(UPDATES,256-end).copy()
        distinct_batches(rng,hashes[:,:end],extra,spatial(a,c))
        ids = extra.ravel()
        idx[:,end:] = OFFSET+len(y)+extra
        meta,levels = describe(name,r,"online",ids,a,c)
        info.append(summarize(meta,a,ids))
        dist.extend(levels)
        for j,k in enumerate(FLAGS):
            active = fg[ids,j]
            flags.append(dict(name=name,round=r,flag=k,draws=int(active.sum()),
                              unique_rows=len(np.unique(ids[active])),
                              disagree=int((active&(a["agree"][ids]==0)).sum())))
        y,b = np.concatenate([y,a]),np.concatenate([b,c])
    assert np.bincount(idx.ravel()).max()<=8
    detail.update(draws=digest(idx),labels=digest(y),bodies=digest(b),
                  shared_hash=digest(idx[:,:248]),total=idx.size)
    used = np.bincount(idx[:,240:].ravel()-OFFSET,minlength=len(y))
    detail["distinct16"] = len({state for i,state in enumerate(inputs(y,b)) if used[i]})
    npz(root/"draws"/f"{name}-{r}.npz",idx=idx,counts=counts)
    return idx,y,b,detail,info,dist,flags


def materialize(name,r):
    with np.load(ROOT/"draws"/f"{name}-{r}.npz") as f:
        idx = f["idx"]
    y,b,_ = pool(name[-1],3)
    if not name.startswith("U1"):
        a,c = fresh(name,r)
        y,b = np.concatenate([y,a]),np.concatenate([b,c])
    return idx,y,b
