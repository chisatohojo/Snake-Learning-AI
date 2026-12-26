"""Matched prefixes and one-pass uniform sampling of the cumulative archive."""
from statistics import mean
import csv
from time import perf_counter
import numpy as np

from .phase1210 import ROOT,PUBLIC,guarded
from .phase128_run import (bc,read,save,digest,sha,LABELS,UPDATES,TRAIN,train,
                           write_table,replace_result)
from .phase128_data import collect,archive,npz
from .phase128_mix import (pool,fresh,spread,spatial,describe,repair,distinct_batches,OFFSET)

ALL = ("W0","W1","W2","W3")
TRIALS = [m+"-"+l for l in LABELS for m in ALL[1:]]
BANDS = (3,30,40,50,60,70,80,100,120,150)


def table(key,data):
    PUBLIC.mkdir(parents=True,exist_ok=True)
    write_table(ROOT/key,data)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def rows(key):
    return read(PUBLIC/(key+".json"))


def collection(name,r):
    assert name[:2] in ("W2","W3") and name[-1] in LABELS and r in (1,2,3)
    return ("W2-"+name[-1] if r==1 else name)+f"-{r}"


def incremental(p,key,model,seeds,root,stage):
    """Reuse committed blocks. An interrupted block alone needs new B2 queries."""
    from . import phase128_data as source
    from unittest.mock import patch
    folder = archive(key,root)
    block = []
    index = 0
    def cached(row,method):
        nonlocal index,block
        j = index%64
        path = folder/f"answers-{index//64}.npz"
        if not j:
            block = []
            if path.exists():
                with np.load(path) as f:
                    yy,bb,ff,nn = (f[k] for k in ("y","b","fg","n"))
                    starts = np.r_[0,np.cumsum(f["size"])]
                    coords = np.r_[0,np.cumsum(yy["length"],dtype=np.int64)]
                    for i,(a,b) in enumerate(zip(starts,starts[1:])):
                        block.append((yy[a:b],bb[coords[a]:coords[b]],ff[a:b],nn[i]))
        if j==len(block):
            block.append(label(row,method))
            if len(block)==64:
                y,b,fg,n = zip(*block)
                npz(path,y=np.concatenate(y),b=np.concatenate(b),fg=np.concatenate(fg),
                     n=np.stack(n),size=np.array([len(x) for x in y]))
        index += 1
        answer = block[j]
        assert seeds[index-1]==row["seed"] and (answer[0]["seed"]==row["seed"]).all()
        return answer
    label = source.label
    with patch.object(source,"label",cached):
        return collect(p,key,model,seeds,root=root,stage=stage)


def gather(p,name,r,model,seeds,root=ROOT):
    key = collection(name,r)
    info = incremental(p,key,model,seeds,root=root,stage="aggregation" if root==ROOT else "pilot")
    return dict(info,key=f"{name}-{r}",source=key,shared=key!=f"{name}-{r}")


def segments(name,r,root=ROOT):
    letter = name[-1]
    assert letter in LABELS
    yield "J2",pool(letter,3)[:2]
    yield "U2",fresh("U2-"+letter,3)
    if name[:2]!="W1":
        yield "current",train.extra([collection(name,i) for i in range(1,r+1)],root)


def materialize(name,r,root=ROOT):
    with np.load(root/"draws"/f"{name}-{r}.npz") as f:
        idx = f["idx"]
    y,b = zip(*(d for _,d in segments(name,r,root)))
    return idx,np.concatenate(y),np.concatenate(b)


def sample(name,r,keys,root=ROOT):
    # Only the last four columns differ across arms, including collision repair.
    prefix = [1210,LABELS[name[-1]],r,int(root!=ROOT)]
    idx = np.empty((UPDATES,256),np.int32)
    rng = np.random.default_rng(prefix)
    idx[:,:240] = rng.integers(TRAIN,size=(UPDATES,240),dtype=np.int32)
    repair(rng,idx[:,:240],keys)
    hashes = keys[idx[:,:240]]
    offset = OFFSET
    parts,frequency,levels = [],[],[]
    for j,(label,(y,b)) in enumerate(segments(name,r,root)):
        width = 4 if j==2 else 8
        cols = (240,248,252)[j]
        local_rng = np.random.default_rng([*prefix,j+1])
        draws = spread(local_rng,np.arange(len(y)),width*UPDATES).reshape(-1,width)
        ids = spatial(y,b)
        distinct_batches(local_rng,hashes[:,:cols],draws,ids)
        if j==1 and not name.startswith("W1"):
            draws = draws[:,:4]
        hashes = np.column_stack((hashes[:,:cols],ids[draws]))
        idx[:,cols:cols+draws.shape[1]] = offset+draws
        offset += len(y)
        parts.append((y,b))
        info,dist = describe(name,r,label,draws.ravel(),y,b)
        d = y[draws.ravel()]
        mixed = (d["tails"]!=0)&(d["tails"]!=d["legal"])
        lost = mixed&((d["tails"]&(1<<d["student"]))==0)&((d["legal"]&(1<<d["student"]))!=0)
        frequency.append(dict(**info,mixed=int(mixed.sum()),lost=int(lost.sum())))
        levels.extend(dist)
    assert hashes.shape==idx.shape and (np.diff(np.sort(hashes,axis=1),axis=1)!=0).all()
    assert np.bincount(idx.ravel()).max()<=8
    y,b = map(np.concatenate,zip(*parts))
    info = dict(name=name,round=r,original=digest(idx[:,:240]),j2=digest(idx[:,240:248]),
                u2=digest(idx[:,248:252]),shared_hash=digest(idx[:,:252]),draws=digest(idx),
                labels=digest(y),bodies=digest(b),size=len(y))
    npz(root/"draws"/f"{name}-{r}.npz",idx=idx)
    return idx,y,b,info,frequency,levels


def change(first,second):
    if first["action"]==second["action"]:
        return "same"
    def outcome(x):
        return ("keep" if x["kept"] else "drop" if x["legal"]&(1<<x["action"]) else "unsafe")
    return outcome(first)+"_"+outcome(second)


def replicate():
    from .phase129 import PUBLIC as prior
    with (prior/"branches.csv").open(encoding="utf8") as f:
        index = {(x["model"],int(x["seed"]),int(x["action"])):{k:int(x[k]) for k in
                  ("action","kept","legal","student","alive100","gain")}
                 for x in csv.DictReader(f) if x["context"]=="common" and x["model"][:2] in ("V0","V2")}
    output = []
    for (name,seed,a),x in index.items():
        if name.startswith("V2") and a==x["student"]:
            base = "V0-"+name[-1]
            z = index[base,seed,a]
            w = index[base,seed,z["student"]]
            output.append(dict(letter=name[-1],seed=seed,group=change(w,z),
                          survival=z["alive100"]-w["alive100"],points=z["gain"]-w["gain"]))
    summary = []
    for group in sorted({x["group"] for x in output} | {"all"}):
        data = [x for x in output if group=="all" or x["group"]==group]
        summary.append(dict(group=group,n=len(data),alive100=sum(x["survival"] for x in data),
                            points=sum(x["points"] for x in data)))
    table("previous",summary)
    assert {x["group"]:(x["n"],x["alive100"],x["points"]) for x in summary}=={
        "all":(1000,1,-10),"drop_keep":(58,15,41),"keep_drop":(38,-15,-53),"same":(901,0,0),"keep_keep":(3,1,2)}
