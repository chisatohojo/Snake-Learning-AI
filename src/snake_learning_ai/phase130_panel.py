"""Freeze common out-of-sample panels. Compare the full input, including hunger."""
import numpy as np
from .phase123_data import inputs
from .phase121_label import replay
from .phase1210_run import old,prev,train,ROOT as WROOT,digest,rows
from .phase124_probe import controls,old as probe
from .phase906_space import static
from .phase130_tasks import ROOT,SEEDS,table,STAGING,MAPS,guarded,read
from .phase113 import save

PANEL=ROOT/"heldout"
REAL=("K2","D2","B2","L1","U2")
PAIRS=("original","wall","interior")


def corpus():
    keys=["diagnostic-"+l for l in SEEDS]
    yield "K2", train.extra(keys,old.old.ROOT)
    yield "D2", train.extra(keys[:3],old.old.prev.prev.old.ROOT)
    b2=read(old.old.ROOT/"b2_games.json")
    assert [g["seed"] for g in b2]==list(old.old.prev.PROBE)
    yield "B2",probe.pack([(b,d,f,h,a) for g in b2 for i,b,d,f,h,_,a in replay(g) if i%20==0])
    for m,root in (("L1",prev.ROOT),("U2",WROOT)):
        yield m, train.extra([m+"-"+l for l in SEEDS],root)
    for key,pairs in controls():
        yield key,probe.pack(pairs)


def features(body,d,f,h):
    t=static(body,d,f)
    head,tail=body[0],body[-1]
    return (t["wall"],t["split"],t["tail"],t["food"],head,tail,
            abs(head//20-tail//20)+abs(head%20-tail%20))


def panel(p):
    PANEL.mkdir(exist_ok=True)
    p.stage("aggregation",detail="訓練入力との重複検査",evaluated=0,total_evaluations=15)
    raw=dict(corpus())
    unique=set()
    def key(b,d,f,h):
        return np.asarray(b,dtype="i2").tobytes(),d,f,h
    for y,b in raw.values():
        unique.update(key(*t) for t in inputs(y,b))
    # Prefilter by (head, length, food). Every remaining match is verified byte-for-byte.
    ids=np.unique([(int(np.frombuffer(a,"i2")[-1])*401+len(a)//2)*400+f for a,d,f,h in unique])
    for j,k in enumerate(["","fixed",*SEEDS],1):
        root=MAPS if k else STAGING
        prefix=k+"-" if k else ""
        m,a=[np.load(root/(prefix+field+".npy"),mmap_mode="r") for field in ("meta","head")]
        assert a.dtype==np.int16
        for off in range(0,len(m),65536):
            guarded(p)
            chunk=m[off:off+65536]
            candidate=(a[chunk[:,0]-chunk[:,1]+1].astype("i4")*401+chunk[:,1])*400+chunk[:,2]
            for idx in np.flatnonzero(np.isin(candidate,ids,kind="sort")):
                end,n,f,d,h,_=map(int,chunk[idx])
                unique.discard((a[end-n+1:end+1][::-1].tobytes(),d,f,h))
        p.update(detail="重複検査 "+(k or "B2"),evaluated=j)
    logs=[]
    sites=[]
    for j,(source,(y,b)) in enumerate(raw.items(),8):
        guarded(p)
        p.update(detail="未使用診断盤面 "+source,evaluated=j)
        clean=np.array([key(*t) in unique for t in inputs(y,b)])
        if source in PAIRS:
            clean=clean.reshape(-1,2).all(1).repeat(2)
        meta=np.array([features(*t) for t in inputs(y,b)],dtype="i4")
        record=next(x for x in rows("probe_overlap") if x["source"]==source)
        if source!="B2":
            assert digest(y)==record["rows"] and digest(b)==record["body"]
        logs.append(dict(source=source,n=len(y),clean=int(clean.sum()),excluded=int((~clean).sum()),
                    legacy_clean=record["clean"],heldout=digest(clean),rows=digest(y),body=digest(b)))
        if source in ("L1","U2"):
            from .phase129 import ROOT as VROOT
            wanted={(x["seed"],x["at"]) for x in read((VROOT if source=="L1" else WROOT)/"common.json")}
            allowed=sorted({(int(v["seed"]),int(v["step"])-1) for v in y[clean]} & wanted)
            sites.extend(dict(source=source,seed=s,at=t) for s,t in allowed)
            assert len(allowed)==200
        tmp=PANEL/"temp.npz"
        np.savez(tmp,y=y,b=b,mask=clean,meta=meta)
        tmp.replace(PANEL/(source+".npz"))
    table("probe_overlap",logs)
    save(PANEL/"allowed.json",sites,lock=True)
