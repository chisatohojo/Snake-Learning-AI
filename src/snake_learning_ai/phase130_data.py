"""Validate the original label streams once. Only indices and compact suffixes are staged."""
import csv
import numpy as np
import torch
from .phase130_tasks import (ROOT,SEEDS,STAGING,MAPS,TRAIN,SAMPLES,UPDATES,MARKS,
                             archive,stage,read,table,guarded,sha)
from . import phase124_run as k,phase126_run as l,phase128_run as u,phase1210_run as w
from .phase1210_compact import originals
from .phase1210_stream import Window
from .phase123_data import assemble
from .phase130_model import geometry,Depth
from .phase113 import save

OFFSET=TRAIN+w.FIXED


def previous():
    with (w.ROOT/"episodes.csv").open() as f:
        a=[x for x in csv.DictReader(f) if x["split"] in ("newA","newB") and x["mode"]=="M0"]
    report=[]
    for method,want in (("W0",[858,703,493,282,127,11]),("W2",[884,737,534,330,128,12])):
        g=[x for x in a if x["method"]==method]
        assert len(g)==len({(x["name"],x["seed"]) for x in g})==1000
        assert all(int(x["length"])==int(x["food_eaten"])+3 for x in g)
        counts=[sum(int(x["length"])>=t for x in g) for t in (40,50,60,70,80,100)]
        assert counts==want
        band=[x for x in g if 70<=int(x["length"])<80]
        report.append(dict(method=method,**{"reach"+str(t):n for t,n in zip((40,50,60,70,80,100),counts)},
               conditional=counts[4]/counts[3],ended=len(band),
               trapped=sum(x["trapped"]=="1" for x in band),
               avoidable=sum(x["avoidable"]=="1" for x in band),
               hunger=sum(x["end_reason"]=="no_food_limit" for x in band)))
    table("previous",report)


def validate_original(p):
    meta,head=[np.load(STAGING/(f+".npy"),mmap_mode="r") for f in ("meta","head")]
    for a,n,start in originals(p):
        span=meta[n:n+len(a)]
        assert np.array_equal(span[:,0],np.arange(start+2,start+2+len(a)))
        assert np.array_equal(head[start:start+2],[208,209])
        assert np.array_equal(head[span[:,0]],a["head"])
        for j,col in enumerate(("length","food","face","hunger","act"),1):
            assert np.array_equal(a[col],span[:,j])


def pack(y,b):
    meta=np.column_stack([np.cumsum(y["length"],dtype=np.int32)+399]+
                          [y[f] for f in ("length","food","face","hunger","act")]).astype("i4")
    assert meta[-1,0]==399+len(b)
    return meta,np.concatenate((np.zeros(400,"i2"),b.astype("i2")))


def suffix(key,y,b,publish=False):
    meta,h=pack(y,b)
    for a,field in ((meta,"meta"),(h,"head")):
        f=MAPS/f"{key}-{field}.npy"
        if publish and not f.exists():
            tmp=f.with_suffix(".tmp.npy")
            np.save(tmp,a)
            tmp.replace(f)
        assert np.array_equal(a,np.load(f,mmap_mode="r")[:len(a)])


def indices(letter,i):
    return MAPS/f"{letter}-{i}.npy"


def prepare(p):
    p.stage("aggregation",detail="12.10再集計・B2履歴検証",evaluated=0,total_evaluations=85)
    assert not read(ROOT/"preflight.json")["matches"]
    assert sum(SAMPLES)*10==438091170 and sum(UPDATES)*10==1711320
    previous()
    structures,layers,cells=[],[],[]
    for depth in (4,6,8,12):
        s,a,b=geometry(depth)
        structures.append(s)
        layers.extend(a)
        cells.extend(b)
    table("structure",structures)
    table("layers",layers)
    table("cells",cells)
    MAPS.mkdir(exist_ok=True)
    validate_original(p)
    y0,b0=assemble()
    ref=k.prior("duplicates")[0]
    assert w.digest(y0)==ref["rows_sha"] and w.digest(b0)==ref["body_sha"]
    assert len(y0)==w.FIXED
    suffix("fixed",y0,b0,True)
    total=[]
    for letter,seed in SEEDS.items():
        _,y,b=w.materialize("W1-"+letter,3)
        suffix(letter,y,b,True)
        del y,b
        for i in range(1,18):
            guarded(p)
            src=archive(letter,i)
            prior=w.bc.load(src)
            count=sum(UPDATES[:i])
            assert all(int(t["step"])==count for t in prior["adam"]["state"].values())
            if i<=8:
                idx=k.plan(seed,i,len(y0))
                y,b=y0,b0
                rec=next(x for x in k.rows("draws") if x["letter"]==letter and x["block"]==i)
                assert prior["draws"]==rec["draws"] and prior["initial"]==prior["history"][0]["initial"]
                if i==1:
                    assert w.bc.weights_id(Depth(seed,"X0"))==prior["initial"]
            else:
                module,arm={3:(l,"L1"),4:(u,"U2"),5:(w,"W1")}[stage(i)]
                name=arm+"-"+letter
                r=i-MARKS[stage(i)-2]
                idx,y,b=module.materialize(name,r)[:3]
                rec=next(x for x in module.rows("draws") if x["name"]==name and x["round"]==r)
                assert prior["indices"]==rec["draws"]
                if module is l:
                    with np.load(l.ROOT/"draws"/f"{name}-{r}.npz") as f:
                        assert np.array_equal(idx,f["idx"])
                        assert np.array_equal(y["act"][idx[:,240:]-OFFSET].ravel(),f["labels"].ravel())
                else:
                    assert rec["labels"]==w.digest(y) and rec["bodies"]==w.digest(b)
                suffix(letter,y,b)
            key=w.digest(idx)
            assert key==rec["draws"] and idx.size==SAMPLES[i-1]
            assert idx.dtype==np.int32
            start=TRAIN if i<=8 else OFFSET
            if i>5:
                m=idx.reshape(-1,256)
                assert m[:,:240].max()<TRAIN and m[:,240:].min()>=start and m.max()<start+len(y)
            else:
                assert 0<=idx.min()<=idx.max()<TRAIN
            f=indices(letter,i)
            if not f.exists():
                tmp=f.with_suffix(".tmp.npy")
                np.save(tmp,idx.ravel())
                tmp.replace(f)
            assert w.digest(np.load(f,mmap_mode="r"))==key
            total.append(dict(letter=letter,block=i,stage=stage(i),samples=idx.size,
                 last=idx.size%256 or 256,updates=count,draws=key,
                 original=ref["original_sha"],labels=w.digest(y) if i>5 else None,
                 body=w.digest(b) if i>5 else None,checkpoint=sha(src)))
            del idx,y,b,prior
            p.update(evaluated=len(total),detail=f"{letter} 第{stage(i)}段階 データ・抽出順照合")
    table("inputs",total)
    save(ROOT/"maps.json",{f.name:sha(f) for f in MAPS.glob("*-*.npy")},lock=True)


class Stream(Window):
    """One minibatch at a time, retaining the actual final batch length."""
    def __init__(self,device="cuda"):
        super().__init__(device)
        self.c=self.d=None

    def select(self,letter,i):
        self.offset=TRAIN if i<=8 else OFFSET
        if i>5:
            key="fixed" if i<=8 else letter
            self.c,self.d=[np.load(MAPS/f"{key}-{v}.npy",mmap_mode="r") for v in ("meta","head")]

    def stage(self,idx):
        n=len(idx)
        split=240 if idx[-1]>=self.offset else n
        m=self.a[idx[:split]]
        if split<n:
            m=np.vstack((m,self.c[idx[split:]-self.offset]))
        offsets=m[:,0,None]+self.relative
        h=self.b[offsets[:split]]
        if split<n:
            h=np.vstack((h,self.d[offsets[split:]]))
        m[:,0]=self.ends[:n]
        self.data.heads[:400*n].copy_(torch.from_numpy(h.ravel()))
        self.data.meta[:n].copy_(torch.from_numpy(m))
        return self.ids[:n]
