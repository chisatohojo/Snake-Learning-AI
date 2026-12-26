"""Bounded learner: only one 256-row window on GPU. Use original math unchanged."""
from functools import partial
import os
import time
import numpy as np
import torch
from .phase1210_run import (ROOT,bc,network,cp,BATCH,materialize,guarded,LABELS,
                             START,UPDATES,digest,rows,train)
from .phase1210_mix import TRAIN,OFFSET
from .phase1210_compact import originals,memory


def stage_data(p,name,r,idx,y,b):
    """File-backed original plus compact, round-specific tail, never floats."""
    dest = ROOT/"staging"
    dest.mkdir(exist_ok=True)
    pos = 400+2*len(bc.TRAIN)+TRAIN
    def alloc(what,*shape):
        return np.lib.format.open_memmap(dest/(what+".npy"),mode="w+",dtype="i4" if len(shape)==2 else "i2",shape=shape)
    if not (dest/"complete").exists():
        h,m = alloc("head",pos),alloc("meta",TRAIN,6)
        h[:400] = 0
        for a,n,i in originals(p):
            h[i:i+2] = [208,209]
            h[i+2:i+2+len(a)] = a["head"]
            m[n:n+len(a),0] = np.arange(i+2,i+2+len(a))
            for k,col in enumerate(("length","food","face","hunger","act"),1):
                m[n:n+len(a),k] = a[col]
        h.flush()
        m.flush()
        del h,m
        (dest/"complete").touch()
    assert (idx[:,:240]<TRAIN).all() and (idx[:,240:]>=OFFSET).all()
    m = alloc("suffix",len(y),6)
    m[:,0] = np.cumsum(y["length"],dtype=np.int32)+399
    for k,col in enumerate(("length","food","face","hunger","act"),1):
        m[:,k] = y[col]
    h = alloc("coords",400+len(b))
    h[:400] = 0
    h[400:] = b
    m.flush()
    h.flush()
    np.save(dest/"idx.npy",idx)
    from .phase113 import save
    save(dest/"task.json",dict(name=name,round=r,draws=digest(idx)))


class Window:
    def __init__(self,device="cuda"):
        self.a,self.b,self.c,self.d = (np.load(ROOT/"staging"/(key+".npy"),mmap_mode="r")
                                  for key in ("meta","head","suffix","coords"))
        self.relative = np.arange(-399,1,dtype=np.int32)
        self.ends = np.arange(399,BATCH*400,400,dtype=np.int32)
        self.ids = torch.arange(BATCH,dtype=torch.int32,device=device)
        self.data = x = object.__new__(bc.Boards)
        x.device = device
        x.n = BATCH
        x.index = torch.arange(400,device=device)
        x.directions = torch.eye(4,device=device)
        x.levels = torch.from_numpy(np.arange(401,dtype=np.float32)/400).to(device)
        x.heads = torch.zeros(BATCH*400,dtype=torch.int16,device=device)
        x.meta = torch.zeros((BATCH,6),dtype=torch.int32,device=device)
        x.meta[:,0].copy_(torch.from_numpy(self.ends))
        x.meta[:,1] = 3

    def stage(self,idx):
        x = self.data
        m = np.vstack((self.a[idx[:240]],self.c[idx[240:]-OFFSET]))
        offsets = m[:,0,None]+self.relative
        heads = np.vstack((self.b[offsets[:240]],self.d[offsets[240:]]))
        m[:,0] = self.ends
        x.heads.copy_(torch.from_numpy(heads.ravel()))
        x.meta.copy_(torch.from_numpy(m))
        return self.ids


def pack_test(p):
    p.stage("pilot",detail="W1-A 既存1,024更新の分割復元準備")
    stage_data(p,"W1-A",3,*materialize("W1-A",3))


def stream_test(p):
    p.stage("pilot",detail="1バッチ転送・W1-A の保存済み最終1,024更新を照合")
    name,r = "W1-A",3
    x = Window()
    idx = np.load(ROOT/"staging"/"idx.npy",mmap_mode="r")
    saved = bc.load(cp(name,r).with_name("resume-3.pt"))
    assert saved["indices"]==digest(idx)
    memory("stream_before")
    t = bc.Learner(x.data,LABELS[name[-1]],BATCH,"bf16",saved,factory=partial(network,"K2"))
    memory("stream_graph")
    torch.cuda.empty_cache()
    start = time.perf_counter()
    for batch in idx[3072:]:
        t.run(x.stage(batch))
    torch.cuda.synchronize()
    memory("stream_check")
    final = bc.load(cp(name,r))
    bc.match(t.snapshot(),{k:final[k] for k in train.STATE})
    print("exact",time.perf_counter()-start,flush=True)


def handoff(p,kind,name,r,idx,y,b):
    from .phase1210 import Recycle
    from .phase113 import save
    rec = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
    assert (rec["draws"],rec["labels"],rec["bodies"])==(digest(idx),digest(y),digest(b))
    stage_data(p,name,r,idx,y,b)
    save(ROOT/"pending.json",dict(kind=kind,name=name,r=r,hash=rec["draws"]))
    p.wait("抽出列を保存・作業メモリ解放","1バッチ転送で継続")
    raise Recycle


def window(p):
    from .phase1210_run import restore,update_batches,TRIALS,SIZE,read,save,sha
    task = read(ROOT/"pending.json")
    name,r = task["name"],task["r"]
    dest = cp(name,r)
    replay = task["kind"]=="verify"
    if not replay and dest.exists():
        assert bc.load(dest)["indices"]==task["hash"]
        return
    idx = np.load(ROOT/"staging"/"idx.npy",mmap_mode="r")
    assert task["hash"]==digest(idx)
    partial_file = dest.with_name(f"resume-{r}.pt")
    pos = 0
    if partial_file.exists():
        initial = bc.load(partial_file)
        pos = initial["batch"]
        assert initial["indices"]==task["hash"]
    else:
        initial = bc.load(cp(name,r-1))
    j = TRIALS.index(name)
    if replay:
        assert pos==3072
        p.stage("test",detail=f"{name} 最終1024更新を再実行",trial=name,evaluated=j,total_evaluations=15)
    else:
        p.training(name,LABELS[name[-1]],completed_steps=j*3*SIZE,steps=(r-1)*SIZE+pos*BATCH,
                   budget=3*SIZE,updates=(3*j+r-1)*UPDATES+pos,method=name[:2],unit="標本",done_trials=j,
                   epoch=r,batch=pos,detail=f"{name} R{r} 分割転送・Adam復元")
    x = Window()
    memory("pre")
    t = restore(x.data,name,r,initial,pos)
    t.window = x
    torch.cuda.empty_cache()
    if replay:
        for batch in idx[pos:]:
            t.run(x.stage(batch))
        final = bc.load(dest)
        bc.match(t.snapshot(),{k:final[k] for k in train.STATE})
        assert all(int(w["step"])==171132 for w in t.opt.state.values())
        save(ROOT/"verified"/(name+".json"),dict(name=name,updates=1024,adam=171132,exact=True,
              model=bc.weights_id(t.model),draws=digest(idx),checkpoint=sha(dest)))
    else:
        update_batches(p,name,r,idx,dest,t,initial,pos,rows("design"),r-1,45,3)
        assert all(int(w["step"])==START+r*UPDATES for w in t.opt.state.values())
    memory("finished")
