"""Offline learner. No rollout buffers and no dynamic teacher selection."""
import time
import numpy as np
import torch
from functools import partial
from . import phase120 as bc
from .phase130 import ROOT,ALARM,headroom,stash,Pause
from .phase130_tasks import (SEEDS,TRIALS,SAMPLES,UPDATES,BATCH,stage,read,rows,cp,sha,archive)
from .phase130_data import Stream,indices,w
from .phase130_model import DEPTH,PARAMS
from .phase130_pilot import build,usage,lean
from .phase113 import save

STATE=("model","adam","rng","cuda")
TOTAL=sum(SAMPLES)


def same(a,b):
    try:
        bc.match(a,b)
    except AssertionError:
        return False
    return True


def metadata(name,i):
    return next(x for x in rows("inputs") if x["block"]==i and x["letter"]==name[-1])


def load(name,i,part=False):
    path=cp(name,i)
    if part:
        path=path.with_name("resume.pt")
    state=bc.load(path)
    assert (state["name"],state["block"],state["design"])==(name,i,sha(ROOT/"design.json"))
    assert metadata(name,i)["draws"]==state["draws"]
    assert state["updates"]==sum(UPDATES[:i-1])+state["count"]
    assert all(int(z["step"])==state["updates"] for z in state["adam"]["state"].values())
    assert part==(state["count"]<UPDATES[i-1])
    return state


def resume(name,i):
    dest=cp(name,i).with_name("resume.pt")
    if dest.exists() and bc.load(dest)["block"]==i:
        return load(name,i,True),True
    return (load(name,i-1) if i>1 else None),False


def model(name,i):
    state=load(name,i)
    net=build(name[:2],SEEDS[name[-1]])
    net.load_state_dict(state["model"])
    assert bc.weights_id(net)==state["record"]["finish"]
    return net.eval().cuda()


def start(name,i,initial):
    ids=np.load(indices(name[-1],i),mmap_mode="r")
    assert ids.size==SAMPLES[i-1] and w.digest(ids)==metadata(name,i)["draws"]
    stream=Stream()
    stream.select(name[-1],i)
    learner=lean(stream.data,SEEDS[name[-1]],BATCH,"bf16",initial,
                       factory=partial(build,name[:2]))
    if initial:
        bc.match(learner.snapshot(),{k:initial[k] for k in STATE})
    return stream,ids,learner


def study(p,name,block):
    i=int(block)
    if cp(name,i).exists():
        load(name,i)
        return
    initial,partial_run=resume(name,i)
    count=initial["count"] if partial_run else 0
    sums=np.array(initial["sums"]) if partial_run else np.zeros(3)
    elapsed=initial["record"]["seconds"] if partial_run else 0.
    method=name[:2]
    j=TRIALS.index(name)
    base=sum(SAMPLES[:i-1])
    prev=j*sum(UPDATES)+sum(UPDATES[:i-1])
    tag=f"{name} 第{stage(i)}段階 "+(f"epoch {i}/5" if i<=5 else f"R{(i-6)%3+1}/3")
    p.training(name,SEEDS[name[-1]],completed_steps=j*TOTAL,steps=base+count*BATCH,
        budget=TOTAL,updates=prev+count,unit="標本",done_trials=j,total_trials=10,total_transitions=10*TOTAL,
        epoch=i,batch=count,detail=tag+" 復元・初期化",method=f"{method} 残差{DEPTH[method]}段 {PARAMS[method]:,}")
    stream,ids,t=start(name,i,initial)
    first=initial["record"]["start"] if partial_run else bc.weights_id(t.model)
    key=sha(ROOT/"design.json")
    draws=metadata(name,i)["draws"]
    t.stats.zero_()
    limit=UPDATES[i-1]
    step=4096 if i<=5 else (1024 if i==17 else 4096)
    tm=time.perf_counter()
    for b in range(count,limit):
        t.run(stream.stage(ids[b*BATCH:(b+1)*BATCH]))
        n=b+1
        final=n==limit
        if n%128 and not final and not (n%16==0 and ALARM.exists()):
            continue
        sums+=t.stats.cpu().numpy()
        t.stats.zero_()
        assert np.isfinite(sums).all()
        elapsed+=time.perf_counter()-tm
        samples=min(n*BATCH,len(ids))
        loss=float(sums[0]/samples)
        speed=samples/elapsed
        p.tick(base+samples,prev+n)
        label=f"{tag} {n:,}/{limit:,} loss {loss:.5f}"
        p.update(detail=label,batch=n,loss=loss,speed=speed,remaining_s=(10*TOTAL-p.state["transitions"])/speed,
                 commit_free_mib=headroom())
        low=ALARM.exists()
        if final or not n%step or low:
            # Never replace the 3072 checkpoint during replay of the final slice.
            if low and i==17 and 3072<n<limit:
                raise Pause
            path=cp(name,i)
            if not final:
                path=path.with_name("resume.pt")
            p.stage("saving",detail=label+" GPU解放と保存")
            record=dict(name=name,method=method,seed=SEEDS[name[-1]],block=i,stage=stage(i),
              samples=samples,updates=n,adam=sum(UPDATES[:i-1])+n,seconds=elapsed,
              speed=speed,loss=loss,grad=float(sums[1]/n),accuracy=float(sums[2]/samples),
              draws=draws,initial=t.initial,start=first,finish=bc.weights_id(t.model),**usage())
            print(name,i,n,round(speed),round(loss,6),flush=True)
            stash(path,dict(**t.snapshot(),name=name,block=i,design=key,draws=draws,
                            record=record,updates=record["adam"],count=n,sums=sums.tolist()))
        tm=time.perf_counter()


def verify(p,name):
    p.stage("test",detail=name+" 最終1,024更新再計算",evaluated=TRIALS.index(name),total_evaluations=10)
    saved=load(name,17,True)
    assert saved["count"]==3072
    stream,ids,t=start(name,17,saved)
    for batch in ids.reshape(-1,256)[3072:]:
        t.run(stream.stage(batch))
    final=load(name,17)
    bc.match(t.snapshot(),{k:final[k] for k in STATE})
    assert final["updates"]==171132
    save(ROOT/name/"verified.json",dict(name=name,updates=1024,exact=True,adam=171132,
           checkpoint=sha(cp(name,17)),finish=bc.weights_id(t.model)))
    if name==TRIALS[-1]:
        p.stage("trained",done_trials=10,detail="全10試行の再計算一致")
