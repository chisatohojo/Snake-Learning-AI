"""Independent pilots, inference and optimizer passes in separate processes."""
import gc
import time
from functools import partial
import numpy as np
import torch
from .phase130_data import Stream,k,w
from .phase130_model import Depth,DEPTH,PARAMS,inspect
from .phase130_tasks import (ROOT,PUBLIC,MAPS,NEW,SEEDS,PILOT,TRIALS,TRAIN,SAMPLES,UPDATES,
                             rows,read,sha,table,guarded)
from .phase130 import headroom
from .phase113 import save
from . import phase120 as bc


class EagerAdam(torch.optim.Adam):
    """Eager-only PyTorch 2.9 Adam without importing TorchDynamo for graph breaks.

    Keep upstream optimizer math, fused kernels and state format. No differentiable
    optimizer or torch.compile in this experiment. Verify against the stock pilot.
    """
    add_param_group=torch.optim.Adam.add_param_group.__wrapped__
    zero_grad=torch.optim.Adam.zero_grad.__wrapped__
    state_dict=torch.optim.Adam.state_dict.__wrapped__
    load_state_dict=torch.optim.Adam.load_state_dict.__wrapped__
    step=torch.no_grad()(torch.optim.Adam.step.__wrapped__)


def lean(*args,**kwargs):
    # Scoped to the single learner construction in this isolated subprocess.
    from unittest.mock import patch
    with patch.object(torch.optim,"Adam",EagerAdam):
        return bc.Learner(*args,**kwargs)


def build(method,seed):
    return Depth(seed,method)


def usage():
    import psutil
    m=psutil.Process().memory_info()
    return dict(private=m.private/2**20,rss=m.rss/2**20,commit_free=headroom(),
                vram=torch.cuda.max_memory_reserved()/2**20,
                vram_used=(torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])/2**20)


def measure(func,n):
    torch.cuda.synchronize()
    t=time.perf_counter()
    for i in range(n):
        func(i)
    torch.cuda.synchronize()
    return 1000*(time.perf_counter()-t)/n


def forward(method,stream,idx):
    data=stream.data
    x,y=data.decode(stream.stage(idx[0]))
    initial=build("X0",PILOT)
    net=build(method,PILOT)
    for key,t in initial.state_dict().items():
        assert torch.equal(t,net.state_dict()[key])
    net.cuda()
    initial.cuda()
    with torch.no_grad():
        before=initial(x)
    z,blocks=inspect(net,x,y)
    torch.testing.assert_close(z,before,atol=0,rtol=0)
    assert z.shape==(256,3) and all(np.isfinite(t["gradient"]) and t["gradient"]>0 for t in blocks)
    with torch.inference_mode():
        single=net(x[:1])
        error=float((single-z[:1]).abs().max())
        torch.testing.assert_close(single,z[:1],atol=1e-5,rtol=1e-5)
        one=measure(lambda i:net(x[:1]),200)
        full=measure(lambda i:net(x),50)
    return dict(method=method,initial=bc.weights_id(net),output=w.digest(z.cpu().numpy()),
                max_error=error,one_ms=one,batch_ms=full,**usage(),blocks=blocks)


def pilot(p,method,kind):
    folder=ROOT/"pilot"
    dest=folder/(method+"-"+kind+".json")
    if dest.exists():
        return
    assert method in DEPTH
    p.stage("pilot",detail=f"{method} {kind} 単独プロセスで計測",method=f"{DEPTH[method]}段 {PARAMS[method]:,}",
            trial=method,seed=PILOT,evaluated=0,total_evaluations=256)
    stream=Stream()
    stream.select("A",1)
    idx=np.random.default_rng(PILOT).integers(TRAIN,size=(256,256),dtype=np.int32)
    if kind=="forward":
        result=forward(method,stream,idx)
    else:
        assert method!="X2"
        factory=partial(build,method)
        if kind in ("train","lean","light","limit"):
            create=lean if kind in ("lean","light","limit") else bc.Learner
            t=create(stream.data,PILOT,256,"bf16",factory=factory)
            start=usage()
            for batch in idx[:32]:
                t.run(stream.stage(batch))
            snap=t.snapshot()
            for b in t.model.blocks[4:]:
                assert b.weight.norm()>0
            if method=="X1":
                assert not torch.equal(t.model.blocks[4].weight,t.model.blocks[5].weight)
            import io
            buf=io.BytesIO()
            def checkpoint(_):
                buf.seek(0)
                torch.save(snap,buf)
                buf.seek(0)
                bc.match(bc.load(buf),snap)
            save_ms=measure(checkpoint,1)
            p.update(detail=f"{method} 32更新からの再現検証",evaluated=32)
            t.stats.zero_()
            ms=measure(lambda i:t.run(stream.stage(idx[32+i])),224)
            assert torch.isfinite(t.stats).all()
            final=t.snapshot()
            result=dict(method=method,update_ms=ms,save_verify_ms=save_ms,
                        loss=float(t.stats[0]/(224*256)),warm=start["private"],
                        draws=w.digest(idx),finish=bc.weights_id(t.model),**usage())
            del t,snap
            gc.collect()
            torch.cuda.empty_cache()
            buf.seek(0)
            state=bc.load(buf)
            t=create(stream.data,PILOT,256,"bf16",state,factory=factory)
            for batch in idx[32:]:
                t.run(stream.stage(batch))
            bc.match(final,t.snapshot())
            if kind in ("lean","light","limit"):
                standard=read(folder/(method+"-train.json"))
                for field in ("draws","loss","finish"):
                    assert result[field]==standard[field]
            result["reproduced"]=True
            result["peak_private"]=max(result["private"],usage()["private"])
            result["min_free"]=min(start["commit_free"],result["commit_free"],headroom())
        else:
            raise ValueError(kind)
    print(result,flush=True)
    save(dest,result)


def register(p):
    p.stage("aggregation",detail="パイロット検証と事前登録")
    forward_rows,training,blocks=[],[],[]
    for method in DEPTH:
        data=read(ROOT/"pilot"/(method+"-forward.json"))
        blocks.extend(dict(method=method,**r) for r in data.pop("blocks"))
        forward_rows.append(data)
        if method!="X2":
            training.append(read(ROOT/"pilot"/(method+"-train.json")))
    assert len({x["output"] for x in forward_rows})==1
    assert training[0]["draws"]==training[1]["draws"]
    assert all(x["reproduced"] for x in training)
    for name,data in (("pilot_forward",forward_rows),("pilot_training",training),("pilot_blocks",blocks)):
        table(name,data)
    assert len(rows("inputs"))==85
    assert read(ROOT/"preflight.json")["matches"]==[]
    assert set(NEW).isdisjoint(list(bc.FIXED)+list(bc.DEV))
    config=dict(base="d0131f74da7c1933663294116464c6f8e1148eb1",trials=TRIALS,seeds=SEEDS,
        pilot=PILOT,depth=DEPTH,params=PARAMS,init="K2 fresh common, zero residuals after block 4",
        coefficient=.25,lr=.0003,loss="CrossEntropy",adam=True,clip=10,training="bf16",eval="fp32",
        batch=256,updates=UPDATES,samples=SAMPLES,stage_ends=[5,8,11,14,17],
        sources=["I0","K2","L1","U2","W1"],inputs=sha(PUBLIC/"inputs.json"),
        maps=sha(ROOT/"maps.json"),fixed=list(bc.FIXED),dev=list(bc.DEV),
        newA=list(NEW[:100]),newB=list(NEW[100:]),modes=["M0","M1","M2"],
        primary="combined M0 X1-X0",transfer=256,bootstrap=[3125,50000],bootstrap_seed=130,
        branches="Phase 12.10 L1 and U2 200 each, heldout only, 100 moves")
    for folder in (PUBLIC,ROOT):
        save(folder/"design.json",config,lock=True)
