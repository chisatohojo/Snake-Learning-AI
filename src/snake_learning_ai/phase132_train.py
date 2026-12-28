"""One factor at a time: change only the escape loss on the Phase 13.1 stream."""
from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F

from .phase131_train import (Trainer as Previous, branch, objective, stream_ids, digest,
                             bc, STATE, usage, load as previous_state, source)
from .phase130_data import Stream
from .phase132 import guarded, checkpoint, ALARM
from .phase132_data import (ROOT,PUBLIC,OLD,OLD_DESIGN,NEW,PILOT,SEEDS,TRIALS,OFFSET,MAPS,
                            save,table,rows,sha,read)

BASE="08d2bfb1160ad93cae6fd3ff001cfc67ee157222"
SCALE=4.
RANK=.2


def targets(bits):
    mask=torch.arange(3,device=bits.device)
    valid=(bits[:,None].long()>>mask)&1
    good=(bits[:,None].long()>>(mask+3))&valid
    bad=valid-good
    return valid.bool(),good.bool(),bad.bool()


def escape_loss(z,bits,mode,scale=SCALE,alpha=RANK):
    valid,good,bad=targets(bits)
    z=z.float()
    bce=F.binary_cross_entropy_with_logits(z,good.float(),reduction="none")
    if mode in ("Z1","Z2"):
        strong=bad if mode=="Z1" else (bad.any(1)&good.any(1))[:,None]
        weight=valid.float()*(1+(scale-1)*strong.float())
        return (weight*bce).sum()/weight.sum().clamp_min(1)
    base=(bce*valid).sum()/valid.sum().clamp_min(1)
    if mode=="Z0":
        return base
    if mode!="Z3":
        raise ValueError(mode)
    pairs=bad[:,:,None]&good[:,None,:]
    counts=pairs.sum((1,2))
    terms=F.softplus(z[:,:,None]-z[:,None,:])
    per_board=(terms*pairs).sum((1,2))/counts.clamp_min(1)
    rank=per_board.sum()/(counts>0).sum().clamp_min(1)
    # Empty minibatch of pairs: no rank gradient, retain the 0.8 BCE term.
    return (1-alpha)*base+alpha*rank


class Trainer(Previous):
    def __init__(self,name,state):
        self.mode=name[:2]
        # Decode only a single compact batch on CPU. Keep the captured input's
        # dtype, strides and order exactly as in Boards.decode.
        self.host=torch.zeros(256,400,9,pin_memory=True)
        self.inputs=self.host.cuda().view(256,20,20,9).permute(0,3,1,2)
        self.actions=torch.zeros(256,device="cuda",dtype=torch.long)
        self.index=np.arange(256)
        self.level=np.arange(401,dtype="f4")/400
        self.checked=False
        super().__init__("Y3-"+name[-1],state)
        self.stream=Stream("cpu")
        self.stream.select(self.letter,17)

    def prepare(self,ids):
        super().prepare(ids)
        stream=self.stream.data
        meta=stream.meta.numpy()
        b=stream.heads.numpy().reshape(256,400)[:,::-1]
        x=self.host.numpy()
        x.fill(0)
        x[self.index,b[:,0],0]=1
        x[self.index,meta[:,2],2]=1
        x[self.index,:,3+meta[:,3]]=1
        x[:,:,8]=self.level[meta[:,4],None]
        order=meta[:,1,None]+self.stream.relative[::-1]
        i,j=np.nonzero(order>0)
        x[i,b[i,j],7]=self.level[order[i,j]]
        x[i,b[i,j],1]=j!=0
        if not self.checked:
            ref,y=stream.decode(self.stream.ids)
            torch.testing.assert_close(ref,self.host.view(256,20,20,9).permute(0,3,1,2),rtol=0,atol=0,check_stride=True)
            assert np.array_equal(y.numpy(),meta[:,5])
            self.checked=True
        self.inputs.copy_(self.host.view(256,20,20,9).permute(0,3,1,2))
        self.actions.copy_(stream.meta[:,5].long())

    def losses(self):
        x,y=self.inputs,self.actions
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            pred=self.model.heads(x)
        ce,safe,base=objective(pred,y,self.bits)
        loss=base if self.mode=="Z0" else escape_loss(pred[2],self.bits,self.mode)
        return (ce,safe,loss),(pred[0].argmax(1)==y).float().mean()


def baseline(p):
    p.stage("test",detail="Z0 分岐元・全保存点・最終1,024更新照合",evaluated=0,total_evaluations=5)
    checks=[]
    for i,letter in enumerate(SEEDS):
        guarded(p)
        name="Y3-"+letter
        assert sha(source("X0-"+letter,17))==OLD_DESIGN["source"][letter]
        start=branch(letter)
        end=previous_state(name)
        from .phase131_train import Multi
        net=Multi(SEEDS[letter])
        net.load_state_dict(start["model"])
        assert bc.weights_id(net)==end["initial"] and sum(x.numel() for x in net.parameters())==273449
        for n in (1,2,3):
            h=digest(stream_ids(letter,n))
            assert h==OLD_DESIGN["draw_hashes"][letter][n-1]
            rows_n=[x for x in end["history"] if x["round"]==n]
            assert all(r["draws"]==h for r in rows_n) and sum(r["count"] for r in rows_n)==4096
        last=previous_state(name,"last")
        assert last["n"]==11264 and end["n"]==12288
        t=Trainer("Z0-"+letter,last)
        for ids in stream_ids(letter,3)[3072:]:
            t.run(ids)
        bc.match(t.snapshot(),{k:end[k] for k in STATE})
        check=read(OLD/name/"exact.json")
        assert check["sha"]==sha(OLD/name/"end.pt") and bc.weights_id(t.model)==check["weights"]
        checks.append(check)
        del t
        p.update(evaluated=i+1)
    table("baseline",checks)


def pilot(p):
    p.stage("pilot",detail="独立バッチ・損失別の共有勾配測定")
    start=branch("A")
    rng=np.random.default_rng(PILOT)
    idx=rng.integers(6245241,size=(320,256),dtype=np.int32)
    idx[:,240:]=OFFSET+rng.integers(len(np.load(MAPS/"A-meta.npy",mmap_mode="r")),size=(320,16))
    t=Trainer("Z3-A",start)
    params=list(t.model.parameters())[:-6]
    records=[]
    for i,ids in enumerate(idx[:32]):
        t.prepare(ids)
        x,y=t.inputs,t.actions
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            z=t.model.heads(x)
        ce,safe,base=objective(z,y,t.bits)
        valid,good,bad=targets(t.bits)
        pairs=good.sum(1)*bad.sum(1)
        counts={f"{key}{a}":int(v[:,a].sum()) for key,v in [("safe",valid),("good",good),("loss",bad)] for a in range(3)}
        def grad(v):
            return torch.cat([g.flatten() for g in torch.autograd.grad(v,params,retain_graph=True)])
        gc,gs=grad(ce),grad(safe)
        for method,scale in [("Z0",1),*((m,w) for m in ("Z1","Z2") for w in (2,4,8)),("Z3",1)]:
            e=escape_loss(z[2],t.bits,method,scale)
            if method=="Z0":
                torch.testing.assert_close(base,e)
            ge=grad(e)
            records.append(dict(batch=i,method=method,scale=scale,boards=int((pairs>0).sum()),pairs=int(pairs.sum()),
                ce=float(ce.detach()),safe=float(safe.detach()),escape=float(e.detach()),ce_norm=float(gc.norm()),
                safe_norm=float(gs.norm()),escape_norm=float(ge.norm()),cos_safe=float(F.cosine_similarity(gc,gs,dim=0)),
                cos_escape=float(F.cosine_similarity(gc,ge,dim=0)),relative=float((.1*(gs+ge)).norm()/gc.norm()),**counts))
        guarded(p)
    table("gradients",records)
    assert all(np.isfinite(list(v for v in r.values() if not isinstance(v,str))).all() and r["relative"]<1 for r in records)
    del gc,gs,ge,ce,safe,base,e,z,t
    bench=[]
    for mode in ("Z1","Z2","Z3"):
        t=Trainer(mode+"-A",start)
        for ids in idx[32:64]:
            t.run(ids)
        saved=deepcopy(t.snapshot())
        torch.cuda.synchronize()
        clock=perf_counter()
        for ids in idx[64:]:
            t.run(ids)
        torch.cuda.synchronize()
        sec=perf_counter()-clock
        assert torch.isfinite(t.stats).all()
        final=deepcopy(t.snapshot())
        del t
        t=Trainer(mode+"-A",saved)
        for ids in idx[64:]:
            t.run(ids)
        bc.match(final,t.snapshot())
        row=dict(method=mode,**usage(),updates_s=256/sec,seed=PILOT)
        bench.append(row)
        print(row,flush=True)
        del t,final,saved
    table("pilot",bench)


def register():
    from math import ceil
    assert not read(ROOT/"preflight.json")["matches"] and len(rows("baseline"))==5
    bench=rows("pilot")
    peaks=[float(x.split(",")[4]) for x in (ROOT/"watch.csv").read_text().splitlines() if x.startswith(("baseline,","pilot,"))]
    assert len(bench)==3
    spec=dict(base=BASE,seeds=SEEDS,trials=TRIALS,scale=SCALE,rank=RANK,
        loss="CE + 0.1 safety + 0.1 escape; no pairs: 0.8 BCE in Z3; weighted candidate mean in Z1/Z2",
        init="X0 block 17 with Adam and RNG, common heads (Y3)",lr=.0003,clip=10,
        precision="bf16 training, fp32 evaluation",batch=256,rounds=3,updates=4096,
        teacher="W1 frozen Y3 ordered batches (240+16)",draw_hashes=OLD_DESIGN["draw_hashes"],
        source=OLD_DESIGN["source"],labels=OLD_DESIGN["labels"],fixed=list(bc.FIXED),
        newA=list(NEW[:100]),newB=list(NEW[100:]),primary="combined M0 Z3-Z0",
        bootstrap=[3125,50000],bootstrap_seed=130,pilot=bench,private_mib=ceil(max(peaks)),
        heldout="84,074 previous; X0 A-E Phase 13.1 newA/B every 25 steps, exclude exact overlaps. Threshold 0.5")
    for root in (ROOT,PUBLIC):
        save(root/"design.json",spec,lock=True)


def load(name,file="end"):
    data=bc.load(ROOT/name/(file+".pt"))
    assert data["name"]==name and data["design"]==sha(ROOT/"design.json")
    steps=[int(v["step"]) for v in data["adam"]["state"].values()]
    assert steps[:-4]==[171132+data["n"]]*(len(steps)-4) and steps[-4:]==[data["n"]]*4
    return data


def study(p,name):
    dest=ROOT/name
    if (dest/"end.pt").exists():
        load(name)
        return
    l=name[-1]
    spec=read(ROOT/"design.json")
    assert spec["source"][l]==sha(source("X0-"+l,17))
    assert (spec["scale"],spec["rank"])==(SCALE,RANK)
    for v in spec["labels"]:
        if v["key"] in ("base",l):
            assert sha(OLD/"labels"/(v["key"]+".npy"))==v["labels"]
    files=[x for x in ("resume","last") if (dest/(x+".pt")).exists()]
    state=max((load(name,x) for x in files),key=lambda s:s["n"]) if files else branch(l)
    n=state.get("n",0)
    history=state.get("history",[])
    j=TRIALS.index(name)
    p.training(name,SEEDS[l],completed_steps=j*3145728,steps=n*256,budget=3145728,
        updates=j*12288+n,unit="標本",done_trials=j,total_trials=15,total_transitions=47185920,
        detail=name+" 復元照合",method=name[:2],evaluated=0,total_evaluations=0)
    t=Trainer(name,state)
    initial=state.get("initial",bc.weights_id(t.model))
    for r in range(n//4096+1,4):
        stream=stream_ids(l,r)
        key=digest(stream)
        assert key==spec["draw_hashes"][l][r-1]
        t.stats.zero_()
        clock=perf_counter()
        for i in range(n%4096,4096):
            t.run(stream[i])
            n+=1
            if n%128:
                continue
            sums=t.stats.cpu().numpy()
            elapsed=perf_counter()-clock
            assert np.isfinite(sums).all()
            start=history[-1]["n"] if history else 0
            rate=(n-start)/elapsed
            p.tick(n*256,j*12288+n)
            p.update(detail=f"{name} R{r}/3  {i+1}/4096  CE {sums[0]/(n-start):.5f}",batch=i+1,
                     epoch=r,speed=rate*256,remaining_s=(184320-j*12288-n)/rate,loss=float(sums[0]/(n-start)))
            low=ALARM.exists()
            if low or n%1024==0:
                record=dict(name=name,n=n,round=r,draws=key,seconds=elapsed,count=n-start,
                    **dict(zip(("ce","safe","escape","grad","accuracy"),map(float,sums/(n-start)))),**usage())
                history.append(record)
                t.stats.zero_()
                clock=perf_counter()
                if low or n in (4096,8192,11264,12288):
                    p.stage("saving",detail=f"{name} {n:,}更新 Adam・乱数状態を検証")
                    keyname={11264:"last",12288:"end"}.get(n,"resume")
                    checkpoint(dest/(keyname+".pt"),dict(**t.snapshot(),name=name,n=n,history=history,
                               initial=initial,design=sha(ROOT/"design.json")))


def verify(p,name):
    p.stage("test",detail=name+" 11,264更新から再計算")
    state=load(name,"last")
    assert state["n"]==11264
    t=Trainer(name,state)
    for b in stream_ids(name[-1],3)[3072:]:
        t.run(b)
    end=load(name)
    assert end["n"]==12288
    bc.match(t.snapshot(),{k:end[k] for k in STATE})
    save(ROOT/name/"exact.json",dict(name=name,updates=1024,exact=True,initial=end["initial"],
        sha=sha(ROOT/name/"end.pt"),weights=bc.weights_id(t.model)))
    p.update(done_trials=TRIALS.index(name)+1)
    if name==TRIALS[-1]:
        p.stage("trained",detail="全15試行・再計算一致")
