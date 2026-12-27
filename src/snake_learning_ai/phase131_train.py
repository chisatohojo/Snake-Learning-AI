"""Matched continuation of X0 using frozen W1 batches. No policy rollout in training."""
from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phase130_data import Stream, indices
from .phase130_model import Depth
from .phase130_pilot import EagerAdam, usage
from .phase130_train import load as original, STATE, bc
from .phase130_tasks import cp as source, MAPS
from .phase131 import guarded, checkpoint, ALARM
from .phase131_data import (ROOT, PUBLIC, PILOT, SEEDS, TRIALS, OFFSET, NEW,
                            save, table, rows, sha, read)

WEIGHTS={"Y0":(0.,0.),"Y1":(.1,0.),"Y2":(0.,.1),"Y3":(.1,.1)}


class Multi(Depth):
    def __init__(self,seed):
        super().__init__(seed,"X0")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(131000+seed)
            self.safe=nn.Linear(128,3)
            self.escape=nn.Linear(128,3)

    def heads(self,x):
        h=self.back[:-1](self.features(x))
        return self.back[-1](h),self.safe(h),self.escape(h)


def objective(pred,y,bits):
    action,safe,escape=pred
    targets=(bits[:,None].long()>>torch.arange(6,device=y.device)) & 1
    ok=targets[:,:3].float()
    paths=targets[:,3:].float()
    path_loss=F.binary_cross_entropy_with_logits(escape.float(),paths,reduction="none")
    return (F.cross_entropy(action.float(),y),
            F.binary_cross_entropy_with_logits(safe.float(),ok),
            (path_loss*ok).sum()/ok.sum().clamp_min(1))


def branch(letter):
    old=original("X0-"+letter,17)
    net=Multi(SEEDS[letter])
    missing,extra=net.load_state_dict(old["model"],strict=False)
    assert not extra and len(missing)==4 and all(k.startswith(("safe.","escape.")) for k in missing)
    adam=deepcopy(old["adam"])
    group,=adam["param_groups"]
    assert group["lr"]==.0003 and group["params"]==list(range(len(group["params"])))
    start=len(group["params"])
    for k,param in enumerate(list(net.parameters())[start:],start):
        group["params"].append(k)
        adam["state"][k]=dict(step=torch.tensor(0.),exp_avg=torch.zeros_like(param),
                              exp_avg_sq=torch.zeros_like(param))
    return dict(model=net.state_dict(),adam=adam,rng=old["rng"],cuda=old["cuda"])


def stream_ids(letter,r):
    # Preserve complete batches, incl. the original 240/8/4/4 mix and repeat limits.
    f=indices(letter,14+r)
    assert sha(f)==read(MAPS.parent/"maps.json")[f.name]
    idx=np.load(f,mmap_mode="r").reshape(4096,256)
    return idx[np.random.default_rng([131,SEEDS[letter],r]).permutation(len(idx))]


def digest(ids):
    from hashlib import sha256
    return sha256(ids.tobytes()).hexdigest()


class Trainer:
    def __init__(self,name,state):
        self.letter=name[-1]
        self.model=Multi(SEEDS[self.letter]).cuda()
        self.model.load_state_dict(state["model"])
        self.opt=EagerAdam(self.model.parameters(),lr=.0003,fused=True,capturable=True)
        self.opt.load_state_dict(deepcopy(state["adam"]))
        self.stream=Stream()
        self.stream.select(self.letter,17)
        self.labels=[np.load(ROOT/"labels"/(k+".npy"),mmap_mode="r") for k in ("base",self.letter)]
        self.bits=torch.zeros(256,dtype=torch.uint8,device="cuda")
        self.stats=torch.zeros(5,device="cuda")
        self.coeff=WEIGHTS[name[:2]]
        for _ in range(4):
            self.step()
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(deepcopy(state["adam"]))
        self.stats.zero_()
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda"])
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
            self.step()
        bc.match(self.snapshot(),{k:state[k] for k in STATE})

    def prepare(self,ids):
        self.stream.stage(ids)
        labels=np.concatenate((self.labels[0][ids[:240]],self.labels[1][ids[240:]-OFFSET]))
        self.bits.copy_(torch.from_numpy(labels))

    def losses(self):
        x,y=self.stream.data.decode(self.stream.ids)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            pred=self.model.heads(x)
        return objective(pred,y,self.bits),(pred[0].argmax(1)==y).float().mean()

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        (ce,s,t),acc=self.losses()
        (ce+self.coeff[0]*s+self.coeff[1]*t).backward()
        norm=nn.utils.clip_grad_norm_(self.model.parameters(),10.)
        self.opt.step()
        self.stats.add_(torch.stack([ce.detach(),s.detach(),t.detach(),norm,acc]))

    def run(self,ids):
        self.prepare(ids)
        self.graph.replay()

    def snapshot(self):
        return dict(model=self.model.state_dict(),adam=self.opt.state_dict(),
                    rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())


def pilot(p):
    p.stage("pilot",detail="独立バッチ・共有層勾配と再計算検証")
    start=branch("A")
    # A separate stream of independently composed minibatches, discarded afterwards.
    rng=np.random.default_rng(PILOT)
    idx=rng.integers(6245241,size=(320,256),dtype=np.int32)
    idx[:,240:]=OFFSET+rng.integers(len(np.load(MAPS/"A-meta.npy",mmap_mode="r")),size=(320,16))
    t=Trainer("Y3-A",start)
    params=list(t.model.parameters())[:-6]
    assert {id(p) for p in params}.isdisjoint(id(p) for head in (t.model.safe,t.model.escape,t.model.back[-1]) for p in head.parameters())
    records=[]
    for ids in idx[:32]:
        guarded(p)
        t.prepare(ids)
        losses,_=t.losses()
        grads=[torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)]) for loss in losses]
        norms=[float(g.norm()) for g in grads]
        cos=[float(F.cosine_similarity(grads[i],grads[j],dim=0)) for i,j in ((0,1),(0,2),(1,2))]
        bits=t.bits.cpu().tolist()
        safe=sum((v&7).bit_count() for v in bits)
        esc=sum((v>>3).bit_count() for v in bits)
        records.append(dict(ce=float(losses[0].detach()),safe=float(losses[1].detach()),escape=float(losses[2].detach()),
            grad_ce=norms[0],grad_safe=norms[1],grad_escape=norms[2],cos_safe=cos[0],cos_escape=cos[1],cos_aux=cos[2],
            relative=float((.1*grads[1]+.1*grads[2]).norm())/norms[0],safe_positive=safe/768,escape_positive=esc/safe))
    table("pilot_gradients",records)
    assert max(r["relative"] for r in records)<1
    for ids in idx[32:64]:
        t.run(ids)
    saved=deepcopy(t.snapshot())
    torch.cuda.synchronize()
    clock=perf_counter()
    for ids in idx[64:]:
        t.run(ids)
    torch.cuda.synchronize()
    sec=perf_counter()-clock
    metrics={k:float(np.mean([r[k] for r in records])) for k in records[0]}
    final=deepcopy(t.snapshot())
    del t
    t=Trainer("Y3-A",saved)
    for ids in idx[64:]:
        t.run(ids)
    bc.match(final,t.snapshot())
    assert torch.isfinite(t.stats).all()
    result=dict(**metrics,**usage(),updates_s=256/sec,reproduced=True,seed=PILOT)
    save(ROOT/"pilot.json",result)
    print(result,flush=True)


def register():
    from math import ceil
    assert not read(ROOT/"preflight.json")["matches"]
    bench=read(ROOT/"pilot.json")
    assert bench["reproduced"] and bench["relative"]<1
    peaks=[float(x.split(",")[4]) for x in (ROOT/"watch.csv").read_text().splitlines() if x.startswith("pilot,")]
    assert len({row["letter"] for row in rows("rescue_mean")})==6
    spec=dict(base="bfa1bd2b6ff7ee695303f75621bd80edfc137666",seeds=SEEDS,trials=TRIALS,coefficients=WEIGHTS,
        init="X0 block 17, Adam including clock; new 128x3 heads, common seed, new moments",
        teacher="W1 frozen batches, 240+16, whole-batch permutation per round",
        loss="CE + mean BCE safe on 3 + mean BCE escape on immediately safe candidates only",
        lr=.0003,clip=10,precision="bf16 training, fp32 evaluation",batch=256,rounds=3,updates=4096,
        draw_hashes={l:[digest(stream_ids(l,r)) for r in range(1,4)] for l in SEEDS},
        source={l:sha(source("X0-"+l,17)) for l in SEEDS},labels=rows("labels"),
        fixed=list(bc.FIXED),newA=list(NEW[:100]),newB=list(NEW[100:]),
        primary="combined M0 Y3-Y0",bootstrap=[3125,50000],bootstrap_seed=130,
        pilot=bench,private_mib=ceil(max(peaks+[bench["private"]])),
        heldout="Phase 13.0 clean masks. L1 and U2, 200 branches each. Positive threshold 0.5")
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
    for v in spec["labels"]:
        if v["key"] in ("base",l):
            assert sha(ROOT/"labels"/(v["key"]+".npy"))==v["labels"]
    files=[x for x in ("resume","last") if (dest/(x+".pt")).exists()]
    state=max((load(name,x) for x in files),key=lambda s:s["n"]) if files else branch(l)
    n=state.get("n",0)
    history=state.get("history",[])
    j=TRIALS.index(name)
    p.training(name,SEEDS[l],completed_steps=j*3145728,steps=n*256,budget=3145728,
        updates=j*12288+n,unit="標本",done_trials=j,total_trials=20,total_transitions=62914560,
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
                     epoch=r,speed=rate*256,remaining_s=(245760-j*12288-n)/rate,loss=float(sums[0]/(n-start)))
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
        p.stage("trained",detail="全20試行・再計算一致")
