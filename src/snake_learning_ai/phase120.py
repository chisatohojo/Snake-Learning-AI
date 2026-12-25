"""Phase 12.0. Sample individual expert decisions with replacement."""
from copy import deepcopy
from math import ceil
from time import perf_counter
import argparse
import hashlib
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .phase120_data import (ROOT, PUBLIC, TRAIN, VALID, SEEDS, DEV, FIXED, NEW, dataset,
                            guarded, table, read, save, Progress)
from .phase3 import configure
from .phase4 import config_for
from .cnn import cnn_network
from .phase103 import replace_result
from .training import resources

PILOT = 120901
TRIALS = [(f"I{m}-{letter}", seed) for letter,seed in zip("ABC",SEEDS) for m in (0,1)]


def network(seed):
    cfg = deepcopy(config_for("C"))
    cfg["architecture"]["convolutions"][0][0] = 9
    torch.manual_seed(seed)
    return cnn_network(cfg)


def weights_id(model):
    return hashlib.sha256(b"".join(x.detach().cpu().numpy().tobytes()
                                   for x in model.state_dict().values())).hexdigest()


def match(a,b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            match(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True):
            match(x,y)
    else:
        assert a==b


def save_pt(file, state):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    torch.save(state, tmp)
    copy = load(tmp)
    match(copy, state)
    replace_result(tmp, file)


def load(file):
    return torch.load(file, map_location="cpu", weights_only=True)


class Boards:
    """Store a short history of head positions, never an epoch of expanded boards."""
    def __init__(self, rows, offsets, device):
        self.device = device
        self.n = len(rows)
        pos = np.arange(len(rows), dtype=np.int32) + 400
        pos += np.repeat(2*np.arange(1,len(offsets),dtype=np.int32),np.diff(offsets))
        heads = np.zeros(int(pos[-1])+1,dtype=np.int32)
        heads[pos] = rows["head"]
        starts = pos[offsets[:-1]]
        heads[starts-1] = 209
        heads[starts-2] = 208
        meta = np.column_stack([pos]+[rows[k] for k in ("length","food","face","hunger","act")])
        self.heads = torch.from_numpy(heads).to(device)
        self.meta = torch.from_numpy(meta).to(device)
        self.index = torch.arange(400,device=device)
        self.directions = torch.eye(4,device=device)
        self.levels = torch.from_numpy(np.arange(401,dtype=np.float32)/400).to(device)

    def decode(self, ids):
        p, n, food, face, hunger, act = self.meta.index_select(0,ids).long().unbind(1)
        x = self.index
        b = self.heads[p[:,None]-x].long()
        order = n[:,None]-x
        valid = order>0
        # Padded coordinates have distinct destinations outside the board.
        plane = torch.zeros((len(ids),800),device=self.device)
        plane.scatter_(1,torch.where(valid,b,400+x),self.levels[order.clamp_min(0)])
        level = plane[:,:400]
        head = b[:,:1]==x
        food_plane = food[:,None]==x
        d = self.directions[face,None,:].expand(-1,400,-1)
        inp = torch.cat((head[:,:,None],((level>0)&~head)[:,:,None],food_plane[:,:,None],
                         d,level[:,:,None],self.levels[hunger,None,None].expand(-1,400,1)),2)
        return inp.view(-1,20,20,9).permute(0,3,1,2),act


class Sampling:
    def __init__(self, rows, offsets):
        self.rows = rows
        self.offsets = offsets
        self.sets = [np.arange(len(rows),dtype=np.int32)]
        for mask in (np.isin(rows["legal"], [3,5,6,7]), rows["length"]>=350, rows["diff"]!=0):
            self.sets.append(np.flatnonzero(mask).astype(np.int32))

    def epoch(self, method, seed, epoch):
        # A complete epoch is a pure function of this key. A saved cursor indexes it.
        gen = np.random.default_rng([seed, epoch, 120])
        n = len(self.rows)
        counts = [n,0,0,0]
        if method.startswith("I1"):
            counts[1:] = [round(n*f) for f in (.2,.15,.05)]
            counts[0] -= sum(counts[1:])
        chunks = [gen.choice(s,size=c) for s,c in zip(self.sets,counts) if c]
        ids = np.concatenate(chunks)
        gen.shuffle(ids)
        return ids

    def stats(self, ids, name, epoch):
        freq = np.bincount(ids,minlength=len(self.rows))
        episodes = self.offsets[:-1]
        results = []
        for label,index in zip(("all","multi","long","different"),self.sets):
            q = freq[index]
            used = index[q>0]
            results.append(dict(name=name,epoch=epoch,group=label,source=len(index),
                draws=int(q.sum()),unique=len(used),episodes=len(np.unique(np.searchsorted(episodes,used,"right"))),
                available_episodes=len(np.unique(np.searchsorted(episodes,index,"right"))),
                max_repeat=int(q.max()),**{k:int(q[self.rows["act"][index]==a].sum())
                                           for a,k in enumerate(("straight","left","right"))}))
        return results


class Learner:
    def __init__(self, data, seed, batch, precision, restore=None, *, factory=network):
        self.device = data.device
        self.data = data
        self.model = factory(seed).to(self.device)
        self.initial = weights_id(self.model)
        self.mixed = precision=="bf16"
        gpu = self.device=="cuda"
        self.opt = torch.optim.Adam(self.model.parameters(), lr=.0003, fused=gpu, capturable=gpu)
        self.slot = torch.zeros(batch,device=self.device,dtype=torch.int32)
        self.stats = torch.zeros(3,device=self.device)
        if restore is not None:
            self.model.load_state_dict(restore["model"])
            self.opt.load_state_dict(restore["adam"])
            torch.set_rng_state(restore["rng"])
            if gpu:
                torch.cuda.set_rng_state(restore["cuda"])
        if gpu:
            # Warm kernels without changing the starting weights, moments or Adam clock.
            state = deepcopy((self.model.state_dict(), self.opt.state_dict())) if restore else None
            weights = deepcopy(self.model.state_dict())
            for _ in range(4):
                self.step(self.slot)
            self.model.load_state_dict(weights)
            if state:
                self.opt.load_state_dict(state[1])
            else:
                for v in self.opt.state.values():
                    for item in v.values():
                        item.zero_()
            self.stats.zero_()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                self.step(self.slot)

    def step(self, ids):
        x,y = self.data.decode(ids)
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.mixed,cache_enabled=False):
            logits = self.model(x)
            loss = F.cross_entropy(logits,y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.)
        self.opt.step()
        self.stats.add_(torch.stack([loss.detach()*len(y),norm,(logits.argmax(1)==y).sum()]))

    def run(self, ids):
        if self.device=="cuda" and len(ids)==len(self.slot):
            self.slot.copy_(ids)
            self.graph.replay()
        else:
            self.step(ids)

    def snapshot(self):
        return dict(model=self.model.state_dict(),adam=self.opt.state_dict(),rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if self.device=="cuda" else None)


def timed(fn,n,gpu):
    if gpu:
        torch.cuda.synchronize()
    begin = perf_counter()
    for i in range(n):
        fn(i)
    if gpu:
        torch.cuda.synchronize()
    return (perf_counter()-begin)/n


def pilot(p):
    p.stage("pilot",detail="CPU・CUDA / 128・256 独立パイロット")
    guarded(p,1800)
    from .phase120_data import reconstruct, play
    examples = [reconstruct(play("B2", seed)) for seed in range(830000,830004)]
    rows = np.concatenate(examples)
    offsets = np.cumsum([0]+[len(v) for v in examples])
    rec = []
    for device in ("cpu","cuda"):
        gpu = device=="cuda"
        data = Boards(rows,offsets,device)
        for batch in (128,256):
            for precision in (("fp32","bf16") if gpu else ("fp32",)):
                guarded(p)
                p.update(detail=f"{device} {precision} batch {batch}")
                t = Learner(data,PILOT,batch,precision)
                count = 450 if gpu else 15
                ids = np.random.default_rng(PILOT).integers(0,len(rows),size=(count,batch),dtype=np.int32)
                host = torch.from_numpy(ids)
                if gpu:
                    host = host.pin_memory()
                idx = host.to(device)
                for i in range(10):
                    t.run(idx[i])
                decode = timed(lambda i:data.decode(idx[i]),count,gpu)
                transfer = timed(lambda i:t.slot.copy_(host[i],non_blocking=True),count,gpu) if gpu else 0.
                dt = timed(lambda i:t.run(idx[i]),count,gpu)
                assert torch.isfinite(t.stats).all()
                record = dict(device=device,batch=batch,precision=precision,ms=dt*1e3,
                              speed=batch/dt,decode_ms=decode*1e3,index_us=transfer*1e6,**resources(device))
                print(record,flush=True)
                rec.append(record)
                del t
    table("pilot",[{k:r.get(k) for k in rec[-1]} for r in rec])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=["pilot","train","validation","evaluate","recheck","report","media"])
    with Progress(ROOT,"12.0",resume=True) as p, configure("cuda",1):
        for stage in parser.parse_args().stages:
            if stage == "pilot":
                pilot(p)
            elif stage == "train":
                train(p)
            else:
                from . import phase120_eval
                getattr(phase120_eval,stage)(p)

def design():
    d = read(PUBLIC/"design.json")
    if d!=read(ROOT/"design.json") or d["trials"]!=[list(t) for t in TRIALS]:
        raise ValueError("Design identity mismatch")
    return d


@torch.inference_mode()
def predict(model, data, batch=512):
    ids = torch.arange(data.n,device=data.device,dtype=torch.int32)
    scores = [model(data.decode(i)[0]) for i in ids.split(batch)]
    return torch.cat(scores).cpu().numpy()


def training_archive(p, name, epoch, t, meta):
    guarded(p,768)
    p.stage("saving",detail=f"{name} epoch {epoch} 検証付き保存")
    file = ROOT/name/f'cp-{meta["steps"]:09d}.pt'
    save_pt(file,dict(meta=meta,**t.snapshot()))
    for old in sorted(file.parent.glob("cp-*.pt"))[:-2]:
        old.unlink()
    p.update(checkpoint=str(file))
    return file


def train(p):
    d = design()
    batch = d["batch"]
    n, epochs = d["samples_per_epoch"], d["epochs"]
    budget = n*epochs
    total = budget*len(TRIALS)
    p.stage("training",total_transitions=total,total_trials=6,unit="標本",detail="圧縮軌跡を読み込み")
    guarded(p,1800)
    rows, offsets = dataset(TRAIN)
    valid, split = dataset(VALID)
    assert len(rows)==n
    data, val = Boards(rows,offsets,"cuda"), Boards(valid,split,"cuda")
    sampler = Sampling(rows,offsets)
    init = {}
    all_epochs = []
    sampled = []
    for trial,(name,seed) in enumerate(TRIALS):
        work = ROOT/name
        checkpoints = sorted(work.glob("cp-*.pt"))
        saved = load(checkpoints[-1]) if checkpoints else None
        meta = saved["meta"] if saved else dict(design=d,name=name,steps=0,updates=0,history=[],
                                                draws=[],partial=[0.,0.,0.],seconds=0.)
        assert meta["name"]==name and meta["design"]==d
        p.training(name,seed,completed_steps=trial*budget,steps=meta["steps"],budget=budget,
                   done_trials=trial,method=name[:2],updates=meta["updates"],detail="復元" if saved else "新規初期化")
        t = Learner(data, seed, batch, d["precision"], saved)
        assert init.setdefault(seed,t.initial)==t.initial
        meta["initial"] = t.initial
        if not saved:
            save_pt(work/"model-0.pt",dict(model=t.model.state_dict(),step=0,initial=t.initial))
        for epoch in range(meta["steps"]//n+1,epochs+1):
            indices = sampler.epoch(name,seed,epoch)
            ids = torch.from_numpy(indices).cuda()
            epoch_start = (epoch-1)*n
            pos = meta["steps"] - epoch_start
            if not pos:
                meta["draws"].extend(sampler.stats(indices,name,epoch))
            assert pos%batch==0
            last = meta["history"][-1]["accuracy"] if meta["history"] else None
            sums = np.array(meta["partial"])
            t.stats.zero_()
            p.stage("training",detail=f"{name} epoch {epoch}/{epochs}")
            clock = perf_counter()
            for i in range(pos,n,batch):
                t.run(ids[i:i+batch])
                end = min(n,i+batch)
                updates = i//batch+1
                if updates%256 and end<n:
                    continue
                v = t.stats.cpu().numpy()
                if not np.isfinite(v).all():
                    raise FloatingPointError(name)
                sums += v
                t.stats.zero_()
                dt = perf_counter()-clock
                meta["seconds"] += dt
                meta.update(steps=epoch_start+end,updates=ceil(n/batch)*(epoch-1)+updates,partial=sums.tolist())
                speed = meta["steps"]/meta["seconds"]
                txt = f"{name} epoch {epoch}/{epochs} batch {updates}/{ceil(n/batch)} loss {sums[0]/end:.5f} 検証 " + (f"{last:.3%}" if last is not None else "初回待ち")
                p.tick(meta["steps"],meta["updates"])
                p.update(detail=txt,epoch=epoch,batch=updates,loss=sums[0]/end,
                         validation=last,speed=speed,remaining_s=(total-trial*budget-meta["steps"])/speed)
                guarded(p)
                if not updates%4096 and end<n:
                    training_archive(p,name,epoch,t,meta)
                    p.stage("training",detail=txt)
                clock = perf_counter()
            p.stage("evaluation",detail=f"{name} epoch {epoch} 教師検証32局")
            score = predict(t.model,val)
            acc = float(np.mean(score.argmax(1)==valid["act"]))
            assert np.isfinite(score).all()
            record = dict(name=name,seed=seed,epoch=epoch,steps=meta["steps"],updates=meta["updates"],
                          loss=float(sums[0]/n),grad=float(sums[1]/ceil(n/batch)),
                          train_acc=float(sums[2]/n),accuracy=acc,
                          seconds=meta["seconds"],speed=speed,initial=t.initial,**resources("cuda"))
            print(name,epoch,round(acc,6),round(sums[0]/n,6),round(speed),flush=True)
            meta["history"].append(record)
            meta["partial"] = [0.,0.,0.]
            p.update(score=acc,validation=acc)
            guarded(p)
            save_pt(work/f"model-{epoch}.pt",dict(model=t.model.state_dict(),step=meta["steps"],initial=t.initial))
            training_archive(p,name,epoch,t,meta)
        assert meta["steps"]==budget and meta["updates"]==epochs*ceil(n/batch)
        p.update(done_trials=trial+1)
        all_epochs.extend(meta["history"])
        sampled.extend(meta["draws"])
        del t
    table("learning",all_epochs)
    table("sampling",sampled)
    p.stage("trained",detail="学習完了・自律評価と検証は別工程")


if __name__=="__main__":
    main()
