"""Receptive-field study. Label archives are read-only inputs, never rollout targets."""
import csv
import gc
import hashlib
from functools import partial
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import phase121_train as train, phase122_run as old
from .phase121_run import bc,ev,Policy,roll,compact,read,save,guarded,replace_result,write_table
from .phase122_events import BANDS,FOCUS
from .phase123_data import (ROOT,PUBLIC,METHODS,LABELS,TRAIN,EXTRA,BATCH,UPDATES,
                            PER_TRIAL,NEW,PROBE,assemble,repeats,source,windows,plan,sha)
from .phase123_model import network,support,DILATIONS

TRIALS = [(m+"-"+l,s) for l,s in LABELS.items() for m in METHODS]
PILOT = 123901


def table(key,rows):
    PUBLIC.mkdir(exist_ok=True,parents=True)
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def model(name,block):
    state = bc.load(ROOT/name/f"stage-{block}.pt")
    assert state["name"]==name and state["block"]==block and state["design"]==design()
    m = network(name[:2],LABELS[name[-1]],state["impl"])
    m.load_state_dict(state["model"])
    assert bc.weights_id(m)==state["history"][-1]["finish"]
    return m.eval().cuda()


def previous(p):
    p.stage("aggregation",detail="独立診断11,346件・教師一致と退路の分離",total_evaluations=9,evaluated=0)
    with (old.PUBLIC/"diagnostic.csv").open(encoding="utf8") as f:
        baseline = {(x["name"],x["group"]):x for x in csv.DictReader(f)
                    if x["source"]=="D2" and x["round"] in ("3","6")}
    labels,body = train.extra(["diagnostic-"+l for l in "ABC"],old.ROOT)
    assert len(labels)==11346
    valid = labels["tails"]!=0
    avoid = valid & ((labels["tails"] & (1<<labels["student"]))==0) & ((labels["legal"] & (1<<labels["student"]))!=0)
    assert avoid.sum()==514
    parts = {"all":np.ones(len(labels),bool),"avoidable_loss":avoid}
    for k in (3,40,50,60):
        parts[str(k)] = (labels["length"]>=k)&(labels["length"]<(10 if k==3 else k+10))
    boards = train.append_boards(None,labels,body)
    out = []
    for m in ("D2","D3","D4"):
        for l in "ABC":
            guarded(p)
            name = m+"-"+l
            pred = bc.predict(old.model(name,3 if m=="D2" else 6),boards).argmax(1)
            match = pred==labels["act"]
            kept = (labels["tails"] & (1<<pred))!=0
            for k,mask in parts.items():
                row = baseline[name,k]
                n = int(mask.sum())
                assert n==int(row["n"]) and match[mask].mean()==float(row["accuracy"])
                out.append(dict(name=name,group=k,n=n,agree=int(match[mask].sum()),
                                possible=int(valid[mask].sum()),kept=int(kept[mask].sum()),
                                other_kept=int((~match & kept & mask).sum())))
            p.update(evaluated=len(out)//len(parts))
    table("prior",out)
    for k in parts:
        print(k,[round(100*mean(x["agree"]/x["n"] for x in out if x["name"].startswith(m) and x["group"]==k),2)
                 for m in ("D2","D3","D4")],flush=True)


def audit(p,pool):
    guarded(p,1200)
    previous(p)
    p.stage("aggregation",detail="採用済み収集差分と実投入の照合",evaluated=0,total_evaluations=18)
    layers,fields = [],[]
    for m in METHODS:
        a,b,_ = support(m)
        layers.extend(a)
        fields.extend(b)
    table("layers",layers)
    table("fields",fields)
    original,offsets = bc.dataset(bc.TRAIN)
    assert len(original)==TRAIN
    sampler = bc.Sampling(original,offsets)
    assert np.array_equal(plan(1729,1,0),sampler.epoch("I0-A",1729,1))
    del sampler
    stats,distribution,exposure = [],[],[]
    ids = set()
    manifests = {x["key"]:x for x in read(old.PUBLIC/"labels_verified.json")}
    for l in "ABC":
        history = []
        for r in range(1,7):
            path = source(l,r)
            name = path.name
            guarded(p)
            p.update(detail=f"{name} 喪失関連枠と自然抽出の復元")
            h = sha(path/"labels.npz")
            assert h==manifests[name]["sha256"]
            seeds = read(path/"seeds.json")
            assert len(set(seeds))==1024 and not ids.intersection(seeds)
            ids.update(seeds)
            with np.load(path/"labels.npz") as f:
                rows = f["rows"]
                valid = rows[rows["outcome"]==0]
            assert set(valid["seed"])<=set(seeds)
            history.append(valid)
            stats.append(dict(key=name,sha256=h,n=len(rows),accepted=len(valid),games=len(seeds),
                              **{f"action_{i}":int((valid["act"]==i).sum()) for i in range(3)}))
            for lo,hi in zip(BANDS,(*BANDS[1:],401)):
                distribution.append(dict(key=name,band=lo,n=int(((valid["length"]>=lo)&(valid["length"]<hi)).sum())))
            if r>=4:
                all_rows = np.concatenate(history)
                idx,_ = train.draws(original["length"],all_rows,LABELS[l],r)
                cp = bc.load(old.checkpoint("D4-"+l,r))
                assert digest(idx["D2"])==cp["indices"]
                subset = all_rows[idx["D2"][:,240:].ravel()-TRAIN]
                if r==4:
                    events = {}
                    for j in range(1,4):
                        events.update({s:(a,b) for s,a,b in pool.map(windows,read(source(l,j)/"roll.json")["rows"],chunksize=8)})
                        guarded(p)
                events.update({s:(a,b) for s,a,b in pool.map(windows,read(path/"roll.json")["rows"],chunksize=8)})
                near = np.array([x["step"] in events[x["seed"]][0] for x in subset])
                high = np.array([x["step"] in events[x["seed"]][1] for x in subset])
                focus = subset["group"]==FOCUS
                assert (high|~focus).all()
                for k,mask in (("replacement",focus),("other",~focus),("ordinary",subset["group"]==4)):
                    x = subset[mask]
                    exposure.append(dict(trial=l,round=r,group=k,n=len(x),samples=EXTRA*BATCH,
                        loss_window=int((mask&near).sum()),eligible_window=int((mask&high).sum()),
                        **{f"band_{lo}":int(((x["length"]>=lo)&(x["length"]<hi)).sum())
                           for lo,hi in zip(BANDS,(*BANDS[1:],401))}))
            p.update(evaluated=len(stats))
    assert sum(x["n"] for x in exposure if x["group"]=="replacement")==11740
    assert ids==set(train.partition()["training"]+old.partition()["training"])
    table("sources",stats)
    table("lengths",distribution)
    table("exposure",exposure)
    pool.shutdown()
    del history,ids,idx,events
    guarded(p,1450)
    rows,b = assemble()
    assert len(rows)==547176
    assert len(np.unique(np.column_stack([rows["seed"],rows["step"]]),axis=0))==len(rows)
    counts = repeats(rows,b,original,offsets)
    counts.update(rows_sha=digest(rows),body_sha=digest(b),original_sha=digest(original))
    table("duplicates",[counts])
    print(counts,flush=True)


def corpus(p):
    guarded(p,1500)
    original,offsets = bc.dataset(bc.TRAIN)
    rows,body = assemble()
    hashes = read(PUBLIC/"duplicates.json")[0]
    assert (digest(rows),digest(body),digest(original))==tuple(hashes[k] for k in ("rows_sha","body_sha","original_sha"))
    data = train.append_boards(bc.Boards(original,offsets,"cuda"),rows,body)
    return data,len(rows)


def forward_backward(net,x):
    inp = x.detach().clone().requires_grad_(True)
    y = net(inp)
    grads = torch.autograd.grad(y.square().sum(),(inp,*net.parameters()))
    return y.detach(),[t.detach() for t in grads]


def benchmark(p,m,impl,data,idx):
    guarded(p)
    build = partial(network,m,implementation=impl)
    net = build(PILOT).cuda()
    ref = (bc.network(PILOT) if m=="N0" else network(m,PILOT)).cuda()
    bc.match(net.state_dict(),ref.state_dict())
    x = data.decode(idx[0][:16])[0]
    y,grads = forward_backward(net,x)
    z,base = forward_backward(ref,x)
    assert y.shape==(16,3)
    assert torch.isfinite(y).all() and all(g.isfinite().all() and g.abs().max()>0 for g in grads)
    delta = max(float((a-b).abs().max()) for a,b in zip(grads,base,strict=True))
    if impl=="parity":
        bc.match(grads,base)
        bc.match(y,z)
    else:
        for a,b in zip(grads,base,strict=True):
            torch.testing.assert_close(a,b,rtol=1e-3,atol=1e-5)
    with torch.inference_mode():
        single = torch.cat([net(t[None]) for t in x])
        torch.testing.assert_close(y,single,rtol=1e-4,atol=2e-6)
        assert torch.equal(y.argmax(1),single.argmax(1))
        latency = [bc.timed(lambda _:net(x[:k]),256,True)*1e6 for k in (1,16)]
    learner = bc.Learner(data,PILOT,BATCH,"bf16",factory=build)
    for batch in idx[:64]:
        learner.run(batch)
    dest = ROOT/"pilot"/f"{m}-{impl}.pt"
    bc.save_pt(dest,learner.snapshot())
    dt = bc.timed(lambda i:learner.run(idx[i+64]),512,True)
    assert torch.isfinite(learner.stats).all()
    replay = bc.Learner(data,PILOT,BATCH,"bf16",bc.load(dest),factory=build)
    for x in idx[64:]:
        replay.run(x)
    bc.match(learner.snapshot(),replay.snapshot())
    return dict(method=m,impl=impl,initial=learner.initial,sample_sha=digest(idx.cpu().numpy()),
        output_error=float((y-z).abs().max()),gradient_error=delta,single_error=float((y-single).abs().max()),
        us_single=latency[0],us_batch16=latency[1],ms_update=dt*1000,samples_s=BATCH/dt,
        restore=True,**bc.resources("cuda"))


def pilot(p,pool):
    p.stage("pilot",detail="RTX 3050 勾配・バッチ・復元・速度",evaluated=0,total_evaluations=6)
    data,n = corpus(p)
    idx = torch.from_numpy(plan(PILOT,6,n)[:576*BATCH].reshape(-1,BATCH)).cuda()
    timing = []
    for m in METHODS:
        for impl in ("native","parity" if m=="N0" else "residue"):
            p.update(detail=f"独立pilot {m} {impl}")
            entry = benchmark(p,m,impl,data,idx)
            print(entry,flush=True)
            timing.append(entry)
            p.update(evaluated=len(timing),speed=entry["samples_s"])
            table("pilot",timing)
            gc.collect()
    assert len(set(r["initial"] for r in timing))==len(set(r["sample_sha"] for r in timing))==1
    p.wait("パイロット完了","設定・所要時間の確認後に正式実行")

def design():
    return read(PUBLIC/"design.json")


def freeze():
    seed_scan = read(ROOT/"seed_check.json")
    # Three numeric matches in old AS training logs are transition counters.
    assert all(line.strip().startswith('"transition":') for _,line in seed_scan["hits"])
    splits = [set(a) for a in (bc.TRAIN,bc.VALID,bc.DEV,bc.FIXED,bc.NEW,old.NEW,old.prev.NEW,NEW,PROBE)]
    assert sum(map(len,splits))==len(set.union(*splits))
    times = read(PUBLIC/"pilot.json")
    implementations = {"N0":"parity"}
    for m in METHODS[1:]:
        implementations[m] = min((v for v in times if v["method"]==m),key=lambda x:x["ms_update"])["impl"]
    spec = dict(base="30003923738df97f8269b95a6824d1029614bcc3",environment="SnakeGrid-v0 20x20 L3 H400 R0",
        arch="Wide CNN 9->32->32->32->64->1600->128->3 ReLU",dilation=DILATIONS,implementation=implementations,
        optimizer="Adam",lr=.0003,clip=10,loss="cross_entropy",precision="bf16 CUDA, fp32 inference",
        seeds=LABELS,trials=[name for name,_ in TRIALS],batch=256,blocks=8,stage1_epochs=5,
        stage1_samples=TRAIN,stage1_updates=5*UPDATES,stage2_rounds=3,stage2_updates=3*EXTRA,
        samples=PER_TRIAL,checkpoint_interval=4096,stage2_checkpoint_interval=1024,
        corpus=read(PUBLIC/"duplicates.json")[0],sources_sha=sha(PUBLIC/"sources.json"),
        duplicates="one per source episode/step, retain observation multiplicity and all valid conflicting labels",
        sampling="Phase 12.0 I0; then PCG64 [121,seed,r] 240 iid + 16 offline rows from one permutation per round",
        dev=list(bc.DEV),fixed=list(bc.FIXED),independent=list(NEW),diagnostic=list(PROBE),
        history_scanned=seed_scan["files"],counter_hits=seed_scan["hits"],
        modes="Phase 12.2 M0 raw, M1 legal, M2 static tail then legal; forward left right",
        primary="stage 2 fixed M0: N1-N0 and N2-N0. Secondary N2-N1. Enumerate all 5^5 paired resamples",
        standard="pooled within split,stage,mode. 12.2 loss and censoring. Common supported bands",
        diagnostics="12.2 D2 validation, 10 heldout B2 trajectories every 20 steps, synthetic matched remote pairs",
        sensitivity="fixed first 256 D2 validation inputs, gradient of top vs runner-up margin, Chebyshev near <=4 far >=10")
    for path in (ROOT,PUBLIC):
        save(path/"design.json",spec,lock=True)
    return spec


def completed(block):
    return (min(5,block)*TRAIN+max(0,block-5)*EXTRA*BATCH,
            min(5,block)*UPDATES+max(0,block-5)*EXTRA)


def restore(data,name,state):
    d = design()
    impl = d["implementation"][name[:2]]
    if state:
        assert state["design"]==d and state["name"]==name and state["impl"]==impl
    learner = bc.Learner(data,LABELS[name[-1]],BATCH,"bf16",state,
                          factory=partial(network,name[:2],implementation=impl))
    if state:
        bc.match(learner.snapshot(),{k:state[k] for k in train.STATE})
        assert all(int(v["step"])==state["updates"] for v in learner.opt.state.values())
        assert learner.initial==state["initial"]
    return learner


def study(p,pool):
    d = freeze()
    assert completed(8)==(PER_TRIAL,134268)
    p.stage("training",total_transitions=PER_TRIAL*15,total_trials=15,unit="標本",detail="固定教師データを復元")
    data,n = corpus(p)
    histories,draws = [],{}
    for k,(name,seed) in enumerate(TRIALS):
        guarded(p)
        folder = ROOT/name
        part = folder/"resume.pt"
        finals = sorted(folder.glob("stage-*.pt"))
        latest = finals[-1] if finals else None
        if part.exists() and (latest is None or latest.stat().st_mtime_ns<part.stat().st_mtime_ns):
            latest = part
        state = bc.load(latest) if latest else None
        t = restore(data,name,state)
        start = len(state["history"]) if state else 0
        history = state["history"] if state else []
        elapsed = state["elapsed"] if state else 0.
        pos = state["pos"] if state else 0
        sums = np.array(state["sums"]) if state else np.zeros(3)
        p.training(name,seed,completed_steps=k*PER_TRIAL,steps=completed(start)[0]+pos,
                   budget=PER_TRIAL,updates=completed(start)[1]+pos//BATCH,method=name[:2],done_trials=k,
                   detail=f"{name} 復元" if state else f"{name} 新規初期化")
        for block in range(start+1,9):
            title = f"{name} "+(f"epoch {block}/5" if block<=5 else f"追加R{block-5}/3")
            ids = plan(seed,block,n)
            key = digest(ids)
            if pos:
                assert state["draws"]==key and pos%BATCH==0 and state["block"]==block
            batches = (len(ids)+BATCH-1)//BATCH
            base,old_updates = completed(block-1)
            batch_ids = torch.from_numpy(ids).cuda()
            t.stats.zero_()
            clock = perf_counter()
            for i in range(pos,len(ids),BATCH):
                t.run(batch_ids[i:i+BATCH])
                end = min(i+BATCH,len(ids))
                updates = i//BATCH+1
                if updates%256 and end<len(ids):
                    continue
                sums += t.stats.cpu().numpy()
                t.stats.zero_()
                assert np.isfinite(sums).all()
                elapsed += perf_counter()-clock
                steps = base+end
                speed = steps/elapsed
                loss = float(sums[0]/end)
                p.tick(steps,old_updates+updates)
                msg = f"{title}  {updates}/{batches}  loss {loss:.5f}"
                p.update(detail=msg,epoch=block,batch=updates,loss=loss,speed=speed,
                         remaining_s=((15-k)*PER_TRIAL-steps)/speed)
                guarded(p)
                if end==len(ids) or updates%(4096 if block<=5 else 1024)==0:
                    final = end==len(ids)
                    dest = folder/f"stage-{block}.pt" if final else part
                    p.stage("saving",detail=msg+" 保存・検証")
                    if final:
                        history.append(dict(name=name,seed=seed,block=block,steps=steps,updates=old_updates+updates,
                            loss=loss,accuracy=float(sums[2]/end),grad=float(sums[1]/updates),initial=t.initial,
                            finish=bc.weights_id(t.model),draws=key,elapsed=elapsed,speed=speed,**bc.resources("cuda")))
                    bc.save_pt(dest,dict(**t.snapshot(),name=name,design=d,history=history,block=block,
                        impl=d["implementation"][name[:2]],draws=key,pos=0 if final else end,initial=t.initial,
                        elapsed=elapsed,updates=old_updates+updates,sums=[0.,0.,0.] if final else sums.tolist()))
                    p.stage("training",detail=msg,checkpoint=str(dest),remaining_s=((15-k)*PER_TRIAL-steps)/speed)
                clock = perf_counter()
            print(title,round(elapsed,1),round(speed),round(loss,6),flush=True)
            sums = np.zeros(3)
            pos = 0
        del t
        gc.collect()
        assert len(history)==8 and history[-1]["updates"]==134268
        for h in history:
            identity = h["initial"],h["draws"]
            assert draws.setdefault((seed,h["block"]),identity)==identity
        histories.extend(history)
        table("learning",histories)
        p.update(done_trials=k+1)
    assert len(histories)==120 and len(draws)==40
    p.stage("trained",transitions=15*PER_TRIAL,trial_steps=PER_TRIAL,done_trials=15,
            detail="15試行完了・復元検証と評価へ")


def verify(p,pool):
    p.stage("test",detail="全試行 最終1,024更新の照合",evaluated=0,total_evaluations=15)
    data,n = corpus(p)
    results = []
    for name,seed in TRIALS:
        guarded(p)
        p.update(detail=name+" Adam・抽出列・乱数の再計算")
        prior = bc.load(ROOT/name/"resume.pt")
        end = bc.load(ROOT/name/"stage-8.pt")
        t = restore(data,name,prior)
        ids = plan(seed,8,n)
        assert prior["pos"]==3072*BATCH and prior["draws"]==digest(ids)==end["draws"]
        for batch in torch.from_numpy(ids[prior["pos"]:]).cuda().split(BATCH):
            t.run(batch)
        bc.match(t.snapshot(),{k:end[k] for k in train.STATE})
        assert int(t.opt.state_dict()["state"][0]["step"])==134268
        results.append(dict(name=name,replayed=1024,exact=True,digest=bc.weights_id(t.model)))
        p.update(evaluated=len(results))
        del t
    table("verified",results)


def jobs():
    for stage,split,modes in ((5,"fixed",("M0",)),(8,"fixed",ev.MODES),(8,"new",("M0",))):
        for name,_ in TRIALS:
            for mode in modes:
                yield stage,split,name,mode


def path(block,split,name,mode):
    return ROOT/"games"/f"{block}-{split}-{name}-{mode}.json"


def evaluate(p,pool):
    execute(p,False)


def recheck(p,pool):
    execute(p,True)


def execute(p,reload):
    assert design()==read(ROOT/"design.json")
    label = "モデル再読込後の全件照合" if reload else "正式評価"
    p.stage("evaluation",detail=label,evaluated=0,total_evaluations=7500)
    logs = []
    cost = dict(M0=3,M1=4,M2=75)
    work = list(jobs())
    for i,(block,split,name,mode) in enumerate(work):
        target = path(block,split,name,mode)
        tag = f"{label} 第{1 if block==5 else 2}段階 {split} {name} {mode}"
        guarded(p)
        p.update(trial=name,seed=LABELS[name[-1]],method=name[:2],detail=tag,
                 remaining_s=sum(cost[j[-1]] for j in work[i:]))
        seeds = bc.FIXED if split=="fixed" else NEW
        if reload or not target.exists():
            agent = Policy(model(name,block))
            result = roll(agent,seeds,mode,p,tag)
            del agent
            gc.collect()
            if reload:
                assert result["rows"]==read(target)["rows"],tag
            else:
                save(target,result)
        else:
            result = read(target)
        assert [x["seed"] for x in result["rows"]]==list(seeds)
        score = mean(x["food_eaten"] for x in result["rows"])
        cost[mode] = result["seconds"]
        logs.append(dict(block=block,split=split,name=name,mode=mode,score=score,episodes=100,
                    steps=result["steps"],seconds=result["seconds"],forward=result["forward"]))
        p.update(evaluated=len(logs)*100,score=score)
        print(block,split,name,mode,score,round(result["seconds"],2),flush=True)
    table("recheck" if reload else "timing",logs)
