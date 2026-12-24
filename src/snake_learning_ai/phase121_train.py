"""Matched supervised continuations with deterministic, capped DAgger draws."""
import gc
import hashlib
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from .phase121_run import (bc, ev, ROOT, PUBLIC, table, guarded, save, read, LOW, NEW,
                           BATCH, UPDATES, SAMPLES, LABELS, METHODS, checkpoint, model,
                           MODES, roll, Policy, replace_result, compact)
from .phase121_label import annotate, KINDS, OUTCOME

CAP = 8
N = 1024


def partition():
    f = PUBLIC/"partition.json"
    d = read(f if f.exists() else ROOT/"partition.json")
    flat = d["training"]+d["diagnostic"]+d["pilot"]
    assert len(d["training"])==9216 and len(d["diagnostic"])==384 and len(d["pilot"])==64
    assert len(flat)==len(set(flat)) and set(flat).isdisjoint([*bc.TRAIN,*bc.VALID,*range(830000,830004)])
    assert all(0<=s<1000000 for s in flat)
    assert d["new"]==[NEW.start,NEW.stop-1]
    assert not set(NEW).intersection([*bc.FIXED,*bc.DEV,*bc.NEW])
    return d


def spec():
    return dict(base="a9c83ef07c174d472065af92124a8aaa9ae1769f",
        source="Phase12.0 I0 epoch5 full checkpoint, 121980 Adam steps",
        settings=bc.design()["environment"],network="Wide 9, 244931, ordered body, hunger",
        labels="11.3 B2 replan on current history. Only witnessed meal, non-fallback",
        seeds=LABELS,seed_file_sha256=hashlib.sha256((PUBLIC/"partition.json").read_bytes()).hexdigest(),
        workers=3,partitions="consecutive blocks of 1024 in A1,A2,A3,B1,... order; diagnostics 128 per I0",
        batches=UPDATES,batch=BATCH,rounds=3,lr=.0003,clip=10,precision="bf16",evaluation="fp32",
        optimizer="Adam",loss="cross_entropy",methods=list(METHODS),sampling="PCG64 121,seed,round",
        extraction="First loss then collision offsets 0/1/5/10 then early(turn or multiple) 6, multiple 6, uniform 12, fill without replacement. Full current observation identity.",
        mixture="240 common iid + 16 slots. D0 iid. D2 shuffled passes over valid cumulative labels. D1 exact band match, uniform within band. Unfilled slots common iid.",
        band_starts=list(LOW),max_draws_per_row_per_round=CAP,checkpoint_interval=1024,
        final_round=3,main="D2-D0 M0 fixed score, paired means over training seeds",
        modes="12.0 M0 raw; M1 legal; M2 legal static tail then M1 then M0. Stable forward/left/right",
        dev=[1000000,1000049],fixed=[2000000,2000099],independent=[2500000,2500099],
        diagnostics="common pooled initial I0 states, never train; teacher validation 32 episodes",
        standard="pooled M2 step distribution over four methods restricted to shared length bands")


def freeze():
    PUBLIC.mkdir(exist_ok=True,parents=True)
    save(PUBLIC/"partition.json",partition(),lock=True)
    for path in (ROOT,PUBLIC):
        save(path/"design.json",spec(),lock=True)


def collect(p,pool,key,net,seeds,stage,*,root=ROOT,labeler=annotate):
    target = root/"collections"/key
    target.mkdir(parents=True,exist_ok=True)
    file = target/"stats.json"
    if file.exists():
        old = read(file)
        assert old["identity"]==bc.weights_id(net) and read(target/"seeds.json")==seeds
        return old
    save(target/"seeds.json",seeds,lock=True)
    policy = Policy(net)
    p.stage(stage,detail=f"{key} 自己生成 M0",evaluated=0,total_evaluations=len(seeds))
    game_file = target/"roll.json"
    if not game_file.exists():
        rows = []
        start = perf_counter()
        for j in range(0,len(seeds),100):
            rows += roll(policy,seeds[j:j+100],"M0",p,key,measure=False)["rows"]
            p.update(evaluated=len(rows),remaining_s=(perf_counter()-start)*(len(seeds)-len(rows))/len(rows))
        save(game_file,dict(rows=rows,seconds=perf_counter()-start,identity=bc.weights_id(net)))
    played = read(game_file)
    assert played["identity"]==bc.weights_id(net)
    rows = played["rows"]
    assert [r["seed"] for r in rows]==seeds
    del policy
    p.stage(stage,detail=f"{key} B2教師再計画",evaluated=0,total_evaluations=len(rows))
    records,coords,fill = [],[],[]
    start = perf_counter()
    for i,(rr,bb,shortage) in enumerate(pool.map(labeler,rows,chunksize=2),1):
        records.append(rr)
        coords.append(bb)
        fill.append(dict(seed=rows[i-1]["seed"],**shortage))
        if not i%16 or i==len(rows):
            guarded(p)
            elapsed = perf_counter()-start
            p.update(evaluated=i,speed=sum(map(len,records))/elapsed,
                     detail=f"{key} 再計画 {sum(map(len,records))}盤面",remaining_s=elapsed*(len(rows)-i)/i)
    seconds = perf_counter()-start
    save(target/"shortage.json",fill)
    r = np.concatenate(records)
    b = np.concatenate(coords)
    assert len(b)==int(r["length"].sum())
    tmp = target/"temp.npz"
    np.savez_compressed(tmp,rows=r,body=b)
    with np.load(tmp) as archive:
        assert np.array_equal(archive["rows"],r) and np.array_equal(archive["body"],b)
    size = tmp.stat().st_size
    replace_result(tmp,target/"labels.npz")
    valid = r[r["outcome"]==0]
    stats = dict(key=key,identity=played["identity"],episodes=len(rows),steps=sum(t["steps"] for t in rows),
        score=mean(t["food_eaten"] for t in rows),collected=len(r),valid_rows=len(valid),
        agree=int(valid["agree"].sum()),eligible_games=len(np.unique(valid["seed"])),
        rollout_s=played["seconds"],label_s=seconds,bytes=size,
        expanded=int(r["expanded"].sum()),pruned=int(r["pruned"].sum()),
        **{"missing_"+k:sum(t[k] for t in fill) for k in fill[0] if k!="seed"},
        **{k:int((r["outcome"]==i).sum()) for i,k in enumerate(OUTCOME)},
        **{"plan_"+k:int((r["kind"]==i).sum()) for i,k in enumerate(KINDS)})
    save(file,stats)
    print(key,"labels",len(valid),len(r),"seconds",round(seconds,1),"score",stats["score"],flush=True)
    return stats


def extra(keys,root=ROOT):
    """Load only witnessed teacher labels, keeping all decisions on disk for audit."""
    rr,bb = [],[]
    for key in keys:
        with np.load(root/"collections"/key/"labels.npz") as a:
            r = a["rows"]
            keep = r["outcome"]==0
            assert r["ate"][keep].all()
            rr.append(r[keep])
            bb.append(a["body"][np.repeat(keep,r["length"])])
    return np.concatenate(rr),np.concatenate(bb)


def append_boards(original, labels, coords, device="cuda"):
    """Concatenate compact histories. Every position indexes only its own body."""
    dataset = object.__new__(bc.Boards)
    if original is None:
        base = torch.zeros(400,dtype=torch.int32,device=device)
        dataset.index = torch.arange(400,device=device)
        dataset.directions = torch.eye(4,device=device)
        dataset.levels = torch.tensor(ev.LEVELS,device=device)
    else:
        base = original.heads
        for key in ("index","directions","levels"):
            setattr(dataset,key,getattr(original,key))
    dataset.device = device
    dataset.heads = torch.cat([base,torch.as_tensor(coords.astype(np.int32),device=device)])
    end = np.cumsum(labels["length"],dtype=np.int32)+len(base)-1
    meta = np.column_stack([end]+[labels[k] for k in ("length","food","face","hunger","act")])
    dataset.meta = torch.as_tensor(meta,dtype=torch.int32,device=device)
    if original is not None:
        dataset.meta = torch.cat([original.meta,dataset.meta])
    dataset.n = len(dataset.meta)
    return dataset


def draws(lengths,labels,seed,r,updates=UPDATES):
    """Match the length of every D2 slot to the same D1 band, including partial fills."""
    gen = np.random.default_rng([121,seed,r])
    normal = gen.integers(len(lengths),size=(updates,BATCH),dtype=np.int32)
    slots = min(16*updates,len(labels)*CAP)
    chosen = np.concatenate([gen.permutation(len(labels)) for _ in range(CAP)])[:slots]
    dst = np.arange(updates*BATCH).reshape(updates,BATCH)[:,240:].ravel()
    if len(chosen)<len(dst):
        dst = np.sort(gen.choice(dst,size=slots,replace=False))
    d1,d2 = normal.copy(),normal.copy()
    d2.flat[dst] = len(lengths)+chosen
    bands = np.searchsorted(LOW,labels["length"][chosen],side="right")-1
    for i,(lo,hi) in enumerate(zip(LOW,(*LOW[1:],401))):
        wanted = bands==i
        if wanted.any():
            subset = np.flatnonzero((lengths>=lo)&(lengths<hi))
            d1.flat[dst[wanted]] = gen.choice(subset,size=int(wanted.sum()))
    stats = dict(added=slots,unique=len(np.unique(chosen)),episodes=len(np.unique(labels["seed"][chosen])),
                 maximum=int(np.bincount(chosen).max(initial=0)),replaced=16*updates-slots,
                 **{f"band_{k}":int((bands==i).sum()) for i,k in enumerate(LOW)})
    return dict(D0=normal,D1=d1,D2=d2),stats

STATE = ("model","adam","rng","cuda")


def restored(dataset,name,r,state,batch_index):
    if r==1 and not batch_index:
        meta = state["meta"]
        assert meta["design"]==bc.design() and meta["name"]=="I0-"+name[-1]
        assert (meta["steps"],meta["updates"])==(31_226_205,121_980)
        bc.match(state["model"],bc.load(bc.ROOT/meta["name"]/"model-5.pt")["model"])
    else:
        assert (state["name"],state["round"],state["batch"],state["design"])==(
            name,r if batch_index else r-1,batch_index or UPDATES,spec())
    t = bc.Learner(dataset,LABELS[name[-1]],BATCH,"bf16",state)
    bc.match(t.snapshot(),{k:state[k] for k in STATE})
    assert all(int(v["step"])==121980+(r-1)*UPDATES+batch_index for v in t.opt.state.values())
    return t


def pilot(p,pool):
    p.stage("pilot",detail="独立64局、初期I0・履歴再計画・GPU計測")
    seeds = partition()["pilot"]
    guarded(p,2048)
    m = model("I0-A",0)
    result = collect(p,pool,"pilot",m,seeds,"pilot")
    pilot_rows = read(ROOT/"collections/pilot/roll.json")["rows"]
    ref = ev.rollout(ev.BatchPolicy(m),seeds,"M0",p,"FP32照合")
    assert ref==pilot_rows
    labels,bodies = extra(["pilot"])
    rows,limits = bc.dataset(bc.TRAIN)
    data = bc.Boards(rows,limits,"cuda")
    all_data = append_boards(data,labels,bodies)
    draws0,_ = draws(rows["length"],labels,120121,1,updates=512)
    out = dict(result)
    p.stage("pilot",detail="モデル・Adam・乱数照合、速度計測")
    for l in LABELS:
        state = bc.load(checkpoint("I0-"+l,0))
        t = restored(all_data,"D2-"+l,1,state,0)
        if l=="A":
            ids = torch.from_numpy(draws0["D2"]).cuda()
            for i in range(16):
                t.run(ids[i])
            out["update_s"] = bc.timed(lambda i:t.run(ids[i+16]),496,True)
            assert torch.isfinite(t.stats).all()
            out.update(bc.resources("cuda"))
        del t
    for mode in MODES:
        p.stage("pilot",detail="補助条件の計測 "+mode)
        timed = roll(Policy(m),seeds[:16],mode,p,mode)
        out[mode+"_s"] = timed["seconds"]
        out[mode+"_steps"] = timed["steps"]
        out[mode+"_forward"] = timed["forward"]
        for x in timed["rows"]:
            assert x["actions"]==simulate(x)
        print(mode,timed["steps"],round(timed["seconds"],2),flush=True)
    table("pilot",[out])
    print(out,flush=True)
    p.wait("パイロット計測終了","正式評価条件の保存後に開始")


def simulate(row):
    """Check the logged actions against the unmodified simulator."""
    g = ev.SnakeGame(ev.GameConfig(),np.random.default_rng(row["seed"]))
    for c in row["actions"]:
        assert not g.end_reason
        if not g.steps_without_food:
            assert int(g.board.argmax())==row["apples"][len(g.snake)-3]
        g.advance(int(c))
    assert all(row[k]==v for k,v in g.info().items())
    return row["actions"]


def train_round(p,name,r,dataset,idx,done):
    final = checkpoint(name,r)
    if final.exists():
        data = bc.load(final)
        assert data["design"]==spec() and data["batch"]==UPDATES
        return data["record"]
    guarded(p,1000)
    partial = final.with_name(f"resume-{r}.pt")
    state = bc.load(partial if partial.exists() else checkpoint(name,r-1))
    pos = state["batch"] if partial.exists() else 0
    seed = LABELS[name[-1]]
    p.training(name,seed,completed_steps=done,steps=(r-1)*SAMPLES+pos*BATCH,
               budget=3*SAMPLES,updates=(r-1)*UPDATES+pos,method=name[:2],unit="標本",
               detail=f"{name} ラウンド{r} 復元",done_trials=3*list(LABELS).index(name[-1])+(METHODS.index(name[:2]) if r==3 else 0))
    t = restored(dataset,name,r,state,pos)
    return update_batches(p,name,r,idx,final,t,state,pos,spec(),r-1,27,3)


def update_batches(p,name,r,idx,final,t,state,pos,design,elapsed_rounds,total_rounds,last):
    """Run a predetermined draw matrix. Retain the 3072 save for exact replay."""
    partial = final.with_name(f"resume-{r}.pt")
    seed = LABELS[name[-1]]
    digest = hashlib.sha256(idx.tobytes()).hexdigest()
    if pos:
        assert state["indices"]==digest
    before = state["start"] if pos else bc.weights_id(t.model)
    sums = np.array(state["sums"] if pos else [0.,0.,0.])
    elapsed = state["elapsed"] if pos else 0.
    batches = torch.from_numpy(idx).cuda()
    start = perf_counter()
    for i in range(pos,UPDATES):
        t.run(batches[i])
        count = i+1
        if count%256:
            continue
        sums += t.stats.cpu().numpy()
        t.stats.zero_()
        assert np.isfinite(sums).all()
        elapsed += perf_counter()-start
        speed = count*BATCH/elapsed
        loss = float(sums[0]/(count*BATCH))
        text = f"{name} R{r}/{last} batch {count}/{UPDATES} loss {loss:.5f}"
        p.tick(elapsed_rounds*SAMPLES+count*BATCH,elapsed_rounds*UPDATES+count)
        p.update(epoch=r,batch=count,loss=loss,detail=text,speed=speed,
                 remaining_s=(total_rounds*SAMPLES-p.state["transitions"])/speed)
        guarded(p)
        if count%1024==0:
            record = dict(name=name,seed=seed,round=r,updates=count,samples=count*BATCH,
                          start=before,finish=bc.weights_id(t.model),loss=loss,
                          accuracy=float(sums[2]/(count*BATCH)),grad=float(sums[1]/count),
                          seconds=elapsed,speed=speed,**bc.resources("cuda"))
            path = final if count==UPDATES else partial
            p.stage("saving",detail=text+" 完全保存")
            bc.save_pt(path,dict(**t.snapshot(),design=design,batch=count,round=r,name=name,
                                 elapsed=elapsed,start=before,sums=sums.tolist(),record=record,indices=digest))
            p.stage("training",detail=text,checkpoint=str(path))
        start = perf_counter()
    return record


def combined(keys,data,rows,seed,r):
    labels,coords = extra(keys)
    indices,stats = draws(rows["length"],labels,seed,r)
    return append_boards(data,labels,coords),indices,stats


def study(p,pool):
    guarded(p,1800)
    assert read(PUBLIC/"pilot.json")[0]["valid_rows"]>0
    freeze()
    sections = partition()
    p.stage("aggregation",detail="事前固定、教師256局と検証32局を復元",total_transitions=SAMPLES*27,
            total_trials=9,unit="標本")
    rows,offsets = bc.dataset(bc.TRAIN)
    data = bc.Boards(rows,offsets,"cuda")
    valid,starts = bc.dataset(bc.VALID)
    validation = bc.Boards(valid,starts,"cuda")
    log,collection,samples,development,accuracy = [],[],[],[],[]
    for j,(l,seed) in enumerate(LABELS.items()):
        group = "diagnostic-"+l
        p.update(seed=seed,trial="I0-"+l)
        collection.append(collect(p,pool,group,model("I0-"+l,0),
                                  sections["diagnostic"][128*j:128*j+128],"evaluation"))
        keys = []
        for r in (1,2,3):
            key = f"D2-{l}-{r}"
            base = N*(3*j+r-1)
            p.update(trial="D2-"+l,method="D2",epoch=r,trial_steps=(r-1)*SAMPLES,trial_total=3*SAMPLES)
            stat = collect(p,pool,key,model("D2-"+l,r-1),sections["training"][base:base+N],"aggregation")
            collection.append(stat)
            keys.append(key)
            guarded(p)
            mixed,indices,sampling = combined(keys,data,rows,seed,r)
            samples.append(dict(name="D2-"+l,round=r,**sampling))
            for k,m in enumerate(METHODS):
                name = m+"-"+l
                # Three trials advance one round each. Exclude the active trial
                # from the absolute offset and keep the per-trial cursor separate.
                done = (j*9+2*(r-1)+k)*SAMPLES
                record = train_round(p,name,r,mixed if m=="D2" else data,indices[m],done)
                p.stage("evaluation",detail=f"{name} R{r} 教師検証",evaluated=0,total_evaluations=82,
                        done_trials=3*j+(k+1 if r==3 else 0))
                guarded(p)
                m0 = model(name,r)
                scores = bc.predict(m0,validation)
                assert np.isfinite(scores).all()
                agree,_ = ev.agreement(name,r,valid,starts,scores.argmax(1))
                accuracy.extend(agree)
                p.update(evaluated=32,validation=agree[0]["accuracy"])
                dest = ROOT/"dev"/f"{name}-{r}.json"
                if not dest.exists():
                    save(dest,roll(Policy(m0),bc.DEV,"M0",p,f"{name} R{r} 開発",measure=False))
                episodes = read(dest)["rows"]
                assert [x["seed"] for x in episodes]==list(bc.DEV)
                development.extend(dict(name=name,round=r,**compact(x)) for x in episodes)
                avg = mean(x["food_eaten"] for x in episodes)
                p.update(evaluated=82,score=avg)
                log.append(dict(**record,teacher=agree[0]["accuracy"],macro=agree[0]["macro_f1"],dev=avg))
                print(name,r,"acc",round(log[-1]["teacher"],5),"dev",avg,"s",round(record["seconds"],1),flush=True)
                del m0
            if r==1:
                assert len({x["start"] for x in log[-3:]})==1
            for file,values in (("learning",log),("collection",collection),("draws",samples),
                                ("development",development),("teacher",accuracy)):
                table(file,values)
            del indices,mixed
            gc.collect()
    assert sum(t["updates"] for t in log)==110592
    p.stage("trained",done_trials=9,transitions=27*SAMPLES,trial_steps=3*SAMPLES,
            detail="学習9試行完了・自律評価と照合へ")
