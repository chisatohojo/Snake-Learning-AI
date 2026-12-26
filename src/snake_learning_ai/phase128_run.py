"""L1 continuation: fixed replay, ordinary and mixed-decision DAgger."""
from functools import partial
from time import perf_counter
from statistics import mean
import gc
import psutil
import numpy as np
import torch

from . import phase126_run as old
from .phase125_run import (bc,ev,train,Policy,save,read,guarded,LABELS,digest,
                           replace_result,write_table,sha,network,corpus,
                           TRAIN,UPDATES,BATCH,FIXED,SIZE)
from .phase127_run import roll,replace_suffix,inference_time
from . import phase127_run as prior
from .phase128 import ROOT,PUBLIC,NEW
from .phase128_data import ALL,TRIALS,BANDS,rows,table,collect,archive,load_flags
from .phase128_mix import sample,materialize
from .phase128_seed import partition

START = 146556


def cp(name,r):
    if not r or name.startswith(("K2","U0")):
        return old.cp("L1-"+name[-1],0 if name.startswith("K2") else 3)
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if not r or name.startswith(("K2","U0")):
        return old.model("L1-"+name[-1],0 if name.startswith("K2") else 3)
    state = bc.load(cp(name,r))
    assert state["name"]==name and state["round"]==r and state["design"]==rows("design")
    m = network("K2",LABELS[name[-1]])
    m.load_state_dict(state["model"])
    assert bc.weights_id(m)==state["record"]["finish"]
    return m.eval().cuda()


def restore(data,name,r,state,pos):
    if not pos and r==1:
        assert state["name"]=="L1-"+name[-1] and state["round"]==3 and state["batch"]==UPDATES
        assert state["design"]==old.rows("design") and state["record"]["adam"]==START
    else:
        assert state["design"]==rows("design") and state["name"]==name
        assert state["round"]==(r if pos else r-1) and state["batch"]==(pos or UPDATES)
    t = bc.Learner(data,LABELS[name[-1]],256,"bf16",state,factory=partial(network,"K2"))
    bc.match(t.snapshot(),{k:state[k] for k in train.STATE})
    assert all(int(w["step"])==START+(r-1)*UPDATES+pos for w in t.opt.state.values())
    return t


def audit(p):
    p.stage("test",detail="L1 R3 完全復元・T0一致",evaluated=0,total_evaluations=500)
    ids = partition()
    assert set(ids["train"]+ids["pilot"]+ids["diagnostic"]).isdisjoint(
        old.old.partition()["train"]+list(bc.TRAIN)+list(bc.VALID))
    assert all(set(NEW).isdisjoint(s) for s in (old.NEW,prior.NEW,old.old.NEW,bc.DEV,bc.FIXED))
    records = []
    for method,valid,mixed,diff in zip(prior.ALL,[0,88980,76425,75172],[0,414,950,650],[134312,115179,130475,144821]):
        q = [x for x in prior.rows("collections") if x["key"].startswith(method)]
        counts = [x for x in prior.rows("frequency") if x["name"].startswith(method)]
        accepted = both = 0
        for x in q:
            folder = prior.ROOT/"collections"/x["key"]
            old.old.validate_archive(folder,x)
            with np.load(folder/"labels.npz") as data:
                y = data["rows"]
                keep = y["outcome"]==0
                accepted += int(keep.sum())
                both += int((keep&(y["tails"]!=0)&(y["tails"]!=y["legal"])).sum())
        assert accepted==valid and both==mixed
        assert sum(x["disagree"] for x in counts)==diff
        records.append(dict(method=method,expansion_queries=sum(x["queries"] for x in q),
                       valid=valid,mixed=mixed,draws=sum(x["n"] for x in counts),disagreements=diff))
    table("baseline_mix",records)
    snapshots = []
    base,n = corpus(p)
    assert n==FIXED
    for i,l in enumerate(LABELS):
        name = "U0-"+l
        guarded(p)
        assert cp(name,0)==prior.cp("T0-"+l,3)
        state = bc.load(cp(name,0))
        old_data,idx,_ = old.mix(base,"L1-"+l,3)
        assert digest(idx)==state["indices"]
        t = restore(old_data,name,1,state,0)
        assert sum(x.numel() for x in t.model.parameters())==272675
        ref = next(x for x in prior.rows("forgetting") if x["name"]=="T0-"+l and x["round"]==3)
        assert bc.weights_id(t.model)==state["record"]["finish"]==ref["model"]
        games = roll(Policy(t.model.eval()),bc.FIXED,"M0",p,name)["rows"]
        saved = read(path("fixed",name,"M0"))["rows"]
        assert len(games)==100
        for left,right in zip(games,saved,strict=True):
            assert all(left[k]==right[k] for k in ("seed","actions","apples","end_reason","losses","food_eaten"))
        snapshots.append(dict(name=name,model=ref["model"],checkpoint=sha(cp(name,0)),adam=START,
                         indices=digest(idx),exact=True,score=mean(g["food_eaten"] for g in games)))
        p.update(evaluated=100*(i+1),score=snapshots[-1]["score"])
        del t,old_data
    assert round(mean(x["score"] for x in snapshots),3)==54.176
    table("baseline",snapshots)
    for rec in prior.rows("samples"):
        key = rec["source"]+".npy"
        data = np.load(prior.ROOT/key)
        assert digest(data)==rec["ids"]
        np.save(ROOT/key,data)
    table("samples",prior.rows("samples"))


def pilot(p):
    p.stage("pilot",detail="L1-A 独立1,024局・混在投入量照合")
    root = ROOT/"pilot"
    seeds = partition()["pilot"]
    net = model("U0-A",0)
    metrics = []
    for m in ("U2","U3"):
        metrics.append(collect(p,m+"-A-1",net,seeds,root=root,stage="pilot"))
    table("pilot_labels",metrics)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    p.stage("pilot",detail="反復上限と実効投入量",evaluated=0,total_evaluations=1024)
    keys = bc.dataset(bc.TRAIN)[0]["key"].copy()
    records = []
    for method in ("U2","U3"):
        name = method+"-A"
        for quota in ([0] if method=="U2" else [2,3,4]):
            idx,y,b,_,info,dist,_ = sample(name,1,keys,quota,root)
            records.append(dict(quota=quota,**info[-1]))
    table("pilot_mix",records)
    del keys
    base,n = corpus(p)
    assert n==FIXED
    data = replace_suffix(base,y,b)
    state = bc.load(cp(name,0))
    t = restore(data,name,1,state,0)
    table("batches",[inference_time(t.model,data,k) for k in (256,512,1024)])
    ids = torch.from_numpy(idx).cuda()
    for x in ids[:256]:
        t.run(x)
    guarded(p)
    target = root/"pilot.pt"
    bc.save_pt(target,t.snapshot())
    other = bc.Learner(data,1729,BATCH,"bf16",bc.load(target),factory=partial(network,"K2"))
    begin = perf_counter()
    for x in ids[256:1024]:
        t.run(x)
    torch.cuda.synchronize()
    duration = perf_counter()-begin
    for x in ids[256:1024]:
        other.run(x)
    bc.match(t.snapshot(),other.snapshot())
    assert torch.isfinite(t.stats).all()
    table("pilot",[dict(steps=1024,seconds=duration,update_ms=1000*duration/768,
                        loss=float(t.stats[0]/(1024*BATCH)),**bc.resources("cuda"))])
    p.update(evaluated=1024,detail="パイロットの復元検証完了")


def update_batches(p,name,r,idx,final,t,state,pos,design,elapsed_rounds,total_rounds,last):
    """Run a predetermined draw matrix. Retain the 3072 save for exact replay."""
    partial = final.with_name(f"resume-{r}.pt")
    import hashlib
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
        p.tick(elapsed_rounds*SIZE+count*BATCH,(p.state["done_trials"]*3+elapsed_rounds)*UPDATES+count)
        p.update(epoch=r,batch=count,loss=loss,detail=text,speed=speed,
                 remaining_s=(total_rounds*SIZE-p.state["transitions"])/speed)
        # The serialized learner is 3.3 MiB. Keep 768 MiB total margin
        # above 4 GiB at saves, check the live floor also between saves.
        guarded(p,512 if count%1024==0 else 0)
        if count%1024==0:
            record = dict(name=name,seed=seed,round=r,updates=count,samples=count*BATCH,
                          adam=START+elapsed_rounds*UPDATES+count,start=before,finish=bc.weights_id(t.model),loss=loss,
                          accuracy=float(sums[2]/(count*BATCH)),grad=float(sums[1]/count),
                          seconds=elapsed,speed=speed,**bc.resources("cuda"))
            path = final if count==UPDATES else partial
            p.stage("saving",detail=text+" 完全保存")
            bc.save_pt(path,dict(**t.snapshot(),design=design,batch=count,round=r,name=name,
                                 elapsed=elapsed,start=before,sums=sums.tolist(),record=record,indices=digest))
            p.stage("training",detail=text,checkpoint=str(path))
        start = perf_counter()
    return record


def learn(p,name,r,data,idx,j,design):
    end = cp(name,r)
    if end.exists():
        state = bc.load(end)
        assert state["design"]==design and state["indices"]==digest(idx)
        return state["record"]
    gc.collect()
    torch.cuda.empty_cache()
    guarded(p,0)
    resume = end.with_name(f"resume-{r}.pt")
    start = bc.load(resume if resume.exists() else cp(name,r-1))
    pos = start["batch"] if resume.exists() else 0
    p.training(name,LABELS[name[-1]],completed_steps=j*3*SIZE,steps=(r-1)*SIZE+pos*BATCH,
               budget=3*SIZE,updates=(3*j+r-1)*UPDATES+pos,method=name[:2],unit="標本",done_trials=j,
               epoch=r,batch=pos,detail=f"{name} R{r} Adam復元")
    t = restore(data,name,r,start,pos)
    report = update_batches(p,name,r,idx,end,t,start,pos,design,r-1,45,3)
    assert all(int(w["step"])==report["adam"] for w in t.opt.state.values())
    return report


def freeze():
    part = partition()
    batch = max(rows("batches"),key=lambda x:x["per_second"])["batch"]
    pilot = rows("pilot_mix")
    # Target a 1.75-fold increase, with integer batch-equivalent budgets.
    eligible = [x for x in pilot[1:] if x["max_row"]<=8]
    selected = min(eligible,key=lambda x:abs(x["mixed_rate"]-1.75*pilot[0]["mixed_rate"]))
    assert selected["mixed_rate"]>pilot[0]["mixed_rate"]
    d = dict(base="6b95a181375e238b85fd98a78d51804cecd5f71b",initial=rows("baseline"),
        parent=sha(old.PUBLIC/"design.json"),architecture="K2 272675 bf16 train fp32 eval",
        adam_start=START,adam_end=158844,lr=.0003,clip=10,loss="cross entropy",
        trials=TRIALS,batch=BATCH,updates=UPDATES,rounds=3,seeds=LABELS,partition=sha(ROOT/"partition.json"),
        training="U1 240+16; U2/U3 240+8+8, 1024 episodes/round max 32 labels, cumulative valid, cap 8",
        queries="phase125.select, U3 replace ordinary fill by unqueried mixed, deterministic permutation",
        flags="A mixed, B reject path safely in A, C keep in A, D first loss, E repeat, F A on boundary, G p>=.9 disagree, H avoidable, I multi-safe last 30 before trap, J last 30 before cycle",
        balance="match U2 seven-band counts for U3, proportional mixed allocation across bands, shuffled passes",
        quota=selected["quota"],quota_rule="nearest 1.75 times pilot U2, round-wide equivalent",
        shortage="clamp mixed to capacity, redistribute bands then restore whole slots from J2",
        modes=list(ev.MODES),dev=list(bc.DEV),fixed=list(bc.FIXED),new=list(NEW),
        diagnostic_batch=batch,diagnostic="128 new L1 games per seed, legacy probes, final full validation",
        branches="first mixed per fixed M0 game, first 20 disagreements and 10 agreements per model, all safe + student, 100 steps",
        metrics="round 3 M0 score, high trap/loss, reach, assistance, calibration, common support",
        primary="U3-U2",secondary=["U1-U0","U2-U1","U2-U0","U3-U0"],bootstrap="paired all 3125")
    for folder in (ROOT,PUBLIC):
        save(folder/"design.json",d,lock=True)
    return d


def study(p):
    d = partition()
    design = freeze()
    p.stage("aggregation",total_trials=15,unit="標本",total_transitions=45*SIZE,detail="独立L1診断・由来確認")
    probes = []
    for i,l in enumerate(LABELS):
        probes.append(collect(p,"L1-"+l,model("U0-"+l,0),d["diagnostic"][128*i:128*(i+1)]))
    table("diagnostic_collection",probes)
    gc.collect()
    torch.cuda.empty_cache()
    keys = bc.dataset(bc.TRAIN)[0]["key"].copy()
    base,n = corpus(p)
    assert n==FIXED
    gc.collect()
    torch.cuda.empty_cache()
    learning,dev,stats,draws,frequency,dist,events = [],[],[],[],[],[],[]
    history = {"learning":learning,"development":dev,"draws":draws,
               "frequency":frequency,"length_mix":dist,"flags":events}
    saved = {k:rows(k) if (PUBLIC/(k+".json")).exists() else [] for k in history}
    shared = {}
    for j,name in enumerate(TRIALS):
        l = name[-1]
        for r in (1,2,3):
            guarded(p,0)
            if cp(name,r).exists() and path("dev",name,"M0",r).exists():
                prior_rows = {k:[x for x in v if x["name"]==name and x["round"]==r]
                              for k,v in saved.items()}
                if all(v for k,v in prior_rows.items() if k!="flags" or not name.startswith("U1")):
                    state = bc.load(cp(name,r))
                    record = prior_rows["draws"][0]
                    assert state["design"]==design and state["indices"]==record["draws"]
                    assert state["record"]==prior_rows["learning"][0]
                    assert shared.setdefault((l,r),record["shared_hash"])==record["shared_hash"]
                    del state
                    for k,v in prior_rows.items():
                        history[k].extend(v)
                    if not name.startswith("U1"):
                        stats.append(read(archive(name+f"-{r}")/"stats.json"))
                    continue
            p.update(trial=name,seed=LABELS[l],method=name[:2],epoch=r,
                     trial_steps=(r-1)*SIZE,trial_total=3*SIZE)
            if name[:2]!="U1":
                i = 1024*(3*list(LABELS).index(l)+r-1)
                stats.append(collect(p,name+f"-{r}",model(name,r-1),d["train"][i:i+1024]))
                table("collections",stats)
                gc.collect()
                torch.cuda.empty_cache()
            p.stage("aggregation",detail=f"{name} R{r} 体長分布・重複・抽出列検査")
            idx,y,b,info,freq,levels,flags = sample(name,r,keys,design["quota"])
            assert shared.setdefault((l,r),info["shared_hash"])==info["shared_hash"]
            draws.append(info)
            frequency.extend(freq)
            dist.extend(levels)
            events.extend(flags)
            for key,data in (("draws",draws),("frequency",frequency),("length_mix",dist),("flags",events)):
                if data:
                    table(key,data)
            data = replace_suffix(base,y,b)
            del y,b
            report = learn(p,name,r,data,idx,j,design)
            learning.append(report)
            del data,idx
            p.stage("evaluation",detail=f"{name} 開発50局 R{r}",evaluated=0,total_evaluations=50,
                    done_trials=j+int(r==3),transitions=(3*j+r)*SIZE,updates=(3*j+r)*UPDATES)
            target = path("dev",name,"M0",r)
            if not target.exists():
                save(target,roll(Policy(model(name,r)),bc.DEV,"M0",p,name,measure=False))
                # Release variable-batch evaluation workspaces between rounds.
                torch.cuda.empty_cache()
            games = read(target)["rows"]
            assert [g["seed"] for g in games]==list(bc.DEV)
            score = mean(g["food_eaten"] for g in games)
            dev.append(dict(name=name,round=r,score=score,life=mean(g["survival_steps"] for g in games)))
            p.update(evaluated=50,score=score)
            print(name,r,report["loss"],score,flush=True)
            for key,result in (("learning",learning),("development",dev)):
                table(key,result)
    assert len(learning)==45
    p.stage("trained",detail="15試行完了・復元と正式評価へ",done_trials=15)


def mix(base,name,r):
    idx,y,b = materialize(name,r)
    saved = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
    assert saved["draws"]==digest(idx) and saved["labels"]==digest(y) and saved["bodies"]==digest(b)
    data = replace_suffix(base,y,b)
    assert idx.min()>=0 and idx.max()<data.n
    return data,idx,saved


def verify(p):
    p.stage("test",detail="全15試行の最後1,024更新再計算",total_evaluations=15,evaluated=0)
    base,n = corpus(p)
    verified = []
    for name in TRIALS:
        guarded(p,0)
        p.update(trial=name,detail=name+" 抽出列・Adam・重み・乱数")
        end = cp(name,3)
        data,idx,_ = mix(base,name,3)
        state = bc.load(end.with_name("resume-3.pt"))
        final = bc.load(end)
        assert state["batch"]==3072 and state["indices"]==digest(idx)==final["indices"]
        t = restore(data,name,3,state,3072)
        for batch in torch.from_numpy(idx[3072:]).cuda():
            t.run(batch)
        bc.match(t.snapshot(),{k:final[k] for k in train.STATE})
        assert all(int(w["step"])==158844 for w in t.opt.state.values())
        verified.append(dict(name=name,updates=1024,adam=158844,exact=True,
                             model=bc.weights_id(t.model),draws=digest(idx)))
        p.update(evaluated=len(verified))
        del t,data
    table("verified",verified)


def path(split,name,mode,r=3):
    if name.startswith("U0") and split in ("fixed","dev"):
        return old.path(split,"L1-"+name[-1],mode,3)
    if name.startswith("K2") and split=="fixed":
        return old.old.path(split,name,mode)
    return ROOT/"games"/f"{split}-{name}-{mode}-{r}.json"


def jobs():
    for name in TRIALS:
        for mode in ev.MODES:
            yield "fixed",name,mode
    for m in ALL:
        for l in LABELS:
            yield "new",m+"-"+l,"M0"


def evaluate(p):
    execute(p,False)


def recheck(p):
    execute(p,True)
    # L1's intervention bins cross the 50, 70, 100 and 120 boundaries. Replay
    # the frozen model to recover the exact counts in the new bins.
    p.stage("evaluation",detail="既存L1介入の体長帯再構成",evaluated=0,total_evaluations=1500)
    for i,(l,mode) in enumerate((l,k) for l in LABELS for k in ("M0","M1","M2")):
        name = "U0-"+l
        tag = f"{name} {mode} 介入再集計"
        target = ROOT/"legacy"/(name+"-"+mode+".json")
        prior = read(path("fixed",name,mode))["rows"]
        identity = [sha(cp(name,3)),sha(path("fixed",name,mode))]
        if not target.exists():
            current = roll(Policy(model(name,3)),bc.FIXED,mode,p,tag)["rows"]
            for before,after in zip(prior,current,strict=True):
                for field in ("seed","actions","apples","interventions","bands","end_reason","losses"):
                    assert before[field]==after[field]
            save(target,dict(identity=identity,bins=[x["assists"] for x in current]))
        assert read(target)["identity"]==identity
        p.update(evaluated=100*(i+1))


def execute(p,reload):
    assert read(ROOT/"design.json")==rows("design")
    title = "全件再照合" if reload else "正式評価"
    p.stage("evaluation",detail=title,evaluated=0,total_evaluations=6500)
    logs = []
    checked = ROOT/"recheck"
    work = list(jobs())
    cost = dict(M0=3,M1=3,M2=113)
    for i,(split,name,mode) in enumerate(work):
        guarded(p)
        tag = f"{title} {split} {name} {mode}"
        p.update(trial=name,seed=LABELS[name[-1]],method=name[:2],detail=tag,
                 remaining_s=sum(cost[t[-1]] for t in work[i:]))
        target = path(split,name,mode)
        assert ROOT in target.parents
        seeds = bc.FIXED if split=="fixed" else NEW
        cached = checked/target.name
        identity = dict(archive=sha(target),model=sha(cp(name,3))) if reload else {}
        if reload and cached.exists() and read(cached)["identity"]==identity:
            logs.append(read(cached)["result"])
            p.update(evaluated=len(logs)*100)
            continue
        if reload or not target.exists():
            agent = Policy(model(name,3))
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
        logs.append(dict(split=split,name=name,mode=mode,score=score,episodes=100,
                    steps=result["steps"],seconds=result["seconds"],forward=result["forward"]))
        if reload:
            save(cached,dict(identity=identity,result=logs[-1]))
        p.update(evaluated=len(logs)*100,score=score)
        print(split,name,mode,score,round(result["seconds"],2),flush=True)
    assert len(logs)==65
    table("recheck" if reload else "timing",logs)
