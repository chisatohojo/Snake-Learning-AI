"""Reproduce U2-A before replaying its archived supervision with matched corrections."""
from functools import partial
from time import perf_counter
from statistics import mean
import gc
import numpy as np
import torch
from . import phase128_run as prev,phase126_run as old
from .phase128_run import (bc,ev,train,Policy,save,read,LABELS,digest,write_table,sha,network,
                           corpus,UPDATES,BATCH,FIXED,SIZE,roll,replace_suffix,inference_time,
                           BANDS,START)
from .phase129 import ROOT,PUBLIC,NEW,guarded
from .phase129_plan import ALL,TRIALS,MULT,table,rows,materialize


def cp(name,r):
    if name.startswith("V0") and r:
        return prev.cp("U2-"+name[-1],r)
    if not r or name.startswith("K2"):
        return prev.cp(name,0)
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if name.startswith("V0") and r:
        return prev.model("U2-"+name[-1],r)
    if not r or name.startswith("K2"):
        return prev.model(name,0)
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


def mix(base,name,r):
    original,y,b = materialize("U2-"+name[-1],r)
    with np.load(ROOT/"draws"/f"{name}-{r}.npz") as f:
        idx = f["idx"]
    saved = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
    assert np.array_equal(original[:,:248],idx[:,:248])
    assert saved["sha256"]==digest(idx) and saved["labels"]==digest(y) and saved["body"]==digest(b)
    data = replace_suffix(base,y,b)
    assert idx.min()>=0 and idx.max()<data.n
    return data,idx,saved


def pilot(p):
    p.stage("pilot",detail="L1復元とU2-A第1回の再計算",evaluated=0,total_evaluations=4096)
    base,n = corpus(p)
    assert n==FIXED
    restored = []
    for l in LABELS:
        guarded(p)
        name = "V0-"+l
        state = bc.load(cp(name,0))
        ref = next(x for x in prev.rows("baseline") if x["name"]=="U0-"+l)
        assert sha(cp(name,0))==ref["checkpoint"]
        t = restore(base,name,1,state,0)
        assert bc.weights_id(t.model)==ref["model"]
        del t,state
        last = model(name,3)
        b = next(x for x in prev.rows("verified") if x["name"]=="U2-"+l)
        assert bc.weights_id(last)==b["model"]
        restored.append(dict(letter=l,L1=ref["model"],start=ref["checkpoint"],U2=b["model"],end=sha(cp(name,3))))
        del last
    table("baseline",restored)
    data,idx,_ = mix(base,"V0-A",1)
    init = bc.load(cp("V0-A",0))
    final = bc.load(cp("V0-A",1))
    assert final["indices"]==digest(idx)
    t = restore(data,"V0-A",1,init,0)
    start = perf_counter()
    for j,ids in enumerate(torch.from_numpy(idx).cuda(),1):
        t.run(ids)
        if not j%256:
            assert torch.isfinite(t.stats).all()
            t.stats.zero_()
            guarded(p)
            speed = j/(perf_counter()-start)
            p.update(evaluated=j,speed=speed,remaining_s=(UPDATES-j)/speed)
    elapsed = perf_counter()-start
    bc.match(t.snapshot(),{k:final[k] for k in train.STATE})
    table("pilot",[dict(updates=j,seconds=elapsed,update_ms=1000*elapsed/j,exact=True,**bc.resources("cuda"))])
    table("batches",[inference_time(t.model,data,k) for k in (256,512,1024)])
    print(rows("pilot"),flush=True)


def freeze():
    assert rows("pilot")[0]["exact"] and len(rows("draws"))==60
    assert not read(ROOT/"preflight.json")["matches"]
    plan = dict(base="abff8162f56ec71785178dcbbb35d32642e16b84",initial=rows("baseline"),
        architecture="K2 272675 bf16 train fp32 eval",adam_start=START,adam_end=158844,
        lr=.0003,clip=10,loss="cross entropy",trials=TRIALS,batch=BATCH,
        updates=UPDATES,rounds=3,seeds=LABELS,source=sha(prev.PUBLIC/"design.json"),
        draws=sha(PUBLIC/"draws.json"),training="offline U2 prefix through same letter and round, 240+8+8",
        replacement="B valid disagreement to safe teacher retention; replace C agreement only within length bin",
        setup="nested by usage count, then match collection, wall and teacher meal; row cap 8; no spatial batch duplicates",
        multipliers=list(MULT),rounding="largest remainders over 15 seed rounds",
        modes=list(ev.MODES),dev=list(bc.DEV),fixed=list(bc.FIXED),new=list(NEW),
        diagnostic_batch=max(rows("batches"),key=lambda x:x["per_second"])["batch"],
        diagnostic="shared clean 12.8 probes and exposed plus pooled training corrections at start and all rounds",
        branches="own: first mixed per fixed M0 game, first 20 disagreements and 10 agreements/model; common: first 40 distinct clean L1 B corrections per letter, force safe and student, 100 steps",
        metrics="R3 M0 score, high trap and loss, early score and length, interventions, retention, correction",
        primary="V2-V0",secondary=["V1-V0","V3-V0","V2-V1","V3-V2"],bootstrap="paired all 3125")
    for folder in (ROOT,PUBLIC):
        save(folder/"design.json",plan,lock=True)
    return plan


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


def study(p):
    design = freeze()
    p.stage("aggregation",total_trials=15,unit="標本",total_transitions=45*SIZE,detail="訂正倍率と復元設定の固定")
    base,n = corpus(p)
    assert n==FIXED
    torch.cuda.empty_cache()
    learning,dev = [],[]
    for l in LABELS:
        for source,append in (("development",dev),("learning",learning)):
            append.extend(dict(x,name="V0-"+l) for x in prev.rows(source) if x["name"]=="U2-"+l)
    for j,name in enumerate(TRIALS):
        l = name[-1]
        for r in (1,2,3):
            guarded(p)
            target = path("dev",name,"M0",r)
            end = cp(name,r)
            if end.exists():
                state = bc.load(end)
                assert state["design"]==design and state["indices"]==next(
                    x["sha256"] for x in rows("draws") if x["name"]==name and x["round"]==r)
                report = state["record"]
                del state
            else:
                p.stage("aggregation",detail=f"{name} R{r} 抽出列復元",trial=name,seed=LABELS[l])
                data,idx,_ = mix(base,name,r)
                report = learn(p,name,r,data,idx,j,design)
                del data,idx
            learning.append(report)
            if not target.exists():
                p.stage("evaluation",detail=f"{name} R{r} 開発評価",evaluated=0,total_evaluations=50,
                        done_trials=j+int(r==3),transitions=(3*j+r)*SIZE,updates=(3*j+r)*UPDATES)
                save(target,roll(Policy(model(name,r)),bc.DEV,"M0",p,name,measure=False))
                torch.cuda.empty_cache()
            games = read(target)["rows"]
            assert [g["seed"] for g in games]==list(bc.DEV)
            score = mean(g["food_eaten"] for g in games)
            dev.append(dict(name=name,round=r,score=score,life=mean(g["survival_steps"] for g in games)))
            p.update(evaluated=50,score=score)
            print(name,r,report["loss"],score,flush=True)
            table("learning",learning)
            table("development",dev)
    assert len(learning)==len(dev)==60
    p.stage("trained",detail="15試行完了・復元と正式評価へ",done_trials=15)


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
    if name.startswith("V0") and split in ("fixed","dev"):
        return prev.path(split,"U2-"+name[-1],mode,r)
    if name.startswith("K2"):
        return prev.path(split,name,mode,r)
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
    p.stage("evaluation",detail="既存U2介入の体長帯再構成",evaluated=0,total_evaluations=1500)
    for i,(l,mode) in enumerate((l,k) for l in LABELS for k in ("M0","M1","M2")):
        name = "V0-"+l
        tag = f"{name} {mode} 介入再集計"
        target = ROOT/"legacy"/(name+"-"+mode+".json")
        prior = read(path("fixed",name,mode))["rows"]
        identity = [sha(cp(name,3)),sha(path("fixed",name,mode))]
        guarded(p)
        if not target.exists():
            current = roll(Policy(model(name,3)),bc.FIXED,mode,p,tag)["rows"]
            for before,after in zip(prior,current,strict=True):
                for field in ("seed","actions","apples","interventions","bands","assists","end_reason","losses"):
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
