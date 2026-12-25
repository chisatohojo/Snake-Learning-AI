"""Frozen-policy aggregation, iterative DAgger and continued offline training."""
from functools import partial
from statistics import mean
from time import perf_counter
import gc

import numpy as np
import torch

from .phase125_inventory import ROOT,PUBLIC,NEW,Progress
from . import phase124_run as prev
from .phase124_run import (bc,ev,train,roll,Policy,save,read,guarded,LABELS,digest,
                           replace_result,write_table,sha,network,corpus)
from .phase123_data import TRAIN,EXTRA as UPDATES,BATCH,inputs
from .phase125_sample import label,STRATA

ALL = ("K2","J0","J1","J2")
TRIALS = [m+"-"+l for l in LABELS for m in ALL[1:]]
FIXED = 547176
START = 134268
SIZE = UPDATES*BATCH
BANDS = (3,30,40,60,80)


def table(key,rows):
    PUBLIC.mkdir(exist_ok=True,parents=True)
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def rows(key):
    return read(PUBLIC/(key+".json"))


def partition():
    d = read(ROOT/"partition.json")
    ids = [*d["train"],*d["diagnostic"],*d["pilot"],*d["new"]]
    assert len(ids)==len(set(ids))==16164
    assert d["new"]==list(NEW) and max(ids[:-100])<1000000
    assert not set(ids).intersection([*bc.TRAIN,*bc.VALID,*bc.FIXED,*bc.DEV,*prev.NEW,*prev.PROBE])
    return d


def cp(name,r):
    if not r or name.startswith("K2"):
        return prev.ROOT/("K2-"+name[-1])/"stage-8.pt"
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if not r or name.startswith("K2"):
        return prev.model("K2-"+name[-1],8)
    state = bc.load(cp(name,r))
    assert state["name"]==name and state["round"]==r and state["design"]==rows("design")
    m = network("K2",LABELS[name[-1]])
    m.load_state_dict(state["model"])
    assert bc.weights_id(m)==state["record"]["finish"]
    return m.eval().cuda()


def restore(data,name,r,state,pos):
    if not pos and r==1:
        assert state["block"]==8 and state["impl"]=="K2" and state["name"]=="K2-"+name[-1]
        assert state["design"]==prev.design() and state["updates"]==START and not state["pos"]
    else:
        assert state["design"]==rows("design") and state["name"]==name
        assert state["round"]==(r if pos else r-1) and state["batch"]==(pos or UPDATES)
    t = bc.Learner(data,LABELS[name[-1]],256,"bf16",state,factory=partial(network,"K2"))
    bc.match(t.snapshot(),{k:state[k] for k in train.STATE})
    assert all(int(w["step"])==START+(r-1)*UPDATES+pos for w in t.opt.state.values())
    return t


def audit(p,pool):
    p.stage("aggregation",detail="K2復元・固定と独立の照合",evaluated=0,total_evaluations=2000)
    base,n = corpus(p)
    assert n==FIXED
    summaries,counts,paired = [],[],[]
    start = perf_counter()
    for l in LABELS:
        name = "K2-"+l
        saved = bc.load(cp(name,0))
        t = restore(base,name,1,saved,0)
        assert bc.weights_id(t.model)==saved["history"][-1]["finish"]
        del t
        trials = {}
        for split,mode in (("fixed","M0"),("fixed","M1"),("fixed","M2"),("new","M0")):
            guarded(p)
            games = read(prev.path(8,split,name,mode))["rows"]
            assert [g["seed"] for g in games]==list(bc.FIXED if split=="fixed" else prev.NEW)
            trials[split,mode] = games
            summaries.append(dict(name=name,split=split,mode=mode,n=len(games),
                score=mean(g["food_eaten"] for g in games),steps=sum(g["steps"] for g in games),
                interventions=sum(g["interventions"] for g in games)))
            if mode=="M0":
                for g in games:
                    train.simulate(g)
            done = len(summaries)*100
            rate = done/(perf_counter()-start)
            p.update(detail=f"{name} {split} {mode} {rate:.1f}局/秒",speed=rate,evaluated=done,remaining_s=(2000-done)/rate)
        for a,b in zip(trials["fixed","M0"],trials["fixed","M1"],strict=True):
            pos = b["intervene_step"]
            n = pos-1 if pos else a["steps"]
            assert a["actions"][:n]==b["actions"][:n]
            if pos:
                assert a["avoidable"] and a["steps"]==pos and a["actions"][n]!=b["actions"][n]
            else:
                assert a["actions"]==b["actions"]
            paired.append(dict(name=name,seed=a["seed"],step=pos,cell=b["intervene_cell"],length=a["length"],
                interventions=b["interventions"],score0=a["food_eaten"],score1=b["food_eaten"],
                gain=b["food_eaten"]-a["food_eaten"],extra=b["survival_steps"]-a["survival_steps"],
                recollision=int(bool(pos) and b["end_reason"].endswith("collision")),end=b["end_reason"]))
    for split in ("fixed","new"):
        games = [g for l in LABELS for g in read(prev.path(8,split,"K2-"+l,"M0"))["rows"]]
        for lo,hi in ((3,30),(30,40),(40,60),(60,401)):
            group = [g for g in games if lo<=g["length"]<hi]
            counts.append(dict(split=split,band=lo,n=len(group),avoidable=sum(g["avoidable"] for g in group),
                               trapped=sum(g["trapped"] for g in group)))
    for split,mode,goal in (("fixed","M0",46.912),("new","M0",47.506),("fixed","M1",53.974),("fixed","M2",360.384)):
        selected = [g for g in summaries if (g["split"],g["mode"])==(split,mode)]
        assert round(mean(g["score"] for g in selected),3)==goal
        if mode=="M1":
            print(sum(g["steps"] for g in selected),sum(g["interventions"] for g in selected))
    assert [(g["avoidable"],g["trapped"]) for g in counts[:4]]==[(50,18),(28,33),(68,138),(40,119)]
    for k,v in (("baseline",summaries),("baseline_bands",counts),("first_assist",paired)):
        table(k,v)


def draw(seed,r,new_count=None):
    # Same initial 240 and same old rows in the first eight auxiliary slots.
    g = np.random.default_rng([121,seed,r+3])
    idx = g.integers(TRAIN,size=(UPDATES,BATCH),dtype=np.int32)
    idx[:,240:] = TRAIN+g.permutation(FIXED)[:16*UPDATES].reshape(-1,16)
    if new_count is not None:
        capacity = UPDATES*8
        chosen = []
        for _ in range(train.CAP):
            if len(chosen)>=capacity or not new_count:
                break
            chosen.extend(g.permutation(new_count)[:capacity-len(chosen)])
        dst = idx[:,248:].copy()
        if chosen:
            dst.flat[:len(chosen)] = TRAIN+FIXED+np.array(chosen)
        idx[:,248:] = dst
    return idx


def history(name,r):
    return [f"{name}-{i}" for i in range(1,r+1)] if not name.startswith("J0") else []


def mix(base,name,r,*,pilot=False):
    keys = ["pilot"] if pilot else history(name,r)
    if keys:
        y,b = train.extra(keys,ROOT)
        data = train.append_boards(base,y,b)
    else:
        y,b,data = [],[],base
    idx = draw(LABELS[name[-1]],r,len(y) if keys else None)
    added = idx[:,248:].ravel()-(TRAIN+FIXED)
    added = added[added>=0]
    ids,counts = np.unique(added,return_counts=True)
    assert counts.max(initial=0)<=8
    used = y[added] if len(added) else []
    unique = set()
    if len(used):
        wanted = set(ids.tolist())
        for i,obs in enumerate(inputs(y,b)):
            if i in wanted:
                unique.add(obs)
    return data,idx,dict(name=name,round=r,base=digest(idx[:,:240]),old=digest(idx[:,240:248]),
        draws=digest(idx),pool=len(y),fixed=16*UPDATES-len(added),new=len(added),
        shortage=8*UPDATES-len(added) if keys else 0,unique_rows=len(ids),unique_boards=len(unique),
        max_repeat=int(counts.max(initial=0)),episodes=len(np.unique(used["seed"])) if len(used) else 0,
        **{k:int((used["group"]==i).sum()) if len(used) else 0 for i,k in enumerate(STRATA)})


def validate_archive(target,stat):
    with np.load(target/"labels.npz") as ar:
        assert digest(ar["rows"])==stat["labels"] and digest(ar["body"])==stat["bodies"]


def collect(p,pool,key,net,seeds,stage,*,root=ROOT,diagnostic=False):
    target = root/"collections"/key
    target.mkdir(parents=True,exist_ok=True)
    file = target/"stats.json"
    if file.exists():
        old = read(file)
        assert old["identity"]==bc.weights_id(net) and read(target/"seeds.json")==seeds
        validate_archive(target,old)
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
    accepted = 0
    for i,(rr,bb,shortage) in enumerate(pool.map(partial(label,diagnostic=diagnostic),rows,chunksize=2),1):
        records.append(rr)
        accepted += int((rr["outcome"]==0).sum())
        coords.append(bb)
        fill.append(dict(seed=rows[i-1]["seed"],**shortage))
        if not i%16 or i==len(rows):
            guarded(p)
            elapsed = perf_counter()-start
            p.update(evaluated=i,speed=sum(map(len,records))/elapsed,
                     detail=f"{key} {i}/{len(rows)}局 問合 {sum(map(len,records))} 採用 {accepted} ・{sum(map(len,records))/elapsed:.0f}件/秒",queries=sum(map(len,records)),accepted=accepted,remaining_s=elapsed*(len(rows)-i)/i)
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
        **{k:int((r["outcome"]==i).sum()) for i,k in enumerate(train.OUTCOME)},
        **{"plan_"+k:int((r["kind"]==i).sum()) for i,k in enumerate(train.KINDS)})
    assert valid["ate"].all() and not (valid["kind"]==4).any()
    stats["observations"] = len(set(inputs(r,b)))
    stats["unique_valid"] = len(set(inputs(valid,b[np.repeat(r["outcome"]==0,r["length"])])))
    stats["labels"] = digest(r)
    stats["bodies"] = digest(b)
    save(file,stats)
    print(key,"labels",len(valid),len(r),"seconds",round(seconds,1),"score",stats["score"],flush=True)
    return stats



def pilot(p,pool):
    d = partition()
    p.stage("pilot",detail="K2-A 独立64局・再計画・中断復元")
    result = collect(p,pool,"pilot",model("K2-A",0),d["pilot"],"pilot")
    target = ROOT/"collections"/"pilot"
    with np.load(target/"labels.npz") as f:
        labels = f["rows"]
    for row in read(target/"roll.json")["rows"]:
        train.simulate(row)
        records = {x["step"]:x for x in labels[labels["seed"]==row["seed"]]}
        seen = set()
        for i,b,direction,food,h,_,a in ev.states(row):
            if not h:
                seen.clear()
            if i+1 in records:
                route,kind = ev.replanning(b,direction,food,h,seen)
                x = records[i+1]
                assert route[0]==x["act"] and train.KINDS[x["kind"]]==kind
            seen.add(b)
    base,n = corpus(p)
    data,idx,stats = mix(base,"J2-A",1,pilot=True)
    state = bc.load(cp("K2-A",0))
    t = restore(data,"J2-A",1,state,0)
    ids = torch.from_numpy(idx).cuda()
    for x in ids[:256]:
        t.run(x)
    filename = ROOT/"pilot.pt"
    bc.save_pt(filename,t.snapshot())
    duration = bc.timed(lambda i:t.run(ids[256+i]),512,True)
    other = bc.Learner(data,1729,BATCH,"bf16",bc.load(filename),factory=partial(network,"K2"))
    for x in ids[256:768]:
        other.run(x)
    bc.match(t.snapshot(),other.snapshot())
    assert torch.isfinite(t.stats).all()
    result.update(update_ms=duration*1000,queries_s=result["collected"]/result["label_s"],
                  grad=float(t.stats[1]/768),drawn=stats["new"],maximum=stats["max_repeat"],
                  **bc.resources("cuda"))
    table("pilot",[result])
    print(result,flush=True)
    p.wait("パイロット完了","所要時間を報告後、正式実行")


def freeze():
    d = partition()
    save(PUBLIC/"partition.json",d,lock=True)
    assert rows("pilot")[0]["valid"]>0
    design = dict(base="39fdbdf789b70d834c8bbc51f01d7ab39368dbe1",phase124=sha(prev.PUBLIC/"design.json"),
       corpus=prev.design()["corpus"],architecture="K2, 9 channels, four independent residual steps x 0.25",
       checkpoints={l:sha(cp("K2-"+l,0)) for l in LABELS},partition=sha(ROOT/"partition.json"),
       trials=TRIALS,seeds=LABELS,rounds=3,updates_per_round=UPDATES,updates=[START,START+3*UPDATES],
       precision="bf16 train, fp32 eval",optimizer="Adam 0.0003, CE, clip 10",batch=BATCH,
       mixes=dict(J0=[240,16,0],J1=[240,8,8],J2=[240,8,8]),workers=2,cap=8,
       query="1024 M0; collision/first/repeat/early/mixed up to 4 each + uniform fill to 32",
       teacher="B2 valid non-fallback witnessed food only",rules=prev.design()["environment"],
       fixed=list(bc.FIXED),dev=list(bc.DEV),modes=prev.design()["modes"],bands=list(BANDS),
       primary="fixed R3 M0, J2-J0 J2-J1, all paired 5^5 bootstrap draws",diagnostic="K2 128 each plus all mixed/loss and collision-20, B2 and D2 and artificial controls, exclude full input matches separately")
    for base in (PUBLIC,ROOT):
        save(base/"design.json",design,lock=True)
    return design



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
        guarded(p)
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
    guarded(p)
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


def first_pair(l):
    a,b = ("J1-"+l,"J2-"+l)
    def collection(name):
        folder = ROOT/"collections"/(name+"-1")
        stats = read(folder/"stats.json")
        return read(folder/"roll.json")["rows"],stats["labels"],stats["bodies"]
    assert collection(a)==collection(b)
    x,y = (bc.load(cp(name,1)) for name in (a,b))
    for k in (*train.STATE,"indices"):
        bc.match(x[k],y[k])
    return dict(letter=l,trajectories=1024,labels=True,bodies=True,optimizer=True,model=x["record"]["finish"],
                draws=x["indices"],rng=True)


def study(p,pool):
    d = partition()
    design = freeze()
    p.stage("aggregation",total_trials=15,unit="標本",total_transitions=45*SIZE,detail="固定データ照合・K2独立診断")
    base,n = corpus(p)
    assert n==FIXED
    probes = []
    for i,l in enumerate(LABELS):
        probes.append(collect(p,pool,"diagnostic-"+l,model("K2-"+l,0),
                       d["diagnostic"][128*i:128*(i+1)],"aggregation",diagnostic=True))
    table("diagnostic_collection",probes)
    stats,learning,draws,paired,dev = [],[],[],[],[]
    hashes = {}
    for j,name in enumerate(TRIALS):
        l = name[-1]
        for r in range(1,4):
            p.update(trial=name,seed=LABELS[l],method=name[:2],epoch=r,
                     trial_steps=(r-1)*SIZE,trial_total=3*SIZE)
            if not name.startswith("J0"):
                source = 0 if name.startswith("J1") else r-1
                i = 1024*(3*list(LABELS).index(l)+r-1)
                stats.append(collect(p,pool,name+f"-{r}",model(name,source),d["train"][i:i+1024],"aggregation"))
                table("collections",stats)
            guarded(p)
            mixed,idx,sample = mix(base,name,r)
            assert hashes.setdefault((l,r),(sample["base"],sample["old"]))==(sample["base"],sample["old"])
            draws.append(sample)
            report = learn(p,name,r,mixed,idx,j,design)
            learning.append(report)
            del mixed,idx
            if r==1 and name.startswith("J2"):
                paired.append(first_pair(l))
                table("first_pair",paired)
            p.stage("evaluation",detail=f"{name} 開発50局 R{r}",evaluated=0,total_evaluations=50,
                    done_trials=j+int(r==3),transitions=(3*j+r)*SIZE,updates=(3*j+r)*UPDATES)
            target = path("dev",name,"M0",r)
            if not target.exists():
                save(target,roll(Policy(model(name,r)),bc.DEV,"M0",p,name,measure=False))
            games = read(target)["rows"]
            assert [g["seed"] for g in games]==list(bc.DEV)
            score = mean(g["food_eaten"] for g in games)
            dev.append(dict(name=name,round=r,score=score,life=mean(g["survival_steps"] for g in games)))
            p.update(evaluated=50,score=score)
            print(name,r,report["loss"],score,flush=True)
            for key,result in (("draws",draws),("learning",learning),("development",dev)):
                table(key,result)
    assert len(learning)==45 and len(stats)==30 and len(paired)==5
    p.stage("trained",detail="15試行完了・復元と正式評価へ",done_trials=15)


def verify(p):
    p.stage("test",detail="全15試行の最後1,024更新再計算",total_evaluations=15,evaluated=0)
    base,n = corpus(p)
    verified = []
    for name in TRIALS:
        guarded(p)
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
        assert all(int(w["step"])==146556 for w in t.opt.state.values())
        verified.append(dict(name=name,updates=1024,adam=146556,exact=True,
                             model=bc.weights_id(t.model),draws=digest(idx)))
        p.update(evaluated=len(verified))
        del t,data
    table("verified",verified)


def path(split,name,mode,r=3):
    if name.startswith("K2") and split=="fixed":
        return prev.path(8,split,name,mode)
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


def execute(p,reload):
    assert read(ROOT/"design.json")==rows("design")
    title = "全件再照合" if reload else "正式評価"
    p.stage("evaluation",detail=title,evaluated=0,total_evaluations=6500)
    logs = []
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
        p.update(evaluated=len(logs)*100,score=score)
        print(split,name,mode,score,round(result["seconds"],2),flush=True)
    assert len(logs)==65
    table("recheck" if reload else "timing",logs)
