"""U2 continuation with fixed, frozen-policy or iterative supervision."""
from functools import partial
from time import perf_counter
from statistics import mean
import gc
import numpy as np
import torch
from . import phase128_run as prev,phase126_run as old
from .phase128_run import (bc,ev,train,Policy,save,read,LABELS,digest,write_table,sha,network,
                           UPDATES,BATCH,FIXED,SIZE,replace_suffix,inference_time,
                           TRAIN)
from .phase1210 import ROOT,PUBLIC,NEW,guarded
from .phase1210_seed import partition
from .phase1210_mix import (ALL,TRIALS,table,rows,materialize,gather,sample,replicate,
                            archive,collection,BANDS,collect)
from . import phase129_run as prior

from .phase1210_compact import corpus,keys as spatial_keys,memory
from bisect import bisect_right
from .phase127_run import Game


class OfflineGame(Game):
    """Skip the old B2-prefix diagnostic. No teacher planning during rollouts."""
    def __init__(self,seed,capture=False):
        super().__init__(seed,capture)
        self.first["diff"] = (None,)*4
        self.assists = [[0,0,0] for _ in BANDS]

    def advance(self,mode,scores):
        i = bisect_right(BANDS,len(self.body))-1
        span = self.assists[i]
        span[0] += 1
        before = self.interventions
        # Use the parent's exact classification of each intervention.
        if mode!="M0":
            from .phase121_run import LOW
            old_band = self.spans[bisect_right(LOW,len(self.body))-1]
            immediate = old_band[1]
        super().advance(mode,scores)
        if self.interventions!=before:
            span[1 if old_band[1]!=immediate else 2] += 1

    def result(self):
        row = super().result()
        assert list(map(sum,zip(*self.assists)))==[row["steps"],row["immediate"],row["retreat"]]
        return dict(**row,assists=self.assists)


def roll(agent,seeds,mode,p,tag,*,measure=True,capture=()):
    """Identical batch schedule to 12.0, including shrinking batches."""
    games = [(OfflineGame if measure else ev.Track)(s,s in capture) for s in seeds]
    active = games
    t = perf_counter()
    moves_done = 0
    latency = 0.
    for i in range(400*397):
        if not active:
            break
        if not i%500:
            guarded(p,0)
            p.update(detail=f"{tag} {i}手 残{len(active)}局",speed=moves_done/max(.001,perf_counter()-t))
        start = perf_counter()
        y = agent(active)
        latency += perf_counter()-start
        assert np.isfinite(y).all()
        moves_done += len(active)
        for g,v in zip(active,y,strict=True):
            g.advance(mode,v)
        active = [g for g in active if not g.g.end_reason]
    assert not active
    return dict(rows=[g.result() for g in games],seconds=perf_counter()-t,forward=latency,steps=moves_done)


START = 158844
SETS = {"newA":NEW[:100],"newB":NEW[100:]}


def cp(name,r):
    if name.startswith("W0") or (not r and not name.startswith("K2")):
        return prev.cp("U2-"+name[-1],3)
    if not r or name.startswith("K2"):
        return prev.cp(name,0)
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if name.startswith("W0") or (not r and not name.startswith("K2")):
        return prev.model("U2-"+name[-1],3)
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
        assert state["name"]=="U2-"+name[-1] and state["round"]==3 and state["batch"]==UPDATES
        assert state["design"]==prev.rows("design") and state["record"]["adam"]==START
    else:
        assert state["design"]==rows("design") and state["name"]==name
        assert state["round"]==(r if pos else r-1) and state["batch"]==(pos or UPDATES)
    memory("before_graph")
    t = bc.Learner(data,LABELS[name[-1]],256,"bf16",state,factory=partial(network,"K2"))
    memory("graph")
    bc.match(t.snapshot(),{k:state[k] for k in train.STATE})
    assert all(int(w["step"])==START+(r-1)*UPDATES+pos for w in t.opt.state.values())
    return t


def audit(p):
    p.stage("test",detail="U2最終状態・V0の同一性と初手効果",evaluated=0,total_evaluations=500)
    replicate()
    ids = partition()
    assert set(ids["train"]+ids["pilot"]+ids["diagnostic"]).isdisjoint(
        prev.partition()["train"]+prev.partition()["diagnostic"]+prev.partition()["pilot"]+
        old.old.partition()["train"]+list(bc.TRAIN)+list(bc.VALID))
    base,n = corpus(p)
    assert n==FIXED
    snapshots = []
    for i,l in enumerate(LABELS):
        guarded(p)
        name = "W0-"+l
        ref = next(x for x in prior.rows("baseline") if x["letter"]==l)
        assert sha(cp(name,0))==ref["end"]
        assert cp(name,0)==prior.cp("V0-"+l,3)==prev.cp("U2-"+l,3)
        state = bc.load(cp(name,0))
        data,idx,meta = prior.mix(base,"V0-"+l,3)
        assert state["indices"]==digest(idx)==meta["sha256"]
        t = restore(data,name,1,state,0)
        assert sum(x.numel() for x in t.model.parameters())==272675
        assert bc.weights_id(t.model)==state["record"]["finish"]==ref["U2"]
        games = roll(Policy(t.model.eval()),bc.FIXED,"M0",p,name)["rows"]
        expected = read(path("fixed",name,"M0"))["rows"]
        assert len(games)==100
        for a,b in zip(games,expected,strict=True):
            assert all(a[k]==b[k] for k in ("seed","actions","apples","food_eaten","end_reason","losses"))
        score = mean(x["food_eaten"] for x in games)
        snapshots.append(dict(name=name,model=ref["U2"],checkpoint=ref["end"],adam=START,
                        indices=digest(idx),labels=meta["labels"],body=meta["body"],exact=True,score=score))
        p.update(evaluated=100*(i+1),score=score)
        del t,data,state
    assert round(mean(x["score"] for x in snapshots),3)==55.752
    table("baseline",snapshots)


def profile(p):
    return pilot(p,probe=True)


def pilot(p,probe=False):
    p.stage("pilot",detail="U2-A 独立1024局・新規4枠の復元")
    root = ROOT/"pilot"
    seeds = partition()["pilot"]
    name = "W2-A"
    metrics = gather(p,name,1,model(name,0),seeds,root)
    table("pilot_labels",[metrics])
    p.stage("pilot",detail="共通抽出列と復元",evaluated=0,total_evaluations=1024)
    torch.cuda.empty_cache()
    keys = spatial_keys(p)
    idx,y,b,_,freq,_ = sample(name,1,keys,root)
    assert np.array_equal(idx,sample("W3-A",1,keys,root)[0])
    assert np.array_equal(idx[:,:252],sample("W1-A",1,keys,root)[0][:,:252])
    table("pilot_mix",freq)
    del keys
    base,n = corpus(p)
    assert n==FIXED
    data = replace_suffix(base,y,b)
    state = bc.load(cp(name,0))
    memory("ready_graph")
    if probe:
        return
    guarded(p,1450)
    t = restore(data,name,1,state,0)
    if not (PUBLIC/"batches.json").exists():
        timings = []
        for k in (256,512):
            guarded(p,300)
            timings.append(inference_time(t.model,data,k))
            torch.cuda.empty_cache()
        table("batches",timings)
    torch.cuda.empty_cache()
    ids = torch.from_numpy(idx).cuda()
    for x in ids[:256]:
        t.run(x)
    memory("after256")
    guarded(p,256)
    target = root/"pilot.pt"
    bc.save_pt(target,t.snapshot())
    begin = perf_counter()
    for x in ids[256:1024]:
        t.run(x)
    torch.cuda.synchronize()
    duration = perf_counter()-begin
    snapshot = t.snapshot()
    assert torch.isfinite(t.stats).all()
    loss = float(t.stats[0]/(1024*BATCH))
    resource = bc.resources("cuda")
    del t
    gc.collect()
    torch.cuda.empty_cache()
    memory("released")
    guarded(p)
    other = bc.Learner(data,1729,BATCH,"bf16",bc.load(target),factory=partial(network,"K2"))
    for x in ids[256:1024]:
        other.run(x)
    bc.match(snapshot,other.snapshot())
    memory("replay")
    table("pilot",[dict(steps=1024,seconds=duration,update_ms=1000*duration/768,
                        loss=loss,**resource)])
    p.update(evaluated=1024,detail="パイロットの復元検証完了")


def freeze():
    d = partition()
    assert rows("pilot")[0]["steps"]==1024 and len(rows("baseline"))==5
    plan = dict(base="e81315fc95da0c4fdd1d1178070403890cd74c1b",initial=rows("baseline"),
        architecture="K2 272675 bf16 train fp32 eval",adam_start=START,adam_end=171132,
        lr=.0003,clip=10,loss="cross entropy",trials=TRIALS,batch=BATCH,rounds=3,
        updates=UPDATES,seeds=LABELS,source=sha(prev.PUBLIC/"design.json"),
        partition=sha(ROOT/"partition.json"),newA=list(SETS["newA"]),newB=list(SETS["newB"]),
        training="240 original + 8 J2 + 4 U2 identical; last 4 W1 U2, W2 frozen W0, W3 current",
        sampling="12.8 U2 32 queries, valid only, shuffled cumulative passes through r within seed; row cap 8, spatial batch unique",
        modes=list(ev.MODES),dev=list(bc.DEV),fixed=list(bc.FIXED),bands=list(BANDS),
        diagnostic_batch=max((x for x in rows("batches") if x["batch"]<=512),key=lambda x:x["per_second"])["batch"],
        diagnostic="U2 128 independent games/letter, same valid query protocol; exclude training inputs",
        branches="12.9 L1 200 + first valid novel mixed per U2 diagnostic episode up to 40 per letter, 100 steps, paired 2x2",
        similarity="same head-relative 5x5 occupancy, heading, route and legal masks, body length band",
        primary="newA+B M0 W3-W1",secondary=["W1-W0","W2-W1","W3-W2","W3-W0","W2-W0"],
        bootstrap="paired 3125 and crossed paired environment and training seeds 50000 draws seed 1210")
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
    batches = idx if hasattr(t,"window") else torch.from_numpy(idx).cuda()
    start = perf_counter()
    for i in range(pos,UPDATES):
        t.run(t.window.stage(batches[i]) if hasattr(t,"window") else batches[i])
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
        guarded(p)
        if count%1024==0:
            record = dict(name=name,seed=seed,round=r,updates=count,samples=count*BATCH,
                          adam=START+elapsed_rounds*UPDATES+count,start=before,finish=bc.weights_id(t.model),loss=loss,
                          accuracy=float(sums[2]/(count*BATCH)),grad=float(sums[1]/count),
                          seconds=elapsed,speed=speed,**bc.resources("cuda"))
            path = final if count==UPDATES else partial
            p.stage("saving",detail=text+" 完全保存")
            state_dict = dict(**t.snapshot(),design=design,batch=count,round=r,name=name,
                                 elapsed=elapsed,start=before,sums=sums.tolist(),record=record,indices=digest)
            from .phase1210 import headroom,stash
            if headroom()<4900:
                stash(path,state_dict)
            guarded(p,256)
            bc.save_pt(path,state_dict)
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
    memory("round")
    guarded(p,1450 if not getattr(learn,"warmed",False) else 256)
    t = restore(data,name,r,start,pos)
    learn.warmed = True
    report = update_batches(p,name,r,idx,end,t,start,pos,design,r-1,45,3)
    assert all(int(w["step"])==report["adam"] for w in t.opt.state.values())
    return report


def study(p):
    d = partition()
    design = freeze()
    p.stage("aggregation",total_trials=15,unit="標本",total_transitions=45*SIZE,detail="独立U2診断・由来確認")
    from .phase1210 import Recycle
    probes = []
    for i,l in enumerate(LABELS):
        probes.append(collect(p,"U2-"+l,model("W0-"+l,0),d["diagnostic"][128*i:128*(i+1)],root=ROOT))
    table("diagnostic_collection",probes)
    gc.collect()
    torch.cuda.empty_cache()
    keys = spatial_keys(p)
    gc.collect()
    torch.cuda.empty_cache()
    learning,dev,stats,draws,frequency,dist = [],[],[],[],[],[]
    history = {"learning":learning,"development":dev,"draws":draws,
               "frequency":frequency,"length_mix":dist}
    saved = {k:rows(k) if (PUBLIC/(k+".json")).exists() else [] for k in history}
    saved_stats = rows("collections") if (PUBLIC/"collections.json").exists() else []
    shared = {}
    for j,name in enumerate(TRIALS):
        l = name[-1]
        for r in (1,2,3):
            guarded(p,0)
            if cp(name,r).exists() and path("dev",name,"M0",r).exists():
                prior_rows = {k:[x for x in v if x["name"]==name and x["round"]==r]
                              for k,v in saved.items()}
                if all(v for k,v in prior_rows.items()):
                    state = bc.load(cp(name,r))
                    record = prior_rows["draws"][0]
                    assert state["design"]==design and state["indices"]==record["draws"]
                    assert state["record"]==prior_rows["learning"][0]
                    assert shared.setdefault((l,r),record["shared_hash"])==record["shared_hash"]
                    del state
                    for k,v in prior_rows.items():
                        history[k].extend(v)
                    if not name.startswith("W1"):
                        stats.append(next(x for x in saved_stats if x["key"]==name+f"-{r}"))
                    continue
            p.update(trial=name,seed=LABELS[l],method=name[:2],epoch=r,
                     trial_steps=(r-1)*SIZE,trial_total=3*SIZE)
            if name[:2]!="W1":
                i = 1024*(3*list(LABELS).index(l)+r-1)
                pending = not (archive(collection(name,r),ROOT)/"stats.json").exists()
                if pending and getattr(learn,"warmed",False):
                    p.wait("学習メモリ解放","収集専用ワーカーで継続")
                    raise Recycle
                stats.append(gather(p,name,r,model(name,0 if name.startswith("W2") else r-1),d["train"][i:i+1024]))
                table("collections",stats)
                if pending:
                    p.wait("収集メモリ解放","学習専用ワーカーで復帰")
                    raise Recycle
                gc.collect()
                torch.cuda.empty_cache()
            p.stage("aggregation",detail=f"{name} R{r} 体長分布・重複・抽出列検査")
            idx,y,b,info,freq,levels = sample(name,r,keys)
            assert shared.setdefault((l,r),info["shared_hash"])==info["shared_hash"]
            draws.append(info)
            frequency.extend(freq)
            dist.extend(levels)
            for key,data in (("draws",draws),("frequency",frequency),("length_mix",dist)):
                if data:
                    table(key,data)
            torch.cuda.empty_cache()
            if not cp(name,r).exists():
                from .phase1210_stream import handoff
                handoff(p,"study",name,r,idx,y,b)
            del y,b
            report = learn(p,name,r,None,idx,j,design)
            if r==1 and name.startswith("W3"):
                twin = "W2-"+l
                prior_draw = next(x for x in draws if x["name"]==twin and x["round"]==1)
                assert all(prior_draw[k]==info[k] for k in ("draws","labels","bodies"))
                a,b = bc.load(cp(twin,1)),bc.load(cp(name,1))
                bc.match({k:a[k] for k in train.STATE},{k:b[k] for k in train.STATE})
                del a,b
            learning.append(report)
            del idx
            p.stage("evaluation",detail=f"{name} 開発50局 R{r}",evaluated=0,total_evaluations=50,
                    trial_steps=r*SIZE,done_trials=j+int(r==3),transitions=(3*j+r)*SIZE,updates=(3*j+r)*UPDATES)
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
    from .phase1210_stream import handoff
    verified = []
    for name in TRIALS:
        file = ROOT/"verified"/(name+".json")
        if not file.exists():
            handoff(p,"verify",name,3,*materialize(name,3))
        row = read(file)
        assert row["checkpoint"]==sha(cp(name,3))
        verified.append(row)
        p.update(evaluated=len(verified))
    table("verified",verified)


def path(split,name,mode,r=3):
    if name.startswith("W0") and split in ("fixed","dev"):
        return prev.path(split,"U2-"+name[-1],mode,3)
    if name.startswith("K2"):
        return prev.path(split,name,mode,r)
    return ROOT/"games"/f"{split}-{name}-{mode}-{r}.json"


def jobs():
    for name in TRIALS:
        for mode in ev.MODES:
            yield "fixed",name,mode
    for m in ALL:
        for l in LABELS:
            for split in SETS:
                yield split,m+"-"+l,"M0"


def evaluate(p):
    execute(p,False)


def recheck(p):
    execute(p,True)
    legacy(p)


def legacy(p):
    p.stage("evaluation",detail="既存U2介入の体長帯再構成",evaluated=0,total_evaluations=1500)
    for i,(l,mode) in enumerate((l,k) for l in LABELS for k in ("M0","M1","M2")):
        name = "W0-"+l
        tag = f"{name} {mode} 介入再集計"
        target = ROOT/"legacy"/(name+"-"+mode+".json")
        prior = read(path("fixed",name,mode))["rows"]
        identity = [sha(cp(name,3)),sha(path("fixed",name,mode))]
        guarded(p)
        if not target.exists():
            current = roll(Policy(model(name,3)),bc.FIXED,mode,p,tag)["rows"]
            for before,after in zip(prior,current,strict=True):
                for field in ("seed","actions","apples","interventions","bands","end_reason","losses"):
                    assert before[field]==after[field]
                bins = after["assists"]
                assert before["assists"]==bins[:-2]+[list(map(sum,zip(*bins[-2:])))]
            save(target,dict(identity=identity,bins=[x["assists"] for x in current]))
        assert read(target)["identity"]==identity
        p.update(evaluated=100*(i+1))


def early(p):
    """Sealed final checkpoints can be evaluated while training cannot fit."""
    from .phase1210 import headroom,reserve
    if headroom()>reserve("study")-1050:
        return
    legacy(p)
    if headroom()<reserve("study")-1500:
        for reload in (False,True):
            execute(p,reload,early_only=True)


def execute(p,reload,early_only=False):
    assert read(ROOT/"design.json")==rows("design")
    title = "全件再照合" if reload else "正式評価"
    p.stage("evaluation",detail=title,evaluated=0,total_evaluations=8500)
    logs = []
    checked = ROOT/"recheck"
    work = list(jobs())
    if early_only:
        work = [job for job in work if cp(job[1],3).exists()]
        p.update(total_evaluations=len(work)*100)
    cost = dict(M0=3,M1=3,M2=113)
    for i,(split,name,mode) in enumerate(work):
        guarded(p)
        tag = f"{title} {split} {name} {mode}"
        p.update(trial=name,seed=LABELS[name[-1]],method=name[:2],detail=tag,
                 remaining_s=sum(cost[t[-1]] for t in work[i:]))
        target = path(split,name,mode)
        assert ROOT in target.parents
        seeds = bc.FIXED if split=="fixed" else SETS[split]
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
        if not early_only:
            print(split,name,mode,score,round(result["seconds"],2),flush=True)
    if early_only:
        return
    assert len(logs)==85
    table("recheck" if reload else "timing",logs)

def frozen(p):
    """Can run with no optimizer/corpus. W2 never uses updated weights."""
    d = partition()
    assert freeze()==rows("design")
    for j,l in enumerate(LABELS):
        name = "W2-"+l
        for r in (1,2,3):
            if (archive(collection(name,r),ROOT)/"stats.json").exists():
                continue
            p.update(trial=name,seed=LABELS[l],method="W2",epoch=r)
            i = 1024*(3*j+r-1)
            guarded(p,256)
            gather(p,name,r,model(name,0),d["train"][i:i+1024])
            gc.collect()
            torch.cuda.empty_cache()
