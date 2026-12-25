"""Offline 2 x 2 experiment, using only existing K2 snapshots and J2 labels."""
from functools import partial
from bisect import bisect_right
from time import perf_counter
from statistics import mean
import gc
import psutil
import numpy as np
import torch

from . import phase125_run as old
from .phase125_run import (bc,ev,train,Policy,save,read,guarded,LABELS,digest,
                           replace_result,write_table,sha,network,corpus,
                           TRAIN,UPDATES,BATCH,FIXED,START,SIZE,BANDS,update_batches)
from .phase121_run import Game
from .phase126 import ROOT,PUBLIC,NEW
from .phase126_mix import ALL,TRIALS,materialize,archives,record,stratify


def table(key,rows):
    PUBLIC.mkdir(exist_ok=True,parents=True)
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def rows(key):
    return read(PUBLIC/(key+".json"))


def cp(name,r):
    if not r or name.startswith(("K2","L0")):
        return old.cp("J2-"+name[-1],0 if name.startswith("K2") else r)
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if not r or name.startswith(("K2","L0")):
        return old.model("J2-"+name[-1],0 if name.startswith("K2") else r)
    state = bc.load(cp(name,r))
    assert state["name"]==name and state["round"]==r and state["design"]==rows("design")
    m = network("K2",LABELS[name[-1]])
    m.load_state_dict(state["model"])
    assert bc.weights_id(m)==state["record"]["finish"]
    return m.eval().cuda()


def restore(data,name,r,state,pos):
    if not pos and r==1:
        assert state["block"]==8 and state["impl"]=="K2" and state["name"]=="K2-"+name[-1]
        assert state["design"]==old.prev.design() and state["updates"]==START and not state["pos"]
    else:
        assert state["design"]==rows("design") and state["name"]==name
        assert state["round"]==(r if pos else r-1) and state["batch"]==(pos or UPDATES)
    t = bc.Learner(data,LABELS[name[-1]],256,"bf16",state,factory=partial(network,"K2"))
    bc.match(t.snapshot(),{k:state[k] for k in train.STATE})
    assert all(int(w["step"])==START+(r-1)*UPDATES+pos for w in t.opt.state.values())
    return t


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


def diagnose_ids(key):
    seeds = bc.TRAIN if key=="training" else bc.VALID
    a,offsets = bc.dataset(seeds)
    return a,offsets,stratify(a,0 if key=="training" else 1)


def audit(p):
    p.stage("aggregation",detail="Phase 12.5 指標・採用ラベル照合",evaluated=0,total_evaluations=15)
    assert read(ROOT/"preflight.json")["matches"]==[]
    for prior in (bc.DEV,bc.FIXED,old.NEW,old.prev.NEW,old.prev.PROBE,old.partition()["train"]):
        assert not set(NEW).intersection(prior)
    checks = []
    for split,mode,m,score in (("fixed","M0","K2",46.912),("fixed","M0","J0",49.032),
            ("fixed","M0","J1",51.758),("fixed","M0","J2",52.196),("new","M0","J2",52.822),
            ("fixed","M1","J2",57.532),("fixed","M2","J2",357.430)):
        values = {}
        for l in LABELS:
            guarded(p,0)
            g = read(old.path(split,m+"-"+l,mode))["rows"]
            assert [x["seed"] for x in g]==list(old.NEW if split=="new" else bc.FIXED)
            values[l] = mean(x["food_eaten"] for x in g)
        assert round(mean(values.values()),3)==score
        if (split,mode,m)==("fixed","M0","J2"):
            assert list(values.values())==[49.86,50.87,53.04,52.8,54.41]
        checks.append(dict(split=split,mode=mode,method=m,score=score,**values))
    table("baseline",checks)
    c = [x for x in old.rows("collections") if x["key"].startswith("J2")]
    assert sum(x["collected"] for x in c)==490988 and sum(x["valid"] for x in c)==446072
    for i,x in enumerate(c,1):
        target = old.ROOT/"collections"/x["key"]
        old.validate_archive(target,x)
        assert x["identity"]==bc.weights_id(old.model(x["key"][:4],int(x["key"][-1])-1))
        p.update(evaluated=i,detail=x["key"]+" 入力と収集元照合")
    table("source",c)
    info,freq,bands = [],[],[]
    for l in LABELS:
        for r in (1,2,3):
            guarded(p,0)
            pair = {}
            for m in ALL:
                name = m+"-"+l
                p.update(detail=f"{name} R{r} 由来・反復・抽出SHA-256照合")
                idx,y,b,sizes = materialize(name,r)
                summary,dist,levels = record(name,r,idx,y,b,sizes)
                assert not summary["shortage"]
                info.append(summary)
                freq.extend(dist)
                bands.extend(levels)
                pair[m] = idx
            for a,b in (("L0","L1"),("L2","L3")):
                assert np.array_equal(pair[a][:,248:],pair[b][:,248:])
            if r==1:
                assert np.array_equal(pair["L0"],pair["L2"]) and np.array_equal(pair["L1"],pair["L3"])
    assert sum(x["latest"] for x in info if x["name"][:2]=="L0" and x["round"]==3)==54451
    table("draws",info)
    table("frequency",freq)
    table("length_mix",bands)
    samples = []
    for key in ("training","validation"):
        guarded(p,800)
        a,offsets,idx = diagnose_ids(key)
        samples.append(dict(source=key,n=len(a),sample=len(idx),data=digest(a),ids=digest(idx)))
        np.save(ROOT/(key+".npy"),idx)
        del a,offsets
    table("samples",samples)


def mix(base,name,r):
    idx,y,b,_ = materialize(name,r)
    saved = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
    assert saved["draws"]==digest(idx)
    data = replace_suffix(base,y,b)
    assert idx.min()>=0 and idx.max()<data.n
    return data,idx,saved


def replace_suffix(data,labels,coords):
    """One live round per worker. Retain the immutable base only once on GPU."""
    if not hasattr(data,"prefix"):
        data.prefix = len(data.heads),len(data.meta)
        if not data.heads.is_cuda:
            # CPU tensors may alias NumPy storage which cannot be extended.
            data.heads = data.heads.clone()
            data.meta = data.meta.clone()
    h,n = data.prefix
    end = np.cumsum(labels["length"],dtype=np.int32)+h-1
    assert end[-1]+1==h+len(coords)
    meta = np.column_stack([end]+[labels[k] for k in ("length","food","face","hunger","act")])
    data.heads.resize_(h+len(coords))
    data.meta.resize_(n+len(labels),6)
    data.heads[h:].copy_(torch.from_numpy(coords.astype(np.int32)))
    data.meta[n:].copy_(torch.from_numpy(meta.astype(np.int32)))
    data.n = len(data.meta)
    if data.heads.is_cuda:
        torch.cuda.empty_cache()
    return data


@torch.inference_mode()
def inference_time(net,data,n):
    ids = torch.arange(n,device="cuda",dtype=torch.int32)
    def show(i):
        return net(data.decode(ids+i*n)[0])
    values = show(0)
    assert torch.isfinite(values).all()
    elapsed = bc.timed(show,48,True)
    return dict(batch=n,forward_ms=elapsed*1000,per_second=n/elapsed,
                logit_min=float(values.min()),logit_max=float(values.max()),**bc.resources("cuda"))


def pilot(p):
    p.stage("pilot",detail="K2-A 独立復元・J2-A 初回再計算",evaluated=0,total_evaluations=4096)
    psutil.cpu_percent()
    base,n = corpus(p)
    assert n==FIXED
    data,idx,_ = mix(base,"L2-A",1)
    state = bc.load(cp("L2-A",0))
    t = restore(data,"L2-A",1,state,0)
    assert sum(x.numel() for x in t.model.parameters())==272675
    speeds = [inference_time(t.model,data,k) for k in (256,512,1024)]
    table("batches",speeds)
    ids = torch.from_numpy(idx).cuda()
    first = bc.timed(lambda i:t.run(ids[i]),256,True)
    target = ROOT/"pilot.pt"
    bc.save_pt(target,t.snapshot())
    other = bc.Learner(data,1729,BATCH,"bf16",bc.load(target),factory=partial(network,"K2"))
    for x in ids[256:512]:
        t.run(x)
        other.run(x)
    bc.match(t.snapshot(),other.snapshot())
    del other
    start = perf_counter()
    for i in range(512,UPDATES):
        t.run(ids[i])
        if not (i+1)%256:
            torch.cuda.synchronize()
            guarded(p)
            elapsed = perf_counter()-start
            p.update(evaluated=i+1,remaining_s=(UPDATES-i-1)*elapsed/(i+1-512),speed=(i+1-512)/elapsed)
    seconds = perf_counter()-start
    goal = bc.load(cp("L0-A",1))
    bc.match(t.snapshot(),{k:goal[k] for k in train.STATE})
    assert digest(idx)==goal["indices"] and torch.isfinite(t.stats).all()
    stats = dict(steps=UPDATES,target=goal["indices"],warm_ms=1000*first,update_ms=1000*seconds/3584,
                 loss=float(t.stats[0]/SIZE),grad=float(t.stats[1]/UPDATES),
                 cpu_pct=psutil.cpu_percent(),**bc.resources("cuda"))
    table("pilot",[stats])
    print(stats,flush=True)
    p.wait("試験とJ2再現完了","時間報告後に正式実行")


def freeze():
    batch = max(rows("batches"),key=lambda x:x["per_second"])["batch"]
    d = dict(base="80cc3ceeff96277fc1240c9d222d73f2f47fafc0",prior=sha(old.PUBLIC/"design.json"),
             training="offline J2 only, K2 + original Adam, 3 x 4096 x 256",
             source=old.rows("design"),sources=sha(PUBLIC/"source.json"),seeds=LABELS,
             methods=list(ALL),trials=TRIALS,budget=45*SIZE,draws=sha(PUBLIC/"draws.json"),
             samples=rows("samples"),diagnostic_batch=batch,diagnostic="100k train, 100k validation + all final, length x action",
             fixed=list(bc.FIXED),new=list(NEW),dev=list(bc.DEV),modes=list(ev.MODES),
             mixing="240 common + 8 or 16 J2. L2/L3 latest 75% from R2. Cap 8. Unfillable slots keep fixed row.",
             primary="R3 M0. 5^5 exact paired resamples. L1-L0 L2-L0 L3-L0, main effects and interaction")
    for folder in (PUBLIC,ROOT):
        save(folder/"design.json",d,lock=True)
    return d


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


def study(p):
    design = freeze()
    p.stage("aggregation",total_trials=15,unit="標本",total_transitions=45*SIZE,detail="元教師・固定データ復元")
    base,n = corpus(p)
    assert n==FIXED
    learning,paired,dev = [],[],[]
    for j,name in enumerate(TRIALS):
        l = name[-1]
        for r in range(1,4):
            guarded(p)
            data,idx,_ = mix(base,name,r)
            report = learn(p,name,r,data,idx,j,design)
            learning.append(report)
            del data,idx
            if r==1 and name[:2] in ("L2","L3"):
                ref = ("L0-" if name.startswith("L2") else "L1-")+l
                left,right = (bc.load(cp(x,1)) for x in (name,ref))
                for k in (*train.STATE,"indices"):
                    bc.match(left[k],right[k])
                paired.append(dict(name=name,reference=ref,model=report["finish"],draws=left["indices"],
                                   adam=True,random=True))
                table("first_pair",paired)
                del left,right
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
    assert len(learning)==45 and len(paired)==10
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
    if name.startswith("L0") and split in ("fixed","dev"):
        return old.path(split,"J2-"+name[-1],mode,r)
    if name.startswith("K2") and split=="fixed":
        return old.path(split,name,mode)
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
    # J2's earlier intervention bins cross the 60 and 80 boundaries. Replay
    # the frozen model to recover the exact counts in the new bins.
    p.stage("evaluation",detail="既存J2介入の体長帯再構成",evaluated=0,total_evaluations=1000)
    for i,(l,mode) in enumerate((l,k) for l in LABELS for k in ("M1","M2")):
        name = "L0-"+l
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
