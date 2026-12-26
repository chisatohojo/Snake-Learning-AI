"""K2 continuation with paired replay and offline teacher expansion."""
from functools import partial
from bisect import bisect_right
from time import perf_counter
from statistics import mean
import gc
import psutil
import numpy as np
import torch

from . import phase126_run as old
from .phase125_run import (bc,ev,train,Policy,save,read,guarded,LABELS,digest,
                           replace_result,write_table,sha,network,corpus,
                           TRAIN,UPDATES,BATCH,FIXED,START,SIZE,update_batches)
from .phase121_run import Game
from .phase127 import ROOT,PUBLIC,NEW
from .phase127_data import ALL,TRIALS,BANDS,rows,table,LAGS,RESERVE,LIMIT
from .phase127_mix import materialize,audit,width_for


def cp(name,r):
    if not r or name.startswith(("K2","T0")):
        return old.cp("L1-"+name[-1],0 if name.startswith("K2") else r)
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if not r or name.startswith(("K2","T0")):
        return old.model("L1-"+name[-1],0 if name.startswith("K2") else r)
    state = bc.load(cp(name,r))
    assert state["name"]==name and state["round"]==r and state["design"]==rows("design")
    m = network("K2",LABELS[name[-1]])
    m.load_state_dict(state["model"])
    assert bc.weights_id(m)==state["record"]["finish"]
    return m.eval().cuda()


def restore(data,name,r,state,pos):
    if not pos and r==1:
        assert state["block"]==8 and state["impl"]=="K2" and state["name"]=="K2-"+name[-1]
        assert state["design"]==old.old.prev.design() and state["updates"]==START and not state["pos"]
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
    p.stage("pilot",detail="K2-A 独立復元・独立シャッフルと復元",evaluated=0,total_evaluations=4096)
    psutil.cpu_percent()
    base,n = corpus(p)
    assert n==FIXED
    data,idx,_ = mix(base,"T1-A",1)
    state = bc.load(cp("T1-A",0))
    t = restore(data,"T1-A",1,state,0)
    assert sum(x.numel() for x in t.model.parameters())==272675
    speeds = [inference_time(t.model,data,k) for k in (256,512,1024)]
    table("batches",speeds)
    ids = torch.from_numpy(idx[np.random.default_rng(12700).permutation(UPDATES)]).cuda()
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
    assert torch.isfinite(t.stats).all()
    example = roll(Policy(t.model.eval()),bc.DEV,"M0",p,"pilot",measure=False)
    stats = dict(steps=UPDATES,dev_seconds=example["seconds"],dev_steps=example["steps"],warm_ms=1000*first,update_ms=1000*seconds/3584,
                 loss=float(t.stats[0]/SIZE),grad=float(t.stats[1]/UPDATES),
                 cpu_pct=psutil.cpu_percent(),**bc.resources("cuda"))
    table("pilot",[stats])
    print(stats,flush=True)
    p.update(detail='独立パイロットと復元照合完了')


def freeze():
    batch = max(rows("batches"),key=lambda x:x["per_second"])["batch"]
    d = dict(base="f984e567899391905f6a334100bd618fb875d9eb",prior=sha(old.PUBLIC/"design.json"),
             training="offline J2 + B2 relabelled prefixes, K2 + original Adam, 3 x 4096 x 256",
             source=old.rows("design"),sources=sha(PUBLIC/"source.json"),seeds=LABELS,
             methods=list(ALL),trials=TRIALS,budget=45*SIZE,draws=sha(PUBLIC/"draws.json"),
             samples=rows("samples"),diagnostic_batch=batch,diagnostic="100k train, 100k validation + all final, length x action",
             fixed=list(bc.FIXED),new=list(NEW),dev=list(bc.DEV),modes=list(ev.MODES),
             mixing="240 common + (16-width) shared J2 + width B2. Cap 8, distinct batches.",
             width=width_for(rows("collections")),lags=list(LAGS),reserved=RESERVE,limit=LIMIT,
             selection=["T1 uniform","T2 >=60 episode-balanced","T3 >=60 before loss/trap, mixed first"],
             collections=sha(PUBLIC/"collections.json"),bands=list(BANDS),
             primary="R3 M0 T3-T2; secondary T1-T0 T2-T1 T3-T0. 3125 paired draws.")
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
    learning,dev = [],[]
    for j,name in enumerate(TRIALS):
        for r in range(1,4):
            guarded(p)
            data,idx,_ = mix(base,name,r)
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
    if name.startswith("T0") and split in ("fixed","dev"):
        return old.path(split,"L1-"+name[-1],mode,r)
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
        name = "T0-"+l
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
