"""Measure each archived endpoint without consulting the teacher."""
import gc
from bisect import bisect_right
from time import perf_counter
from statistics import mean
import numpy as np
from .phase130_tasks import (ROOT,NEW,TRIALS,SEEDS,MARKS,BANDS,table,read,cp,archive,stage,sha,guarded)
from .phase130_train import model,load,same,STATE
from .phase130_model import DEPTH,PARAMS
from .phase1210_run import Game,Policy,bc
from .phase121_run import LOW
from .phase113 import save


class Track(Game):
    def __init__(self,seed,capture=False):
        super().__init__(seed,capture)
        self.first["diff"]=(None,)*4
        self.assists=[[0,0,0] for _ in BANDS]

    def advance(self,mode,scores):
        span=self.assists[bisect_right(BANDS,len(self.body))-1]
        span[0]+=1
        old=self.interventions
        if mode!="M0":
            ref=self.spans[bisect_right(LOW,len(self.body))-1]
            before=ref[1]
        super().advance(mode,scores)
        if self.interventions!=old:
            span[1 if ref[1]!=before else 2]+=1

    def result(self):
        row=super().result()
        assert list(map(sum,zip(*self.assists)))==[row["steps"],row["immediate"],row["retreat"]]
        return dict(**row,assists=self.assists)


def run_games(net,seeds,mode,p,tag,capture=()):
    agent=Policy(net)
    games=[Track(s,s in capture) for s in seeds]
    active=games
    start=perf_counter()
    tick=cost=steps=0
    while active:
        if tick%500==0:
            guarded(p)
            p.update(detail=f"{tag} {tick}手 残{len(active)}局",speed=steps/max(.001,perf_counter()-start))
        clock=perf_counter()
        y=agent(active)
        cost+=perf_counter()-clock
        assert np.isfinite(y).all()
        for a,s in zip(active,y,strict=True):
            a.advance(mode,s)
        steps+=len(active)
        active=[g for g in active if not g.g.end_reason]
        tick+=1
    return dict(rows=[g.result() for g in games],seconds=perf_counter()-start,forward=cost,steps=steps)


def legacy(name,i,split):
    src=archive(name[-1],i)
    tag=src.parent.name
    if i<=8:
        key=f"{i}-{split}-{tag}-M0"
    else:
        key=f"{split}-{tag}-M0-{i-MARKS[stage(i)-2]}"
    return src.parents[1]/"games"/(key+".json")


def old_results(name,i,split,games):
    target=legacy(name,i,split)
    if name[:2]!="X0" or not target.exists():
        return {}
    previous=read(target)["rows"]
    assert [x["seed"] for x in previous]==[x["seed"] for x in games]
    return dict(legacy_score=mean(x["food_eaten"] for x in previous),
             exact_games=sum(a["actions"]==b["actions"] for a,b in zip(previous,games)))


def dev(p,name,block):
    i=int(block)
    j=TRIALS.index(name)
    tag=f"{name} 第{stage(i)}段階 開発"
    p.stage("evaluation",detail=tag,total_evaluations=8500,evaluated=(j*17+i-1)*50)
    current=load(name,i)
    result=run_games(model(name,i),bc.DEV,"M0",p,tag)
    score=mean(g["food_eaten"] for g in result["rows"])
    record=dict(**current["record"],score=score,eval_s=result["seconds"],
                **old_results(name,i,"dev",result["rows"]))
    if name.startswith("X0"):
        original=bc.load(archive(name[-1],i))
        record.update({k:same(original[k],current[k]) for k in STATE})
    save(ROOT/name/f"dev-{i:02d}.json",dict(**result,record=record))
    print(name,i,score,record.get("model"),flush=True)
    p.update(evaluated=(j*17+i)*50,score=score,done_trials=j+int(i==17))
    if i==17 and j==9:
        p.stage("trained",detail="全10試行学習完了・照合へ")


def jobs():
    for name in TRIALS:
        for i in MARKS[1:-1]:
            yield name,i,"fixed","M0"
        for mode in ("M0","M1","M2"):
            yield name,17,"fixed",mode
        for split in ("newA","newB"):
            yield name,17,split,"M0"


def path(name,i,split,mode):
    return ROOT/"games"/f"{name}-{i}-{split}-{mode}.json"


def evaluate(p):
    from .phase130_tasks import UPDATES
    learning=[]
    for n in TRIALS:
        for i in range(1,18):
            rec=read(ROOT/n/f"dev-{i:02d}.json")["record"]
            if type(rec["adam"]) is bool:
                rec["adam_exact"]=rec.pop("adam")
            rec["adam"]=sum(UPDATES[:i])
            learning.append(rec)
    table("learning",learning)
    table("verified",[read(ROOT/n/"verified.json") for n in TRIALS])
    execute(p,False)


def recheck(p):
    execute(p,True)


def execute(p,reload):
    title="再読込照合" if reload else "正式評価"
    p.stage("evaluation",detail=title,evaluated=0,total_evaluations=8000)
    work=list(jobs())
    logs=[]
    speeds={"M0":5,"M1":6,"M2":130}
    for j,(name,i,s,m) in enumerate(work):
        guarded(p)
        tag=f"{title} {s} {name} 第{stage(i)}段階 {m}"
        method=name[:2]
        p.update(trial=name,seed=SEEDS[name[-1]],method=f"{method} {DEPTH[method]}段 {PARAMS[method]:,}",
                 detail=tag,remaining_s=sum(speeds[t[-1]] for t in work[j:]))
        f=path(name,i,s,m)
        cache=ROOT/"recheck"/f.name
        seeds={"fixed":bc.FIXED,"newA":NEW[:100],"newB":NEW[100:]}[s]
        identity=sha(cp(name,i))
        if reload and cache.exists():
            cached=read(cache)
            assert cached["expected"]==sha(f) and cached["result"]["weights"]==identity
            logs.append(cached["result"])
            p.update(evaluated=len(logs)*100)
            continue
        if not reload and f.exists():
            result=read(f)
            assert result["weights"]==identity
        else:
            result=run_games(model(name,i),seeds,m,p,tag)
            result["weights"]=identity
            gc.collect()
            if reload:
                assert result["rows"]==read(f)["rows"]
            else:
                save(f,result)
        games=result["rows"]
        assert [g["seed"] for g in games]==list(seeds)
        score=mean(g["food_eaten"] for g in games)
        log=dict(name=name,block=i,stage=stage(i),split=s,mode=m,score=score,episodes=len(games),
                 weights=identity,seconds=result["seconds"],forward=result["forward"],steps=result["steps"])
        if s=="fixed" and m=="M0":
            log.update(old_results(name,i,s,games))
        logs.append(log)
        if reload:
            save(cache,dict(result=log,expected=sha(f)))
        speeds[m]=result["seconds"]
        print(tag,score,flush=True)
        p.update(evaluated=len(logs)*100,score=score)
    assert len(logs)==80
    table("recheck" if reload else "timing",logs)
