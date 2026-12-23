"""Phase 11.0. Frozen afterstate policies with conditional static tail-path preservation."""
import argparse
import csv
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from . import phase105, phase106, phase109
from .afterstate import candidates, OrderObservation, Scorer
from .comparison import write_table
from .phase103 import guard, load_protocol, read, replace_result
from .phase106 import decide, reset_history, SEEDS, space, visit
from .phase109_eval import records as archived
from .phase3 import configure
from .progress import Progress
from .training import resources

ROOT = Path("outputs/phase11_0")
PUBLIC = Path("docs/phase11_0-results")
METHODS = ("AS1","AS2")
NAMES = {**phase105.NAMES, **phase109.NAMES}
MODES = tuple(f"F{f}-E{e}" for f in (0,3) for e in range(4))
ONCE = tuple(k+"-once" for k in MODES if not k.endswith("E0"))
ALL = MODES+ONCE
TRACE = np.dtype(phase106.TRACE.descr + [
    ("area","3u2"),("path","3?"),("fragment","3?"),("size","3u2"),
    ("hunger","u2"),("distance","u1"),("base","u1"),("locked","?")])
BOOT = dict(seed=110010,draws=50000,unit="paired training seed",percentiles=[2.5,97.5])
REACH = [30,40,50,60,70,80,90,100,120,150,200]
EDGES = [.25,.5,.75,1.,1.5,2.]
PLAN = dict(base="8c6de8d0e90e3e44ad40ca23b61d3861339810f8", training=False,
    experimental="Exploratory: hypothesis and comparisons use the same fixed seeds",
    models_at=4000000,trial_seeds=NAMES,environment=[20,20,3,400],fixed=[SEEDS.start,SEEDS.stop-1],
    modes=list(MODES),episodes=8000,verified_references=2000,new=6000,
    primary="Within each family F3-E3 minus F3-E0 through termination, all lengths",
    secondary="F0 and F3 E1/E2/E3 minus E0 and each other, F3 minus F0 changes, AS2 minus AS1 changes",
    rule="phase106.space before and after each deterministic move before food draw; exclude head and body from A",
    F0="raw Q",F3="phase106 F1 then F2; lock food on repeat, rank alternatives by bounded Q",
    E0="unchanged", E1="intact to lost, not terminal, any safe preserving alternative, maximize Q once",
    E2="E1 and A<L on baseline candidate", E3="E2 and not eating",
    ties="straight, left, right", bootstrap=BOOT,reach=REACH,ratio_edges=EDGES,
    compare="first intervention only then original baseline through termination, including repeat history",
    matching="normal vs loss pre-action on E0, exact length, Manhattan distance, number safe. Weight by minimum counts per cell. Same support rule for small vs large first E1 switches.",
    spatial="align exact pre-action length across E0-3 per family and F, minimum step count; match recovery per loss count",
    cycles="ordered body, direction and food repeat since last food; paired by trial and environment seed",
    intervention="survival and food from changed step included, episode delta counted once",
    pilot="AS1-A and AS2-A first 4 development seeds; excluded from formal data")


def table(key,rows):
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def prior():
    """Rebuild contrasts from raw matched triples, without the earlier analysis code."""
    groups=defaultdict(list)
    with (phase109.PUBLIC/"before_loss.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            groups[r["trial"],int(r["seed"]),int(r["start"])].append(r)
    assert len(groups)==434
    pools=defaultdict(list)
    for (trial,seed,i),rows in sorted(groups.items()):
        assert sorted(int(x["action"]) for x in rows)==[0,1,2]
        a,=[x for x in rows if x["actual"]=="True"]
        b,=[x for x in rows if x["preserving"]=="True"]
        assert b is max((x for x in rows if x!=a and x["tail_after"]=="True"),
                        key=lambda x:(float(x["q"]),-int(x["action"])))
        small=int(a["free_after"])<int(a["loss_length"])
        ate=int(a["length"])!=int(a["loss_length"])
        row=dict(trial=trial,seed=seed,start=i,life=int(b["life"])-int(a["life"]),
                 score=int(b["gain"])-int(a["gain"]))
        for key in ["all","small" if small else "large"]+(["small_move"] if small and not ate else []):
            pools[trial[:3],key].append(row)
    result=[]
    for (method,key),rows in sorted(pools.items()):
        first={}
        for r in rows:
            first.setdefault((r["trial"],r["seed"]),r)
        for subset,g in (("events",rows),("first",list(first.values()))):
            result.append(dict(method=method,group=key,subset=subset,n=len(g),
                life=mean(x["life"] for x in g),score=mean(x["score"] for x in g),
                up=sum(x["score"]>0 for x in g),down=sum(x["score"]<0 for x in g)))
    expected=[(117,-2.735,-.897),(124,62.056,1.661),(115,61.826,1.791),
              (99,5.263,-.535),(94,59.372,1.543),(89,61.843,1.719)]
    assert [(r["n"],round(r["life"],3),round(r["score"],3)) for r in result
            if r["subset"]=="events" and r["group"]!="all"]==expected
    assert [(r["up"],r["down"]) for r in result if r["subset"]=="events" and
            r["group"]=="small_move"]==[(89,8),(67,1)]
    return result


def freeze():
    hashes={}
    for name in NAMES:
        run=phase105.RUN if name.startswith("AS1") else phase109.RUN
        path=run.root/name/"models/model-4000000.pt"
        hashes[path.as_posix()]=sha256(path.read_bytes()).hexdigest()
    assert list(load_protocol().seeds("comparison"))==list(SEEDS)
    spec=dict(PLAN,hashes=hashes,protocol=load_protocol().settings)
    for directory in (ROOT,PUBLIC):
        directory.mkdir(exist_ok=True,parents=True)
        dest=directory/"design.json"
        if dest.exists():
            if read(dest)!=spec:
                raise ValueError("Protocol or model changed")
        else:
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8")
            replace_result(tmp,dest)


def geometry(body,bs):
    """Static space on pre-draw successors. A collision leaves the board unchanged."""
    results=[]
    for b in bs:
        if b.reward<0:
            moved=body
        else:
            moved=(int(b.planes[0].argmax()),)+(body if b.reward else body[:-1])
        results.append((*space(moved),len(moved)))
    return tuple(zip(*results))


def choose(e,base,locked,tail,rewards,terminal,q,areas,paths,sizes):
    if not e or locked or not tail or terminal[base] or rewards[base]<0 or paths[base]:
        return base
    if e>=2 and areas[base]>=sizes[base]:
        return base
    if e==3 and rewards[base]==1:
        return base
    eligible=(a for a in range(3) if rewards[a]>=0 and paths[a])
    return max(eligible,key=lambda a:q[a],default=base)


def paths(env,seed,scorer,modes=ALL):
    """Fork the simulator and repeat history only on an action disagreement."""
    completed={}
    def walk(obs,active,seen,rows):
        while True:
            game=env.unwrapped._game
            body=tuple(y*20+x for x,y in game.snake)
            head=body[0]
            food=int(obs[2].argmax())
            origin=visit(seen,body,game.direction,food,game.steps)
            bs=candidates(obs,game.steps_without_food)
            decisions,vals=decide(bs,scorer.infer(bs),origin>=0)
            rewards,terminal=vals[4:6]
            geo=geometry(body,bs)
            current=space(body)
            dist=abs(head%20-food%20)+abs(head//20-food//20)
            shared=(origin,len(body),*current,*geo,game.steps_without_food,dist)
            groups=defaultdict(dict)
            for key,e in active.items():
                f=int(key[1])
                base=decisions[f]
                locked=bool(f and origin>=0 and rewards[base]==1)
                a=choose(e,base,locked,current[1],rewards,terminal,vals[3 if f else 1],geo[0],geo[1],geo[3])
                groups[a][key]=0 if a!=base and key.endswith("once") else e
            split=len(groups)>1
            for a,subset in groups.items():
                if split:
                    env.unwrapped._game=deepcopy(game)
                history=seen.copy() if split else seen
                prefix=rows.copy() if split else rows
                prefix.append((*vals,a,*shared))
                nxt,r,done,cut,info=env.step(a)
                assert (r,done,cut)==(bs[a].reward,bs[a].terminated,bs[a].truncated)
                reset_history(history,r,done or cut)
                if done or cut:
                    t=np.array([(*x,0,False) for x in prefix],dtype=TRACE)
                    for f in (0,3):
                        keys=[k for k in subset if int(k[1])==f]
                        if not keys:
                            continue
                        arr=t.copy()
                        arr["base"]=arr["bounded" if f else "raw"]
                        if f:
                            locked=(arr["origin"]>=0)&(arr["reward"]==1).any(1)
                            arr["locked"]=locked
                            arr["base"][locked]=arr["reward"][locked].argmax(1)
                        for k in keys:
                            completed[k]=(arr,info)
                elif split:
                    walk(nxt,subset,history,prefix)
                else:
                    obs,active=nxt,subset
            if split or done or cut:
                return
    walk(env.reset(seed=seed)[0],{k:int(k[4]) for k in modes},{},[])
    return completed


def model(name):
    run=phase105.RUN if name.startswith("AS1") else phase109.RUN
    return Scorer(run.load(name,4000000),"cuda")


def audit(data,name,seed):
    legacy=archived(4,name,seed)
    for f in ("F0","F3"):
        tr,end=legacy[f]
        current,actual=data[f+"-E0"]
        assert actual==end
        for field in phase106.TRACE.names:
            assert np.array_equal(current[field],tr[field]),(name,seed,f,field)
        for e in range(1,4):
            k=f+"-E"+str(e)
            full=data[k][0]
            single=data[k+"-once"][0]
            changes=np.flatnonzero(full["action"]!=full["base"])
            once=np.flatnonzero(single["action"]!=single["base"])
            assert np.array_equal(once,changes[:1])
            i=int(changes[0]) if changes.size else len(tr)
            assert np.array_equal(full[:i],current[:i]) and np.array_equal(full[:i+1],single[:i+1])


def record(name,seed):
    return ROOT/name/f"{seed}.npz"


def records(name,seed,modes=ALL):
    with np.load(record(name,seed),allow_pickle=False) as z:
        ends=json.loads(z["ends"].item())
        return {k:(z[k],ends[k]) for k in modes}


def save_or_check(name,seed,data,verify):
    path=record(name,seed)
    if verify or path.exists():
        for k,(tr,end) in records(name,seed).items():
            assert data[k][1]==end and np.array_equal(data[k][0],tr),(name,seed,k)
    else:
        path.parent.mkdir(exist_ok=True)
        temp=path.with_suffix(".part")
        with temp.open("wb") as stream:
            np.savez(stream,ends=json.dumps({k:data[k][1] for k in ALL}),**{k:data[k][0] for k in ALL})
        replace_result(temp,path)


def pilot(p):
    p.stage("pilot",detail="開発seedで共通軌跡の処理時間とメモリ測定")
    table("historical",prior())
    timings=[]
    for name in ("AS1-A","AS2-A"):
        scorer=model(name)
        with OrderObservation(load_protocol().make_env()) as env:
            for seed in list(load_protocol().seeds("development"))[:4]:
                guard(p,768)
                start=perf_counter()
                data=paths(env,seed,scorer)
                elapsed=perf_counter()-start
                timings.append(dict(trial=name,seed=seed,seconds=elapsed,**resources("cuda")))
                if seed==1000000:
                    for k in MODES:
                        t,end=paths(env,seed,scorer,(k,))[k]
                        assert np.array_equal(t,data[k][0]) and end==data[k][1]
        del scorer
    table("pilot",timings)
    print("pilot seconds/group",mean(r["seconds"] for r in timings),flush=True)


def evaluate(p):
    rows=[]
    estimate=mean(r["seconds"] for r in read(PUBLIC/"pilot.json"))
    for repeat in (False,True):
        for j,(name,training_seed) in enumerate(NAMES.items()):
            index=10*int(repeat)+j
            desc="再照合" if repeat else "固定評価"
            p.stage("evaluation",trial=name,seed=training_seed,trial_steps=0,trial_total=800,
                    method="退路維持・固定評価と再現検証",unit="件",transitions=index*800,
                    total_transitions=16000,done_trials=index,total_trials=20,
                    total_evaluations=8000,detail=f"{name} {desc} モデル再読込")
            guard(p,1024)
            scorer=model(name)
            started=perf_counter()
            low=float("inf")
            with OrderObservation(load_protocol().make_env()) as env:
                for i,seed in enumerate(SEEDS,1):
                    low=min(low,guard(p,768))
                    result=paths(env,seed,scorer)
                    audit(result,name,seed)
                    save_or_check(name,seed,result,repeat)
                    n=index*100+i
                    speed=i*8/(perf_counter()-started)
                    estimate=.9*estimate+.1*(8/speed)
                    p.update(evaluated=min(n*8,8000),transitions=n*8,trial_steps=i*8,speed=speed,
                             score=result["F3-E3"][1]["food_eaten"],remaining_s=(2000-n)*estimate+270,
                             detail=f"{desc} {name} {i}/100組・初回のみの分岐も照合")
            seconds=perf_counter()-started
            rows.append(dict(trial=name,verify=repeat,seconds=seconds,episodes=800,first_only=600,
                             speed=800/seconds,min_commit=low,**resources("cuda")))
            del scorer
            print(name,desc,seconds,flush=True)
        freeze()
    table("runtime",rows)
    p.update(done_trials=20)
    (ROOT/"verified.json").write_text(json.dumps(dict(new=6000,baseline=2000,once=6000)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=["pilot","evaluate","analysis","replay"])
    with Progress(ROOT,"11.0",resume=(ROOT/"status.json").exists()) as p:
        guard(p,3200)
        freeze()
        for stage in parser.parse_args().stages:
            if stage in ("pilot","evaluate"):
                with configure("cuda",1):
                    (pilot if stage=="pilot" else evaluate)(p)
            elif stage=="analysis":
                from .phase110_analysis import analyze
                analyze(p)
            else:
                from .phase110_media import publish
                publish(p)


if __name__=="__main__":
    main()
