"""Dynamic routing experiment. Worker processes only import CPU simulator code."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import psutil

from .game import SnakeGame, GameConfig
from .planning import cycle_headings, relative_action
from .phase113_search import START, ORDER, FOUR, WIDTH, anticipate, beam, exact, guarantee
from .progress import Progress

ROOT=Path("outputs/phase11_3")
PUBLIC=Path("docs/phase11_3-results")
DEV=range(1000000,1000010)
SPLITS=dict(fixed=range(2000000,2000100),previous=range(2200000,2200100),new=range(2300000,2300100))
CORE=("B0","B1","B2","HC")
EXTRA=("B3","B4","B5","B6")
TARGETS=[350,370,380,390,393,394,395,396,397]
SPEC=dict(base="df3a4a7b97a97405cf5d7c0a37d386ce8b8dba39",training=False,
    environment="SnakeGrid-v0 20x20, initial length 3, 400 steps without food, R0",
    splits={k:[v.start,v.stop-1] for k,v in SPLITS.items()},pilot=list(DEV),
    modes=dict(B0="P0 + exact at 398",B1="B0 + beam",B2="B1 + guaranteed path at 397",
               B3="B2 width 32",B4="B2 width 64",B5="B2 + limited guarantee at 396",
               B6="B2 with P1",HC="Phase 1 Hamiltonian Cycle"),
    beam="16; stable (distance, Manhattan, action), distinct heads then duplicates, expanded bodies + layer dedup",
    two=100000,three=dict(expanded=8000,meals=24),four=FOUR,targets=TARGETS,
    selection="Development only. Highest throughput at 1, 3, 6 workers. Add candidates in descending wins, score, then speed within 7800s projected evaluation + verification; always select first.",
    bootstrap=dict(seed=113013,unit="paired environment per split",draws=50000,interval=[2.5,97.5]),
    clear_interval="Wilson 95%",success="guaranteed plan for 3/4 cells; win path for 2; food with tail route for beam")


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def save(f,data,*,lock=False):
    from .phase103 import replace_result
    f.parent.mkdir(parents=True,exist_ok=True)
    if lock and f.exists():
        if read(f)!=data:
            raise ValueError(f"Frozen specification changed: {f}")
        return
    tmp=f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    replace_result(tmp,f)


def table(name,rows):
    from .comparison import write_table
    from .phase103 import replace_result
    write_table(ROOT/name,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext),PUBLIC/(name+ext))


def plan(mode,body,d,apple,log,*,capture=None):
    """Return a plan, stopping at this apple unless its replacement is forced."""
    n=len(body)
    if mode=="P0":
        return anticipate(body,d,apple)[0]
    for k in (2,3,4):
        if n!=400-k or (k==4 and mode!="B5") or (k==3 and mode in ("B0","B1")):
            continue
        start=perf_counter()
        if k==2:
            route,status,expanded=exact(body,d,apple)
            result=dict(status=status,expanded=expanded)
        else:
            route,result=guarantee(body,d,apple)
        log.append(dict(kind=f"exact{k}",seconds=perf_counter()-start,**result))
        if route:
            return route
    baseline,status=anticipate(body,d,apple,(0,2,1) if mode=="B6" else ORDER)
    if mode=="B0" or status=="safe":
        return baseline
    start=perf_counter()
    route,count,cut=beam(body,d,apple,WIDTH.get(mode,16),frames=capture)
    log.append(dict(kind="beam",trigger=status,seconds=perf_counter()-start,
                    status="found" if route else "miss",expanded=count,pruned=cut))
    return route or baseline


def play(mode,seed):
    start=perf_counter()
    process=psutil.Process()
    g=SnakeGame(GameConfig(),np.random.default_rng(seed))
    headings=cycle_headings(20,20,START) if mode=="HC" else None
    apples=[int(g.board.argmax())]
    logs=[]
    actions=[]
    decide_s=0.
    while not g.end_reason:
        t=perf_counter()
        if headings:
            x,y=g.snake[0]
            seq=(int(relative_action(g.direction,headings[y*20+x])),)
        else:
            body=tuple(y*20+x for x,y in g.snake)
            log=[]
            seq=plan(mode,body,g.direction,apples[-1],log)
            for e in log:
                logs.append(dict(start=g.steps,length=len(body),duration=len(seq),**e))
        decide_s+=perf_counter()-t
        for a in seq:
            event=g.advance(a)
            actions.append(a)
            if event=="food" and not g.end_reason:
                apples.append(int(g.board.argmax()))
        assert headings or event=="food" or g.end_reason
    memory=process.memory_info()
    return dict(mode=mode,seed=seed,**g.info(),apples=apples,actions="".join(map(str,actions)),logs=logs,
                seconds=perf_counter()-start,decision=decide_s,
                peak_mib=getattr(memory,"peak_wset",memory.rss)/2**20)


def signature(row):
    return {**{k:v for k,v in row.items() if k not in ("logs","seconds","decision","peak_mib")},
            "logs":[{k:v for k,v in x.items() if k!="seconds"} for x in row["logs"]]}


def archive(row):
    if row["mode"]!="B0" or row["seed"] not in (*SPLITS["fixed"],*SPLITS["previous"]):
        return
    f=Path("outputs/phase11_2/trajectories/rule-E")/f"{row['seed']}.npz"
    with np.load(f,allow_pickle=False) as data:
        t=data["trace"]
        assert all(row[k]==v for k,v in json.loads(data["end"].item()).items())
        assert row["actions"]=="".join(map(str,t["action"]))
        assert np.array_equal(t["food"],np.array(row["apples"])[t["length"]-3])


def folder(split,m,seed):
    return ROOT/split/m/f"{seed}.json"


def guarded(p,extra=768):
    from .phase103 import guard
    return guard(p,extra)


def pool_run(pool,tasks,p,consume,workers):
    it=iter(tasks)
    active=set()
    while True:
        # Live workers' resident commitments are already reflected in the reading.
        # The inherited early margin (1536 MiB) covers 6 x 192 MiB of search
        # growth. Keep the additional atomic-save allowance in every batch.
        guarded(p,768)
        while len(active)<workers:
            task=next(it,None)
            if task is None:
                break
            active.add(pool.submit(play,*task))
        if not active:
            return
        done,active=wait(active,timeout=2,return_when=FIRST_COMPLETED)
        for future in done:
            consume(future.result())


def pilot(p):
    from .protocol import load_protocol
    for low,high in load_protocol().settings["seed_ranges_inclusive"].values():
        assert high<2300000 or low>2300099
    PUBLIC.mkdir(exist_ok=True,parents=True)
    save(PUBLIC/"pilot_design.json",SPEC,lock=True)
    p.stage("pilot",detail="開発環境で並列数を比較")
    perf=[]
    ref={}
    for workers in (1,3,6):
        guarded(p,768+192*workers)
        p.update(detail=f"CPU並列 {workers} ・ B2 開発10件")
        results=[]
        with ProcessPoolExecutor(workers) as pool:
            start=perf_counter()
            pool_run(pool,[("B2",s) for s in DEV],p,results.append,workers)
            elapsed=perf_counter()-start
        for r in results:
            assert ref.setdefault(r["seed"],signature(r))==signature(r)
        perf.append(dict(workers=workers,seconds=elapsed,speed=sum(x["steps"] for x in results)/elapsed))
        print(perf[-1],flush=True)
    table("parallel",perf)
    workers=max(perf,key=lambda x:x["speed"])["workers"]
    stats=[]
    with ProcessPoolExecutor(workers) as pool:
        for mode in CORE+EXTRA:
            p.update(detail=f"{mode} 開発10件 {workers}並列")
            start=perf_counter()
            results=[]
            pool_run(pool,[(mode,s) for s in DEV],p,results.append,workers)
            elapsed=perf_counter()-start
            for r in results:
                save(folder("pilot",mode,r["seed"]),r)
            stats.append(dict(mode=mode,n=len(results),seconds=elapsed,score=mean(r["food_eaten"] for r in results),
                wins=sum(r["won"] for r in results),speed=sum(x["steps"] for x in results)/elapsed,
                peak_mib=max(r["peak_mib"] for r in results),estimate=elapsed*60))
            print(stats[-1],flush=True)
    table("pilot",stats)
    modes=list(CORE)
    expected=sum(r["estimate"] for r in stats[:4])
    for r in sorted(stats[4:],key=lambda r:(-r["wins"],-r["score"],-r["speed"])):
        if len(modes)==4 or expected+r["estimate"]<=7800:
            modes.append(r["mode"])
            expected+=r["estimate"]
    design=dict(SPEC,workers=workers,selected=modes,projected_eval_seconds=expected)
    for d in (ROOT,PUBLIC):
        save(d/"design.json",design,lock=True)
    print(workers,modes,expected,flush=True)

def frozen():
    d=read(PUBLIC/"design.json")
    if d!=read(ROOT/"design.json") or any(d[k]!=v for k,v in SPEC.items()):
        raise ValueError("Changed experiment specification")
    return d


def evaluate(p):
    d=frozen()
    workers=d["workers"]
    modes=d["selected"]
    expected={r["mode"]:r["seconds"]/10 for r in read(PUBLIC/"pilot.json")}
    batches=[(check,split,m) for check in (False,True) for split in SPLITS for m in modes]
    times=[]
    total=100*len(batches)
    steps=0
    for check in (False,True):
        guarded(p,768+512*workers)
        with ProcessPoolExecutor(workers) as pool:
            for j,(again,split,m) in enumerate(batches):
                if check!=again:
                    continue
                label=f"{split} {m} "+("再評価" if check else "評価")
                p.stage("evaluation",method="Phase 11.3",trial=label,unit="件",
                        total_trials=len(batches),done_trials=j,trial_steps=0,trial_total=100,
                        total_transitions=total,transitions=j*100,evaluated=min(total//2,j*100),
                        total_evaluations=total//2,detail=label)
                future=sum(expected[k]*100 for _,_,k in batches[j+1:])
                file=ROOT/"batches"/f"{j}.json"
                if file.exists():
                    batch=read(file)
                    assert batch["mode"]==m and batch["split"]==split and batch["check"]==check
                else:
                    start=perf_counter()
                    records=[]
                    def consume(r):
                        f=folder(split,m,r["seed"])
                        archive(r)
                        if check or f.exists():
                            assert signature(read(f))==signature(r),(split,m,r["seed"])
                        else:
                            save(f,r)
                        records.append(r)
                        n=len(records)
                        elapsed=perf_counter()-start
                        count=sum(x["steps"] for x in records)
                        speed=count/elapsed
                        nodes=sum(e["expanded"] for x in records for e in x["logs"])
                        scores=[x["food_eaten"] for x in records]
                        p.update(transitions=j*100+n,trial_steps=n,evaluated=min(total//2,j*100+n),
                                 speed=speed,simulation_steps=steps+count,score=mean(scores),best=max(scores),
                                 remaining_s=future+(100-n)*(elapsed+5*expected[m])/(n+5),
                                 detail=f"{label} {n}/100　{speed:,.0f}手/秒　探索 {nodes/elapsed:,.0f}状態/秒")
                    pending=[]
                    for s in SPLITS[split]:
                        f=folder(split,m,s)
                        if not check and f.exists():
                            consume(read(f))
                        else:
                            pending.append((m,s))
                    pool_run(pool,pending,p,consume,workers)
                    dt=perf_counter()-start
                    assert len(records)==100
                    batch=dict(mode=m,split=split,check=check,seconds=dt,steps=sum(x["steps"] for x in records),
                               avg=mean(r["food_eaten"] for r in records),wins=sum(r["won"] for r in records),
                               expanded=sum(e["expanded"] for x in records for e in x["logs"]))
                    save(file,batch)
                expected[m]=batch["seconds"]/100
                steps+=batch["steps"]
                times.append(batch)
                print(j+1,split,m,check,batch["avg"],batch["wins"],round(batch["seconds"],2),flush=True)
                p.update(done_trials=j+1,transitions=(j+1)*100,trial_steps=100,simulation_steps=steps,
                         evaluated=min(total//2,(j+1)*100))
    table("runtime",times)
    p.update(remaining_s=None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=["pilot","evaluate","analysis","replay"])
    with Progress(ROOT,"11.3",resume=(ROOT/"status.json").exists()) as p:
        for stage in parser.parse_args().stages:
            guarded(p,1536)
            if stage=="pilot":
                pilot(p)
            elif stage=="evaluate":
                evaluate(p)
            elif stage=="analysis":
                from .phase113_analysis import analyze
                analyze(p)
            else:
                from .phase113_media import publish
                publish(p)


if __name__=="__main__":
    main()
