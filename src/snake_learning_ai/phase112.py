"""Phase 11.2. Frozen inference, paired priority experiment and exact endgame."""
import argparse
from contextlib import nullcontext
from collections import deque
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
import tracemalloc

import numpy as np

from . import phase111 as old
from .comparison import write_table
from .game import GameConfig, SnakeGame
from .phase103 import guard, read, replace_result
from .phase111 import (BITS, DT, FULL, INF, NAMES, SEEDS, TURNS, branches, choose,
                       configure, decide, field, model, moves, successors, visit)
from .progress import Progress
from .training import resources

ROOT = Path("outputs/phase11_2")
PUBLIC = Path("docs/phase11_2-results")
NEW = range(2200000, 2200100)
ORDER = dict(P0=(0,1,2), P1=(0,2,1), P2=(1,0,2), P3=(2,0,1), P4=(1,2,0), P5=(2,1,0))
TRIALS = tuple(NAMES)
PILOT = range(1000000,1000003)
BANDS = [3,30,50,100,150,200,250,300,325,350,375,390,398]
PLAN = dict(base="b35111a4a1ecfe7680731e826e5c81c69f9d5b8f", training=False,
    frozen=old.read(old.PUBLIC/"design.json"), fixed=[SEEDS.start,SEEDS.stop-1],
    extra=[NEW.start,NEW.stop-1], pilot=list(PILOT), order=ORDER, bands=BANDS,
    inheritance="phase111 G3/G4 including clear > repeat food. H00=P0=G4, H11=G3",
    factors=["finite shortest ties: fixed or bounded Q","infinite/empty: fixed or G0"],
    P="fixed priority for ties and fallback, straight if all collide",
    skip="irrelevant NN or sole preserving fallback with current escape intact",
    primary="score; H10-H00, H01-H00, H11-H01, H11-H10, H11-H10-H01+H00",
    bootstrap=dict(seed=112010,n=50000,percentiles=[2.5,97.5],
        units="100 paired environment differences after model averaging; separately five paired model means"),
    parity="pre-action checkerboard (x+y)%2, first repeated ordered state within final food interval",
    exposure="exact pre-action length, min step counts over P0-P5",
    endgame="first 395 points, BFS to full, stop on exhaustion or 100000 visited; G4 otherwise",
    feasibility="first board at each 3..10 free cells, 3 development seeds, BFS to next apple, 2000 states",
    fixed_count=2200, extra_count=200, rerun=1800)


def table(name, rows):
    write_table(ROOT/name, rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext), PUBLIC/(name+ext))


def freeze():
    import hashlib
    spec = json.loads(json.dumps(PLAN))
    assert spec["frozen"]["names"]==dict(NAMES)
    assert spec["frozen"]["protocol"]==old.load_protocol().settings
    for low,high in list(spec["frozen"]["protocol"]["seed_ranges_inclusive"].values())+[spec["frozen"]["validation"]]:
        assert high<NEW.start or low>=NEW.stop
    for path,digest in spec["frozen"]["hashes"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError(path)
    for folder in (ROOT,PUBLIC):
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/"design.json"
        if path.exists():
            if read(path)!=spec:
                raise ValueError("Experiment design mismatch")
        else:
            temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(spec,indent=2)+"\n")
            replace_result(temp,path)


def search(body, direction, food, hunger, *, limit=100000, next_food_only=False):
    """BFS in action order. A later visit with more hunger cannot add a solution."""
    if not next_food_only and len(body)!=398:
        raise ValueError("Unknown next apple")
    assert 0<=hunger<400 and food not in body
    free=FULL ^ sum(BITS[x] for x in body)
    queue=deque([(body,direction,food,hunger,free,b"")])
    seen={(body,direction,food):hunger}
    peak=1
    expanded=0

    def result(status,path=b""):
        return dict(status=status,visited=len(seen),expanded=expanded,peak=peak,
                    distance=len(path) or None,plan=list(path))

    while queue:
        b,d,f,h,empty,path=queue.popleft()
        expanded+=1
        rewards,targets=moves(b,d,f,empty)
        for a,(r,x) in enumerate(zip(rewards,targets)):
            if r<0 or (not r and h==399):
                continue
            steps=path+bytes([a])
            left=empty & ~BITS[x]
            if r:
                if next_food_only or not left:
                    return result("solved",steps)
                assert left.bit_count()==1
                nxt=(x,)+b
                apple,wait=left.bit_length()-1,0
            else:
                nxt=(x,)+b[:-1]
                if x!=b[-1]:
                    left |= BITS[b[-1]]
                apple,wait=f,h+1
            facing=(d+TURNS[a])%4
            key=(nxt,facing,apple)
            if seen.get(key,400)<=wait:
                continue
            if len(seen)>=limit:
                return result("limit")
            seen[key]=wait
            queue.append((nxt,facing,apple,wait,left,steps))
            peak=max(peak,len(queue))
    return result("exhausted")


def ranking(mode, rewards, paths, distances, tail, repeat, length):
    """Resolve every choice independent of U. None requests a network call."""
    if 1 in rewards and (length==399 or repeat):
        return rewards.index(1), 1 if length==399 else 2
    priority=ORDER.get(mode,ORDER["P0"])
    safe=[a for a in priority if rewards[a]>=0]
    pool=[a for a in safe if paths[a]]
    shortest=min((distances[a] for a in pool),default=INF)
    if shortest<INF:
        best=[a for a in pool if distances[a]==shortest]
        if len(best)==1:
            return best[0],7
        return (None if mode in ("H10","H11") else best[0]),9
    reason=5 if pool else (3 if safe else 4)
    if mode in ("H01","H11"):
        # Bounded Q >= -.99 on every legal nonterminal, always above collision (-1).
        # E1 therefore forces the sole preserving move whenever the current tail is reachable.
        return (pool[0] if tail and len(pool)==1 else None),reason
    return (pool or safe or [0])[0],reason


def resolve(mode, reason, g0, fixed, rewards, paths, distances, q):
    if reason==9 and mode in ("H10","H11"):
        return max((a for a in range(3) if paths[a] and distances[a]==distances[fixed]),key=q.__getitem__)
    if reason in (3,4,5) and mode in ("H01","H11"):
        return g0
    return fixed


def run(mode, seed, scorer=None, *, archive=None, full=False, probe=None, notify=None):
    game=SnakeGame(GameConfig(),np.random.default_rng(seed))
    body=(210,209,208)
    empty=FULL ^ sum(BITS[i] for i in body)
    food=int(game.board.argmax())
    history={}
    rows=[]
    geo=None
    plan=deque()
    report={}
    calls=0
    zeros=(0.,0.,0.)
    while not game.end_reason:
        i=game.steps
        if notify and i and not i%4096:
            notify(i)
        n,h,d=len(body),game.steps_without_food,game.direction
        origin=visit(history,body,d,food,i)
        repeat=origin>=0
        if geo is None:
            geo=field(body[0],body[-1],empty,food)
        free,tail,bfs=geo
        r,dest,d1,d2,areas,paths=successors(body,d,food,empty)
        a,why=ranking(mode,r,paths,d2,tail,repeat,n)
        if mode=="E" and n==398 and not report:
            tracemalloc.start()
            start=perf_counter()
            try:
                report=search(body,d,food,h)
                report.update(start=i,seconds=perf_counter()-start,peak_bytes=tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
            plan.extend(report["plan"])
        if probe is not None and 390<=n<=397 and h==0:
            start=perf_counter()
            record=search(body,d,food,h,limit=2000,next_food_only=True)
            probe.append(dict(seed=seed,empty=400-n,seconds=perf_counter()-start,**record))
        if a is None or full or mode=="H11":
            bs=branches(game,body,food,r,dest)
            if archive is None:
                u=scorer.infer(bs)
                calls+=1
            else:
                u=archive["u"][i]
            decisions,vals=decide(bs,u,repeat)
            f3=decisions[3]
            g0=choose(1,f3,repeat and r[f3]==1,tail,r,vals[5],vals[3],areas,paths,None)
            fixed=old.select("G4",h,n,repeat,r,paths,d1,d2)[0]
            chosen=resolve(mode,why,g0,fixed,r,paths,d2,vals[3])
            if a is not None:
                assert a==chosen
            a=chosen
        else:
            vals=(zeros,zeros,zeros,zeros,r,[v<0 or (v==1 and n==399) for v in r],255,255)
            f3=g0=255
            fixed=a
        if plan:
            a=plan.popleft()
            why=10
        rows.append((*vals,a,origin,n,free,tail,free<400-n,food,d,h,
                     old.manhattan(body[0],food),bfs,d1,d2,areas,paths,f3,g0,fixed,why,why==9,why in (3,4,5)))
        event=game.advance(a)
        assert event==("collision" if r[a]<0 else "food" if r[a] else "move")
        if r[a]>=0:
            empty &= ~BITS[dest[a]]
            if r[a]:
                history.clear()
                body=(dest[a],)+body
                food=int(game.board.argmax())
                geo=None
            else:
                if dest[a]!=body[-1]:
                    empty |= BITS[body[-1]]
                body=(dest[a],)+body[:-1]
                geo=areas[a],paths[a],d2[a]
    if report.get("status")=="solved":
        assert game.end_reason=="board_filled" and not plan
    return np.array(rows,dtype=DT),dict(**game.info(),seed=seed),calls,report

def path(mode,trial,seed):
    if mode=="H11" or (mode=="P0" and seed in SEEDS):
        return old.file("fixed",trial,"G3" if mode=="H11" else "G4",seed)
    return ROOT/"trajectories"/f"{trial}-{mode}"/f"{seed}.npz"


def pilot(p):
    p.stage("pilot",detail="開発3環境 ・ 推論省略と全手推論を照合")
    net=model(TRIALS[0])
    game=SnakeGame(GameConfig(),np.random.default_rng(PILOT.start))
    b=(210,209,208)
    f=int(game.board.argmax())
    net.infer(branches(game,b,f,*moves(b,game.direction,f,FULL ^ sum(BITS[i] for i in b))))
    stats=[]
    probes=[]
    for mode in ("H10","H01",*ORDER,"E","H11"):
        for seed in PILOT:
            p.update(detail=f"開発 {mode} / {seed}")
            guard(p,768)
            scorer=net if mode.startswith("H") else None
            start=perf_counter()
            t,end,calls,result=run(mode,seed,scorer,probe=probes if mode=="P0" else None)
            dt=perf_counter()-start
            reference=None
            if mode in ("H10","H01"):
                reference=run(mode,seed,scorer,full=True)
            if mode in ("H11","P0"):
                ref="G3" if mode=="H11" else "G4"
                reference=old.run(seed,ref,scorer,old.Timing())
            if reference:
                assert end==reference[1]
                for col in ("action","paths","hunger","bfs","d2","food","origin"):
                    assert np.array_equal(t[col],reference[0][col])
            stats.append(dict(mode=mode,**end,calls=calls,seconds=dt,speed=len(t)/dt,**resources("cuda")))
            print(mode,seed,len(t),round(dt,3),calls,flush=True)
    table("pilot",stats)
    if probes:
        table("feasibility",probes)
    print("Projected replay and evaluation seconds",forecast(stats),flush=True)


def jobs():
    fixed=[("P0","rule",SEEDS),*(("H11",trial,SEEDS) for trial in NAMES)]
    new=[*((m,trial,SEEDS) for trial in NAMES for m in ("H10","H01")),
         *((m,"rule",SEEDS) for m in list(ORDER)[1:]+["E"]),
         ("P0","rule",NEW),("E","rule",NEW)]
    return [(m,t,seeds,False) for m,t,seeds in fixed+new]+[(m,t,seeds,True) for m,t,seeds in new]


def forecast(stats):
    return sum(100*mean(r["seconds"] for r in stats if r["mode"]==m)
               for m,t,seeds,recheck in jobs())


def evaluate(p):
    pilot_rows=read(PUBLIC/"pilot.json")
    cost={m:mean(r["seconds"] for r in pilot_rows if r["mode"]==m) for m,*_ in jobs()}
    cost["H11"]=cost["P0"]*1.4
    batches=jobs()
    step_count=0
    timings=[]
    for j,(mode,trial,seeds,check) in enumerate(batches):
        freeze()
        reuse=mode=="H11" or (mode=="P0" and seeds==SEEDS)
        split="fixed" if seeds==SEEDS else "validation"
        name=("固定" if split=="fixed" else "新規環境")+(" 照合" if reuse else " 再評価" if check else " 評価")
        p.stage("evaluation",unit="件",method=f"{name} {mode}",trial=trial,seed=NAMES.get(trial),
                done_trials=j,total_trials=len(batches),total_transitions=4200,transitions=j*100,
                trial_steps=0,trial_total=100,evaluated=min(j*100,2400),total_evaluations=2400,
                detail="モデル・保存状態の確認")
        guard(p,1024)
        net=model(trial) if mode in ("H10","H01") else None
        future=sum(cost[m]*100 for m,*_ in batches[j+1:])
        records=[]
        steps=0
        def update(partial=0):
            n=len(records)
            elapsed=sum(row["seconds"] for row in records)
            if partial:
                elapsed+=perf_counter()-start
            speed=(steps+partial)/max(elapsed,1e-5)
            scores=[row["food_eaten"] for row in records]
            p.update(transitions=j*100+n,trial_steps=n,evaluated=min(j*100+n,2400),
                     speed=speed,simulation_steps=step_count+steps+partial,
                     score=round(mean(scores),3) if scores else None,best=max(scores,default=None),
                     remaining_s=future+(100-n)*(5*cost[mode]+elapsed)/(5+n),
                     detail=f"{name} {trial} {mode} {n}/100 計{step_count+steps+partial:,}手 {speed:,.0f}手/秒")
        for seed in seeds:
            guard(p,768)
            log=ROOT/"jobs"/str(j)/f"{seed}.json"
            target=path(mode,trial,seed)
            if log.exists():
                rec=read(log)
                tr,end=old.load(target)
                assert all(rec[k]==v for k,v in end.items()) and len(tr)==rec["steps"]
            else:
                start=perf_counter()
                ref=old.load(target) if reuse else None
                tr,end,calls,report=run(mode,seed,net,archive=ref[0] if ref else None,notify=update)
                guard(p,768)
                if reuse:
                    assert end==ref[1]
                    for key in DT.names:
                        if mode=="P0" and key in ("raw","bounded"):
                            continue
                        assert np.array_equal(tr[key],ref[0][key]),(trial,mode,seed,key)
                else:
                    old.save(target,tr,end,check)
                if mode=="E":
                    base,_=old.load(path("P0","rule",seed))
                    prefix=report["start"] if report.get("status")=="solved" else len(base)
                    assert np.array_equal(tr["action"][:prefix],base["action"][:prefix])
                    if check:
                        first=read(ROOT/"jobs"/str(j-18)/f"{seed}.json")["search"]
                        assert all(report[k]==v for k,v in first.items() if k not in ("seconds","peak_bytes"))
                rec=dict(split=split,mode=mode,trial=trial,**end,calls=calls,seconds=perf_counter()-start,search=report)
                log.parent.mkdir(parents=True,exist_ok=True)
                tmp=log.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec))
                replace_result(tmp,log)
            records.append(rec)
            steps+=rec["steps"]
            update()
        step_count+=steps
        seconds=sum(row["seconds"] for row in records)
        cost[mode]=seconds/100
        timings.append(dict(split=split,mode=mode,trial=trial,check=check,reuse=reuse,
            seconds=seconds,speed=steps/seconds,steps=steps,score=mean(r["food_eaten"] for r in records),
            calls=sum(r["calls"] for r in records),**resources("cuda")))
        table("runtime",timings)
        print(j+1,trial,mode,round(seconds,2),steps,timings[-1]["score"],flush=True)
        p.update(done_trials=j+1)
        del net
    p.update(remaining_s=None)
    freeze()


def main():
    args=argparse.ArgumentParser()
    args.add_argument("stages",nargs="+",choices=["pilot","evaluate","analysis","replay"])
    stages=args.parse_args().stages
    with Progress(ROOT,"11.2",resume=(ROOT/"status.json").exists()) as p, (
        configure("cuda",1) if set(stages)-{"analysis"} else nullcontext()
    ):
        guard(p,2048)
        freeze()
        for stage in stages:
            if stage in ("pilot","evaluate"):
                (pilot if stage=="pilot" else evaluate)(p)
            elif stage=="analysis":
                from .phase112_analysis import analyze
                analyze(p)
            else:
                from .phase112_media import publish
                publish(p)


if __name__=="__main__":
    main()
