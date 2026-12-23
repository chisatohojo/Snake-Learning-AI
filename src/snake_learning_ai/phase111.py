"""Phase 11.1. Static food paths under the frozen Phase 11.0 escape constraint."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from .afterstate import Branch, DELTAS, TURNS
from .comparison import write_table
from .game import BODY, SnakeGame, GameConfig
from .phase103 import guard, load_protocol, read, replace_result
from .phase105 import NAMES, RUN
from .phase106 import SEEDS, TRACE, decide, visit
from .phase110 import choose, model, records
from .phase3 import configure
from .phase906_space import BITS, FULL, neighbors
from .progress import Progress
from .training import resources

ROOT = Path("outputs/phase11_1")
PUBLIC = Path("docs/phase11_1-results")
EXTRA = range(2100000, 2100100)
METRICS = [50,75,100,125,150,175,200,225,250,275,300,350,397]
MODES = ("G0","G1","G2","G3","G4")
INF = 65535  # greater than every simple path, never used in a distance average
REASONS = ("G0","clear","repeat_food","no_path_safe","no_safe","unreachable",
           "D1","D2","D1_tie","D2_tie")
PLAN = dict(base="ae159a2e0b51a519488d5a3aaf9370c0282d3b6a", training=False,
    environment=[20,20,3,400], models_at=4000000, names=NAMES, gamma=0.99,
    fixed=[2000000,2000099], validation=[2100000,2100099], pilot=[1000000,1000002],
    fixed_count=2100, validation_count=1000, recheck="reload and replay all new trajectories",
    priority="clear > F3 repeat food > policy. Ties straight, left, right.",
    G0="AS1 F3-E1: nonterminal U floor -1, repeat food, preserve static tail if currently connected",
    G1="at pre-action hunger >=100, min Manhattan among safe preserving moves then bounded Q, else G0",
    G2="as G1 with static BFS, fallback G0 if no finite path",
    G3="as G2 at every step",
    G4="no NN; BFS, then fixed order. Fallback preserving, safe, straight.",
    distance="post-move ordered body except head blocked incl tail. Old food target, zero for eating",
    reasons=REASONS, unreachable=INF, scores=METRICS,
    lengths=[3,30,50,75,100,125,150,175,200,225,250,275,300,350],
    diagnosis="G0 last 400 vs all food successes; exact length minimum exposure; approach by D2 and D1",
    exclusive="repeat episode vs distinct. Steps: adjacent, blocked, no preserving D2 progress, declined, progress",
    cycle="same ordered body, direction, food within a food interval",
    primary="G2-G0", interpretation="fixed exploratory, separate validation on new environment seeds",
    secondary=["G1-G0","G3-G0","G2-G1","G3-G4"],
    bootstrap=dict(seed=111010,draws=50000,unit="paired trial means; G3-G4 paired environment means",
                   percentiles=[2.5,97.5]))
DT = np.dtype(TRACE.descr + [
    ("food","u2"),("dir","u1"),("hunger","u2"),("man","u2"),("bfs","u2"),
    ("d1","3u2"),("d2","3u2"),("areas","3u2"),("paths","3?"),("f3","u1"),
    ("g0","u1"),("g4","u1"),("why","u1"),("tie","?"),("fallback","?")])


def table(name, rows):
    write_table(ROOT/name, rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext), PUBLIC/(name+ext))


def freeze():
    protocol = load_protocol()
    for k in ("training","development","comparison","final"):
        lo,hi = protocol.settings["seed_ranges_inclusive"][k]
        assert hi < EXTRA.start or lo >= EXTRA.stop
    assert list(protocol.seeds("comparison")) == list(SEEDS)
    hashes = {}
    for name in NAMES:
        path = RUN.root/name/"models/model-4000000.pt"
        hashes[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = dict(PLAN, hashes=hashes, protocol=protocol.settings)
    spec = json.loads(json.dumps(spec))
    for folder in (ROOT,PUBLIC):
        folder.mkdir(exist_ok=True, parents=True)
        f = folder/"design.json"
        if f.exists():
            if read(f)!=spec:
                raise ValueError("Plan or model mismatch")
        else:
            tmp = folder/"design.tmp"
            tmp.write_text(json.dumps(spec, indent=2)+"\n", encoding="utf8")
            replace_result(tmp,f)


def manhattan(i,j):
    return abs(i//20-j//20)+abs(i%20-j%20)


def field(head, tail, allowed, food):
    """Layered bitboard BFS. allowed excludes the successor body, including its tail."""
    reached = BITS[head]
    goal = BITS[food]
    distance = 0 if head==food else INF
    depth = 0
    while True:
        adjacent = neighbors(reached)
        new = reached | (adjacent & allowed)
        if new==reached:
            return reached.bit_count()-1, bool(adjacent & BITS[tail]), distance
        depth += 1
        if distance==INF and new & goal:
            distance = depth
        reached = new


def moves(body,direction,food,empty):
    head = body[0]
    rewards,dests = [],[]
    for turn in TURNS:
        dest = head+DELTAS[(direction+turn)%4]
        dests.append(dest)
        legal = (0<=dest<400 and abs(dest%20-head%20)<=1 and
                 (empty & BITS[dest] or dest==body[-1]))
        rewards.append(int(dest==food) if legal else -1)
    return rewards,dests


def successors(body, direction, food, empty, choices=None):
    """Each legal destination becomes the source. Growth leaves the old tail blocked."""
    rewards,dests = choices or moves(body,direction,food,empty)
    d1,d2,areas,paths = [],[],[],[]
    for r,dest in zip(rewards,dests):
        if r<0:
            d1.append(INF)
            d2.append(INF)
            areas.append(0)
            paths.append(False)
            continue
        eat = dest==food
        allowed = empty if eat else empty | BITS[body[-1]]
        a,path,d = field(dest,body[-1 if eat else -2],allowed,food)
        d1.append(manhattan(dest, food))
        d2.append(d)
        areas.append(a)
        paths.append(path)
    return rewards,dests,d1,d2,areas,paths


def branches(game, body, food, rewards, dests):
    """Only the seven AS1 planes are needed. No future apple or RNG access."""
    direction = game.direction
    x = np.zeros((3,7,400),np.float32)
    x[:,1] = game.board.ravel()==BODY
    bs = []
    for a,r in enumerate(rewards):
        d = direction
        if r<0:
            x[a,0,body[0]]=1
        else:
            d = (direction+TURNS[a])%4
            x[a,0,dests[a]]=1
            x[a,1,body[0]]=1
            if not r:
                x[a,1,body[-1]]=0
        if r!=1:
            x[a,2,food]=1
        x[a,3+d]=1
        term = r<0 or (r==1 and len(body)==399)
        hunger = 0 if r==1 else game.steps_without_food+int(r==0)
        bs.append(Branch(x[a].reshape(7,20,20),r,term,hunger==400,hunger,None))
    return bs

def select(mode, hunger, length, repeat, r, paths, d1, d2, g0=None, q=None):
    """Return action, reason, finite shortest tie, fallback. G4 never sees a model."""
    if 1 in r and (length==399 or repeat):
        return r.index(1), 1 if length==399 else 2, False, False
    if mode=="G0" or (mode in ("G1","G2") and hunger<100):
        return g0,0,False,False
    safe = [i for i in range(3) if r[i]>=0]
    pool = [i for i in safe if paths[i]]
    rule = mode=="G4"
    if not pool:
        return ((safe or [0])[0] if rule else g0), 3 if safe else 4, False, True
    dist = d1 if mode=="G1" else d2
    best = min(dist[i] for i in pool)
    if best==INF:
        return (pool[0] if rule else g0),5,False,True
    ties = [i for i in pool if dist[i]==best]
    tie = len(ties)>1
    a = ties[0] if rule or not tie else max(ties,key=lambda i:q[i])
    return a,(6 if mode=="G1" else 7)+2*tie,tie,False


@dataclass
class Timing:
    bfs: float = 0.
    nn: float = 0.
    searches: int = 0
    inferred: int = 0


def run(seed,mode,scorer,timer,old=None,notify=None):
    """A single real game, or verified reconstruction of a saved G0 game."""
    rule = mode=="G4"
    assert (scorer is None)==(rule or old is not None)
    game = SnakeGame(GameConfig(), np.random.default_rng(seed))
    body = tuple(y*20+x for x,y in game.snake)
    empty = FULL ^ sum(BITS[i] for i in body)
    food = int(game.board.argmax())
    geo = None
    seen = {}
    rows = []
    zeros = (0.,0.,0.)
    cuda = getattr(scorer,"device",None)=="cuda"
    if cuda:
        first,last = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    while not game.end_reason:
        i = game.steps
        if notify and i and not i%2048:
            notify(i)
        n = len(body)
        h = game.steps_without_food
        origin = visit(seen,body,game.direction,food,i)
        repeat = origin>=0
        choices = moves(body,game.direction,food,empty)
        if not rule:
            bs = branches(game,body,food,*choices)
        # Keep the original graph, input shape and precision. BFS runs while CUDA works.
        overlap = cuda and scorer.graph is not None
        if overlap:
            x = torch.from_numpy(np.stack([b.planes for b in bs]))
            scorer.input.copy_(x)
            first.record()
            scorer.graph.replay()
            last.record()
        start = perf_counter()
        if geo is None:
            geo = field(body[0],body[-1],empty,food)
            timer.searches += 1
        free,tail,bfs = geo
        r,dest,d1,d2,areas,paths = successors(body,game.direction,food,empty,choices)
        timer.searches += 3-r.count(-1)
        timer.bfs += perf_counter()-start
        g4 = select("G4",h,n,repeat,r,paths,d1,d2)
        if rule:
            # Fixed-width trace: NN columns are unused for G4, exported as missing.
            vals = (zeros,zeros,zeros,zeros,r,[v<0 or (v==1 and n==399) for v in r],0,0)
            f3 = g0 = 255
            a,reason,tie,fallback = g4
        else:
            if overlap:
                u = scorer.output.cpu().numpy()
                timer.nn += first.elapsed_time(last)/1000
                timer.inferred += 1
            elif old is None:
                start = perf_counter()
                u = scorer.infer(bs)
                timer.nn += perf_counter()-start
                timer.inferred += 1
            else:
                u = old[0]["u"][i]
            decisions,vals = decide(bs,u,repeat)
            f3 = decisions[3]
            g0 = choose(1,f3,repeat and r[f3]==1,tail,r,vals[5],vals[3],areas,paths,None)
            a,reason,tie,fallback = select(mode,h,n,repeat,r,paths,d1,d2,g0,vals[3])
        rows.append((*vals,a,origin,n,free,tail,free<400-n,food,game.direction,h,
                     manhattan(body[0],food),bfs,d1,d2,areas,paths,f3,g0,g4[0],reason,tie,fallback))
        event = game.advance(a)
        assert event==("collision" if r[a]<0 else "food" if r[a] else "move")
        if r[a]>=0:
            empty &= ~BITS[dest[a]]
            if r[a]:
                seen.clear()
                body = (dest[a],)+body
                food = int(game.board.argmax())
                geo = None
            else:
                if dest[a]!=body[-1]:
                    empty |= BITS[body[-1]]
                body = (dest[a],)+body[:-1]
                geo = areas[a],paths[a],d2[a]
    t = np.array(rows,dtype=DT)
    end = dict(**game.info(),seed=seed)
    if old is not None:
        ref,info = old
        assert end==info
        for k in (*TRACE.names,"hunger","base","distance"):
            col = dict(base="f3",distance="man").get(k,k)
            assert np.array_equal(t[col],ref[k]), (seed,k)
        assert np.array_equal(t["paths"],ref["path"] & (ref["reward"]>=0))
        assert np.array_equal(t["areas"][t["reward"]>=0],ref["area"][t["reward"]>=0])
    return t,end


def file(split,trial,mode,seed):
    return ROOT/split/f"{trial}-{mode}"/f"{seed}.npz"


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return data["trace"],json.loads(data["end"].item())


def save(path,t,info,verify=False):
    if verify or path.exists():
        before,end = load(path)
        assert info==end and np.array_equal(t,before),path
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream,trace=t,end=json.dumps(info))
        replace_result(tmp,path)


def profile(trial,split,mode,verify,clock,elapsed,points,steps,free):
    return dict(trial=trial,split=split,mode=mode,verify=verify,n=len(points),steps=steps,
                seconds=elapsed,speed=steps/elapsed,length=steps/len(points),score=mean(points),
                best=max(points),bfs_calls=clock.searches,bfs_seconds=clock.bfs,
                nn_calls=clock.inferred,nn_seconds=clock.nn,min_free=free,**resources("cuda"))


def pilot(p):
    p.stage("pilot",detail="開発seed 3件ずつ。BFSと推論時間を分離")
    stats = []
    net = model("AS1-A")
    # Warm up a real three-candidate graph outside the measured episodes.
    game = SnakeGame(GameConfig(),np.random.default_rng(1000000))
    body = (210,209,208)
    food = int(game.board.argmax())
    net.infer(branches(game,body,food,*moves(body,game.direction,food,FULL ^ sum(BITS[j] for j in body))))
    for mode in MODES:
        tmr = Timing()
        points = []
        steps = 0
        low = guard(p,768)
        start = perf_counter()
        for seed in range(1000000,1000003):
            p.update(trial=mode,detail=f"パイロット {mode} seed {seed}")
            low = min(low,guard(p,768))
            t,end = run(seed,mode,None if mode=="G4" else net,tmr)
            if mode=="G0" and seed==1000000:
                from .phase110 import paths
                from .afterstate import OrderObservation
                with OrderObservation(load_protocol().make_env()) as env:
                    before = perf_counter()
                    ref,info = paths(env,seed,net,("F3-E1",))["F3-E1"]
                    assert end==info and all(np.array_equal(t[k],ref[k]) for k in TRACE.names)
                    start += perf_counter()-before
            steps += len(t)
            points.append(end["food_eaten"])
        row = profile("rule" if mode=="G4" else "AS1-A","pilot",mode,False,tmr,
                      perf_counter()-start,points,steps,low)
        stats.append(row)
        print(mode,row,flush=True)
    table("pilot",stats)
    print("seconds including checks",sum(x["seconds"]/3*n for x,n in zip(stats,[1500,1000,2000,1000,200])),flush=True)

def batches():
    for check in (False,True):
        for mode in MODES:
            if mode=="G0" and check:
                continue
            for trial in (["rule"] if mode=="G4" else NAMES):
                yield "fixed",trial,mode,check
        for mode in ("G0","G2"):
            for trial in NAMES:
                yield "validation",trial,mode,check


def evaluate(p):
    pilot_time = {r["mode"]:r["seconds"]/r["n"] for r in read(PUBLIC/"pilot.json")}
    jobs = list(batches())
    def cost(k):
        return "archive" if k[0]=="fixed" and k[2]=="G0" else k[2]
    pilot_time["archive"] = .9
    timings = []
    total_steps = 0
    for index,job in enumerate(jobs):
        split,trial,mode,check = job
        archived = cost(job)=="archive"
        action = "再評価" if check else "旧軌跡照合" if archived else "評価"
        label = "固定" if split=="fixed" else "独立"
        p.stage("evaluation",unit="件",method=f"{label} {mode} {action}",trial=trial,
                seed=NAMES.get(trial),done_trials=index,total_trials=len(jobs),
                total_transitions=len(jobs)*100,transitions=index*100,trial_steps=0,trial_total=100,
                evaluated=min(index*100,3100),total_evaluations=3100,detail="モデル・条件の確認")
        freeze()
        low = guard(p,1024)
        net = None if mode=="G4" or archived else model(trial)
        timing = Timing()
        points = []
        start = perf_counter()
        steps = 0
        later = sum(100*pilot_time[cost(k)] for k in jobs[index+1:])
        def report(partial=0):
            n = len(points)
            elapsed = perf_counter()-start
            speed = (steps+partial)/max(elapsed,.001)
            expected = (5*pilot_time[cost(job)]+elapsed)/(5+n)
            p.update(transitions=index*100+n,trial_steps=n,evaluated=min(index*100+n,3100),
                     speed=speed,simulation_steps=total_steps+steps+partial,
                     score=round(mean(points),3) if n else None,best=max(points,default=None),
                     remaining_s=later+(100-n)*expected,
                     detail=f"{label}{action} {trial} {mode} {n}/100 累計{total_steps+steps+partial:,}手 "
                            f"{speed:,.0f}手/秒 平均{mean(points) if n else 0:.2f} 最高{max(points,default=0)}")
        for seed in SEEDS if split=="fixed" else EXTRA:
            low = min(low,guard(p,768))
            old = records(trial,seed,["F3-E1"])["F3-E1"] if archived else None
            t,info = run(seed,mode,net,timing,old,report)
            low = min(low,guard(p,768))
            save(file(split,trial,mode,seed),t,info,check)
            steps += len(t)
            points.append(info["food_eaten"])
            report()
        elapsed = perf_counter()-start
        total_steps += steps
        pilot_time[cost(job)] = elapsed/100
        timings.append(profile(trial,split,mode,check,timing,elapsed,points,steps,low))
        table("runtime",timings)
        p.update(done_trials=index+1)
        print(index+1,split,trial,mode,check,round(elapsed,1),mean(points),total_steps,flush=True)
        del net
        if archived and trial=="AS1-E":
            from .phase111_analysis import diagnostics
            diagnostics(p)
    freeze()
    assert len(jobs)==57
    p.update(remaining_s=None)
    tmp = ROOT/"verified.tmp"
    tmp.write_text(json.dumps(dict(archive=500,new=2600,replayed=2600,steps=total_steps)))
    replace_result(tmp,ROOT/"verified.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=["pilot","evaluate","analysis","replay"])
    stages = parser.parse_args().stages
    with Progress(ROOT,"11.1",resume=(ROOT/"status.json").exists()) as p:
        guard(p,3200)
        freeze()
        if "pilot" in stages or "evaluate" in stages:
            with configure("cuda",1):
                if "pilot" in stages:
                    pilot(p)
                if "evaluate" in stages:
                    evaluate(p)
        if "analysis" in stages:
            from .phase111_analysis import analyze
            analyze(p)
        if "replay" in stages:
            from .phase111_media import publish
            publish(p)


if __name__=="__main__":
    main()
