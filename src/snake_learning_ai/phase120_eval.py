"""Frozen teacher-forced and autonomous evaluations. No updates during evaluation."""
from collections import Counter
from math import sqrt
from statistics import mean, median, stdev
from time import perf_counter
import gc
import json

import numpy as np
import torch

from .game import GameConfig, SnakeGame
from .phase120 import (TRIALS, ROOT, PUBLIC, SEEDS, VALID, DEV, FIXED, NEW, TRAIN,
                        Boards, predict, network, weights_id, dataset, design, table,
                        guarded, read, save, load, match, timed, Learner, Sampling)
from .phase120_data import BANDS, PLANS
from .phase113 import plan, play, folder
from .phase113_search import START, BITS, FULL, TURNS, NEXT, moves, spaces, beam, exact, spatial
from .phase906_space import flood, neighbors

MODES = ("M0", "M1", "M2")
TARGETS = [50,100,150,200,250,300,350,390]


def ratio(n,d):
    return n/d if d else None


def model_at(name,epoch,device="cuda"):
    seed = dict(TRIALS)[name]
    model = network(seed)
    state = load(ROOT/name/f"model-{epoch}.pt")
    assert state["step"] == design()["samples_per_epoch"]*epoch
    assert state["initial"] == weights_id(model)
    model.load_state_dict(state["model"])
    return model.eval().to(device)


def agreement(name,epoch,rows,offsets,pred):
    y = rows["act"]
    parts = {"all":np.ones(len(rows),bool),"single":np.isin(rows["legal"],[1,2,4]),
             "multi":np.isin(rows["legal"],[3,5,6,7]),"different":rows["diff"]==1}
    for i,k in enumerate(PLANS):
        parts[k] = rows["plan"]==i
    for lo,hi in zip(BANDS,BANDS[1:]):
        parts[f"{lo}-{hi-1}"] = (rows["length"]>=lo)&(rows["length"]<hi)
    mismatch = []
    for i,(start,end) in enumerate(zip(offsets,offsets[1:])):
        at = np.flatnonzero(y[start:end]!=pred[start:end])
        j = int(at[0]) if at.size else None
        mismatch.append(dict(name=name,epoch=epoch,seed=VALID[i],first=None if j is None else j+1,
                             same_prefix=j if j is not None else int(end-start)))
    out = []
    for k,mask in parts.items():
        c = np.bincount(y[mask]*3+pred[mask],minlength=9).reshape(3,3)
        n = int(c.sum())
        recalls = [ratio(int(c[i,i]),int(c[i].sum())) for i in range(3)]
        f1 = [ratio(2*int(c[i,i]),int(c[i].sum()+c[:,i].sum())) for i in range(3)]
        danger = int(((rows["legal"][mask] & (1<<pred[mask]))==0).sum())
        out.append(dict(name=name,epoch=epoch,group=k,n=n,accuracy=ratio(int(np.trace(c)),n),
                        straight=recalls[0],left=recalls[1],right=recalls[2],
                        macro_f1=mean(f1) if None not in f1 else None,collision=ratio(danger,n),
                        **{f"true{i}_pred{j}":int(c[i,j]) for i in range(3) for j in range(3)}))
    return out,mismatch


def validation(p):
    d = design()
    p.stage("evaluation",detail="教師検証 全32環境・各epoch",evaluated=0,total_evaluations=32*30)
    guarded(p,1300)
    rows,offsets = dataset(VALID)
    data = Boards(rows,offsets,"cuda")
    metrics,divergence = [],[]
    def collect(name,epoch,pred):
        a,b = agreement(name,epoch,rows,offsets,pred)
        metrics.extend(a)
        divergence.extend(b)
        return a[0]["accuracy"]
    collect("forward",0,np.zeros(len(rows),dtype=int))
    collect("P0",0,rows["p0"])
    history = read(PUBLIC/"learning.json")
    for i,(name,seed) in enumerate(TRIALS):
        for ep in d["validation_epochs"]:
            guarded(p)
            model = model_at(name, ep)
            acc = collect(name,ep,predict(model,data).argmax(1))
            expected = next(x for x in history if x["name"]==name and x["epoch"]==ep)
            assert acc==expected["accuracy"]
            p.update(evaluated=(5*i+ep)*32,score=acc,detail=f"教師検証 {name} epoch {ep} 一致 {acc:.3%}")
            del model
    table("agreement",metrics)
    table("divergence",divergence)

def tail_ok(head,tail,empty):
    # Static connectivity only. The position of the apple is irrelevant.
    wave = BITS[head]
    end = BITS[tail]
    while True:
        nxt = neighbors(wave)
        if nxt & end:
            return True
        nxt = wave | (nxt & empty)
        if nxt == wave:
            return False
        wave = nxt


def choose(mode, scores, body, d, food, free):
    best = int(scores.argmax())
    if mode=="M0":
        return best
    legal, kept = [], []
    for a,x,_,left,eat in moves(body,d,free,food):
        legal.append(a)
        if mode=="M2" and tail_ok(x,body[-1 if eat else -2],left):
            kept.append(a)
    return max(kept or legal,key=scores.__getitem__) if legal else best


LEVELS = np.arange(401,dtype=np.float32)/400


def encode(planes,body,d,food,hunger):
    planes.fill(0)
    planes[0,body[0]] = 1
    planes[1,list(body[1:])] = 1
    planes[2,food] = 1
    planes[3+d].fill(1)
    planes[7,list(body)] = LEVELS[len(body):0:-1]
    planes[8].fill(LEVELS[hunger])


class Track:
    def __init__(self,seed,capture):
        self.seed = seed
        self.g = SnakeGame(GameConfig(),np.random.default_rng(seed))
        self.body = START
        self.free = spaces(START)
        self.food = int(self.g.board.argmax())
        self.apples = [self.food]
        self.actions = []
        self.probabilities = [] if capture else None
        self.interventions = 0

    def advance(self,mode,scores):
        a = choose(mode,scores,self.body,self.g.direction,self.food,self.free)
        self.interventions += int(a!=scores.argmax())
        if self.probabilities is not None:
            exp = np.exp(scores-scores.max())
            self.probabilities.append([round(float(x),6) for x in exp/exp.sum()])
        self.actions.append(str(a))
        result = self.g.advance(a)
        if not self.g.end_reason:
            x,y = self.g.snake[0]
            if result=="food":
                self.food = int(self.g.board.argmax())
                self.apples.append(self.food)
            else:
                self.free |= BITS[self.body[-1]]
                self.body = self.body[:-1]
            self.body = (20*y+x,)+self.body
            self.free &= ~BITS[self.body[0]]

    def result(self):
        return dict(seed=self.seed,**self.g.info(),apples=self.apples,
                    actions="".join(self.actions),interventions=self.interventions,
                    probabilities=self.probabilities)


class BatchPolicy:
    """Batch independent games at each step. No teacher or history in model input."""
    def __init__(self,model):
        self.model = model
        self.cache = {}

    @torch.inference_mode()
    def __call__(self,games):
        size = next(n for n in (4,16,32,64,100) if len(games)<=n)
        if size not in self.cache:
            inputs = torch.zeros((size,9,20,20),device="cuda")
            cpu = torch.zeros_like(inputs,device="cpu",pin_memory=True)
            for _ in range(3):
                self.model(inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                out = self.model(inputs)
            self.cache[size] = cpu,inputs,out,graph
        cpu,inputs,out,graph = self.cache[size]
        x = cpu.view(size,9,400).numpy()
        for i,t in enumerate(games):
            encode(x[i], t.body,t.g.direction,t.food,t.g.steps_without_food)
        inputs.copy_(cpu,non_blocking=True)
        graph.replay()
        return out[:len(games)].cpu().numpy()


def rollout(agent,seeds,mode,p=None,tag="",capture=()):
    tracks = [Track(s,s in capture) for s in seeds]
    live = tracks
    steps = 0
    while live:
        if p and not steps%500:
            guarded(p)
            p.update(detail=f"{tag} 進行 {steps}手 残り{len(live)}局")
        scores = agent(live)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite decision")
        for t,x in zip(live,scores,strict=True):
            t.advance(mode,x)
        live = [t for t in live if not t.g.end_reason]
        steps += 1
    return [t.result() for t in tracks]


def states(row):
    body,d,free,h = START,1,spaces(START),0
    for i,c in enumerate(row["actions"]):
        food = row["apples"][len(body)-3]
        a = int(c)
        yield i,body,d,food,h,free,a
        d = (d+TURNS[a])%4
        x = NEXT[body[0]][d]
        if x!=food:
            free |= BITS[body[-1]]
            body = body[:-1]
            h += 1
        else:
            h = 0
        if x>=0:
            body = (x,)+body
            free &= ~BITS[x]


def divergence(row):
    # Replay the common prefix only, after the autonomous episode has ended.
    route = []
    for i,b,d,f,h,free,a in states(row):
        if not route:
            assert h==0
            route = plan("B2",b,d,f,[])[::-1]
        teacher = route.pop()
        if a!=teacher:
            return i+1,teacher,a,len(b),b[0]
    return None,None,None,None,None


def geometry(body,free):
    region = flood(BITS[body[0]],free)
    bends = sum(2*y!=x+z for x,y,z in zip(body,body[1:],body[2:]))
    return bool(neighbors(region)&BITS[body[-1]]), (region & free)!=free,bends/(len(body)-2)


def details(row):
    stats = Counter()
    seen = set()
    repeat = False
    last = False
    for i,b,d,f,h,free,a in states(row):
        if not h:
            seen.clear()
            repeat = False
        repeat |= b in seen
        seen.add(b)
        tail,cut,bends = geometry(b,free)
        stats["tail"] += int(tail)
        stats["split_board"] += int(cut)
        stats["density"] += bends
        stats["straight"] += int(a==0)
        stats["turn_left"] += int(a==1)
        stats["turn_right"] += int(a==2)
        if len(b)>=350:
            stats["high"] += 1
            stats["tail_high"] += int(tail)
            stats["lost_high"] += int(last and not tail)
        last = tail
    first,ref,student,length,cell = divergence(row)
    hit = row["end_reason"].endswith("collision")
    safe = sum(1 for _ in moves(b,d,free,f))
    return dict(**{k:v for k,v in row.items() if k not in ("actions","apples","probabilities")},
        **{k:stats[k] for k in ("tail","split_board","density","straight","turn_left","turn_right",
                               "high","tail_high","lost_high")},
        avoidable=int(hit and safe>0),trapped=int(hit and not safe),loop=int(repeat and row["end_reason"]=="no_food_limit"),
        first=first,teacher=ref,student=student,first_length=length,first_cell=cell,
        to_hit=row["steps"]-first if first and hit else None)


def jobs():
    for name,seed in TRIALS:
        for ep in range(1,6):
            yield "dev",name,seed,ep,"M0",DEV
    for split,seeds in (("fixed",FIXED),("new",NEW)):
        for name,seed in TRIALS:
            for mode in MODES if split=="fixed" else ["M0"]:
                yield split,name,seed,5,mode,seeds


def trace(split,name,ep,mode):
    return ROOT/"autonomous"/f"{split}-{name}-{ep}-{mode}.json"


def run_eval(p,again):
    design()
    total = 2400 if again else 3900
    done = 0
    start = perf_counter()
    p.stage("evaluation",detail="再読込照合" if again else "自律プレイ",total_evaluations=total,evaluated=0)
    scores = []
    for split,name,seed,ep,mode,seeds in jobs():
        if again and split=="dev":
            continue
        guarded(p)
        tag = f"{'照合' if again else '自律'} {split} {name} epoch{ep} {mode}"
        file = trace(split,name,ep,mode)
        p.update(detail=tag,trial=name,seed=seed)
        if not again and file.exists():
            result = read(file)
        else:
            model = model_at(name,ep)
            policy = BatchPolicy(model)
            t = perf_counter()
            rows = rollout(policy,seeds,mode,p,tag)
            result = dict(rows=rows,seconds=perf_counter()-t)
            del policy,model
            gc.collect()
            if again:
                assert read(file)["rows"]==rows, tag
            else:
                save(file,result)
        assert [x["seed"] for x in result["rows"]]==list(seeds)
        pts = [x["food_eaten"] for x in result["rows"]]
        avg = mean(pts)
        done += len(pts)
        p.update(evaluated=done,score=avg,remaining_s=(perf_counter()-start)*(total-done)/done)
        scores.append(dict(split=split,name=name,epoch=ep,mode=mode,n=len(pts),
                          avg=avg,seconds=result["seconds"],steps=sum(r["steps"] for r in result["rows"])))
        print(tag,avg,max(pts),done,flush=True)
    table("recheck" if again else "timing",scores)


def evaluate(p):
    run_eval(p,False)


def recheck(p):
    run_eval(p,True)

def summary(rows):
    pts = [r["food_eaten"] for r in rows]
    scores = [mean(r["food_eaten"] for r in rows if r["name"]==name)
              for name in sorted(set(r["name"] for r in rows))]
    sums = Counter()
    for r in rows:
        sums.update({k:v for k,v in r.items() if isinstance(v,(float,int))})
    n = len(pts)
    steps = sums["steps"]
    delay = [r["to_hit"] for r in rows if r["to_hit"] is not None]
    return dict(n=n,score=mean(pts),median=median(pts),maximum=max(pts),minimum=min(pts),
        seed_sd=stdev(scores) if len(scores)>1 else None,wins=sums["won"],win_rate=sums["won"]/n,
        life=sums["survival_steps"]/n,occupancy=sums["occupancy"]/n,
        food_steps=mean(r["steps"]/r["food_eaten"] for r in rows if r["food_eaten"]) if sum(pts) else None,
        zero=pts.count(0),timeout=sum(r["end_reason"]=="no_food_limit" for r in rows)/n,
        self_hit=sum(r["end_reason"]=="self_collision" for r in rows)/n,
        wall=sum(r["end_reason"]=="wall_collision" for r in rows)/n,
        loop=sums["loop"]/n,avoidable=sums["avoidable"],trapped=sums["trapped"],steps=steps,
        **{k:sums[k]/steps for k in ("interventions","density","straight","turn_left","turn_right","split_board","tail")},
        high=sums["high"],tail_high=ratio(sums["tail_high"],sums["high"]),lost_high=sums["lost_high"],
        differed=sum(r["first"] is not None for r in rows),
        mean_prefix=mean(r["steps"] if r["first"] is None else r["first"]-1 for r in rows),
        hit_n=len(delay),median_to_hit=median(delay) if delay else None,
        teacher_turn_student_straight=sum(r["student"]==0 for r in rows),
        wrong_turn=sum({r["teacher"],r["student"]}=={1,2} for r in rows),
        **{f"length_{x}":sum(pt+3>=x for pt in pts)/n for x in [30,40,60,*TARGETS,400]},
        **{f"score_{x}":sum(pt>=x for pt in pts)/n for x in TARGETS})


def replanning(body,d,food,h,history):
    """B2 with the existing no-food history and remaining horizon, diagnostic only."""
    from .phase120_data import p0
    from .phase113_search import guarantee
    if len(body)==398:
        route,_,_ = exact(body,d,food,h)
        if route:
            return route,"exact2"
    if len(body)==397:
        # BFS considers meals by depth. A later first witness cannot fit this clock.
        route,_ = guarantee(body,d,food)
        if route and len(route)<=400-h:
            return route,"exact3"
    seen = set(history)
    b,face,free = body,d,spaces(body)
    fallback = []
    for _ in range(400-h):
        a,_ = p0(b,face,food,free,b in seen)
        seen.add(b)
        fallback.append(a)
        pick = next((m for m in moves(b,face,free,food) if m[0]==a),None)
        if not pick:
            break
        _,x,face,free,eat = pick
        if eat:
            if len(b)==399 or tail_ok(x,b[-1],free):
                return fallback,"P0"
            break
        b = (x,)+b[:-1]
    route,_,_ = beam(body,d,food,steps=400-h)
    return (route,"beam") if route else (fallback,"fallback")


def investigate(row):
    # No environment RNG. Stop on food, collision or the residual no-food deadline.
    seen = set()
    for i,b,d,f,h,free,a in states(row):
        if h==0:
            seen.clear()
        lag = row["steps"]-i-1
        if lag in (0,1,5,10):
            seq,k = replanning(b,d,f,h,seen)
            pos,face,room = b,d,free
            for t,cmd in enumerate(seq,1):
                opt = next((m for m in moves(pos,face,room,f) if m[0]==cmd),None)
                if opt is None:
                    result = "collision"
                    break
                _,x,face,room,eat = opt
                if eat:
                    result = "food"
                    break
                pos = (x,)+pos[:-1]
            else:
                result = "timeout"
            yield dict(seed=row["seed"],lag=lag,step=i+1,length=len(b),head=b[0],food=f,hunger=h,
                       seen=len(seen),repeat=b in seen,action=a,b2=seq[0],kind=k,result=result,
                       duration=t,body=" ".join(map(str,b)),direction=d)
        seen.add(b)


def teacher_stats(p):
    """Measure teacher geometry and probe dependence on unfinished plans."""
    from .phase120_data import path
    rows,probes = [],[]
    for seed in VALID:
        guarded(p)
        p.update(detail=f"検証教師の身体配置と計画再現 {seed}")
        with np.load(path(seed)) as file:
            series = file["rows"]
        stats = Counter()
        body,free = START,spaces(START)
        seen = set()
        tested = set()
        for i,r in enumerate(series):
            h,d,f = int(r["hunger"]),int(r["face"]),int(r["food"])
            if h==0:
                seen.clear()
            tail,cut,density = geometry(body,free)
            stats["tail"] += tail
            stats["split_board"] += cut
            stats["density"] += density
            stats["high"] += len(body)>=350
            if len(body)>=350:
                stats["tail_high"] += tail
            if r["offset"] and r["plan"] and r["diff"] and int(r["start"]) not in tested:
                tested.add(int(r["start"]))
                seq,k = replanning(body,d,f,h,seen)
                probes.append(dict(seed=seed,step=i+1,length=len(body),hunger=h,plan=PLANS[r["plan"]],
                                   original=int(r["act"]),replan=seq[0],kind=k,changed=seq[0]!=int(r["act"])))
            seen.add(body)
            x = NEXT[body[0]][(d+TURNS[r["act"]])%4]
            if x<0:
                break
            if x!=f:
                free |= BITS[body[-1]]
                body = body[:-1]
            body = (x,)+body
            free &= ~BITS[x]
        rows.append(dict(seed=seed,steps=len(series),straight=int((series["act"]==0).sum()),**stats))
    table("teacher_geometry",rows)
    table("history",probes)


def analyze(p):
    p.stage("aggregation",detail="行動分布・最初の相違・退路喪失")
    teacher_stats(p)
    aggregate,by_seed,paired,episodes,diag = [],[],[],[],[]
    for split,name,seed,epoch,mode,_ in jobs():
        guarded(p)
        p.update(detail=f"{split} {name} epoch{epoch} {mode} 行動・空間分析")
        series = read(trace(split,name,epoch,mode))["rows"]
        if split=="dev":
            for row in series:
                episodes.append(dict(split=split,name=name,train_seed=seed,epoch=epoch,mode=mode,
                                     seed=row["seed"],score=row["food_eaten"],life=row["survival_steps"]))
            continue
        rows = [dict(split=split,name=name,train_seed=seed,mode=mode,**details(r)) for r in series]
        by_seed.append(dict(split=split,name=name,seed=seed,mode=mode,**summary(rows)))
        if split=="fixed" and mode=="M0":
            k = next((i for i,r in enumerate(rows) if r["avoidable"]),None)
            if k is not None:
                diag.extend(dict(name=name,**r) for r in investigate(series[k]))
        aggregate.extend(rows)
    summaries = []
    for split in ("fixed","new"):
        for mode in (MODES if split=="fixed" else ("M0",)):
            for method in ("I0","I1"):
                rows = [x for x in aggregate if x["split"]==split and x["mode"]==mode and x["name"][:2]==method]
                summaries.append(dict(split=split,method=method,mode=mode,**summary(rows)))
            for seed in SEEDS:
                a,b = sorted((r for r in by_seed if (r["split"],r["mode"],r["seed"])==(split,mode,seed)),
                             key=lambda r:r["name"])
                paired.append(dict(split=split,mode=mode,seed=seed,I0=a["score"],I1=b["score"],
                                   delta=b["score"]-a["score"],life_delta=b["life"]-a["life"]))
    for k,v in (("development",episodes),("autonomous",aggregate),("results",summaries),
                ("trials",by_seed),("paired",paired),("replanning",diag)):
        if v:
            table(k,v)

def restore_check(p):
    """Pure recomputation from the penultimate checkpoint, never used for selection."""
    d = design()
    p.stage("test",detail="最終保存区間を再計算",evaluated=0,total_evaluations=6)
    guarded(p,1400)
    rows,offsets = dataset(TRAIN)
    sampler = Sampling(rows,offsets)
    device = Boards(rows,offsets,"cuda")
    records = []
    for n,(name,seed) in enumerate(TRIALS):
        guarded(p)
        p.update(detail=f"{name} 最後の保存区間の重み・Adam・乱数状態を照合")
        prev,last = sorted((ROOT/name).glob("cp-*.pt"))
        saved,final = load(prev),load(last)
        for state in (saved,final):
            assert state["meta"]["design"]==d and state["meta"]["name"]==name
        init = model_at(name,0,"cpu")
        assert weights_id(init)==final["meta"]["initial"]
        match(load(ROOT/name/"model-5.pt")["model"],final["model"])
        batch = d["batch"]
        pos = saved["meta"]["steps"] - 4*len(rows)
        assert 0<pos<len(rows) and pos%batch==0
        ids = sampler.epoch(name,seed,5)
        t = Learner(device, seed, batch, d["precision"], saved)
        idx = torch.from_numpy(ids).cuda()
        for i in range(pos,len(ids),batch):
            t.run(idx[i:i+batch])
        match(t.snapshot(),{k:final[k] for k in ("model","adam","rng","cuda")})
        assert int(t.opt.state_dict()["state"][0]["step"])==d["updates_per_trial"]
        records.append(dict(name=name,seed=seed,start=saved["meta"]["steps"],steps=len(rows)-pos,
            initial=weights_id(init),final=weights_id(t.model),equal=True))
        p.update(evaluated=n+1)
        del t
    table("restore",records)


@torch.inference_mode()
def benchmark(p):
    from .cnn import cnn_network
    from .afterstate import candidates, Scorer
    from .phase113 import play
    p.stage("evaluation",detail="推論負荷比較・教師データから独立した開発盤面")
    timing = []
    # Current inputs are pre-encoded. Include host/device copies for CUDA.
    a = np.zeros((64,9,400),dtype=np.float32)
    teacher = play("B2",DEV.start)
    for i,b,d,f,h,free,act in states(teacher):
        if i==64:
            break
        encode(a[i],b,d,f,h)
    x = torch.from_numpy(a).reshape(-1,9,20,20)
    for method,rel in [("CNN","phase3/CNN-A/models/model-1000000.pt"),
                       ("AS1","phase10_5/AS1-A/models/model-4000000.pt"),
                       ("AS2","phase10_9/AS2-A/models/model-4000000.pt"),
                       ("I0-A",None),("I1-A",None)]:
        guarded(p)
        if rel:
            old = load(ROOT.parent/rel)
            model = cnn_network(old["config"])
            model.load_state_dict(old["online"])
        else:
            model = model_at(method,5,"cpu")
        for device in ("cpu","cuda"):
            model = model.to(device).eval()
            gpu = device=="cuda"
            is_as = method.startswith("AS")
            for batch in ((1,) if is_as else (1,64)):
                if is_as:
                    scorer = Scorer(model,device)
                    def run(i):
                        board = x[i%64,:8].numpy()
                        return scorer.infer(candidates(board,int(round(400*float(x[i%64,8,0,0])))))
                else:
                    inp = x[:batch,:model[0].in_channels].contiguous()
                    if gpu:
                        inp = inp.pin_memory()
                        buf = inp.cuda()
                        for _ in range(5):
                            model(buf)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                            result = model(buf)
                        def run(i):
                            buf.copy_(inp,non_blocking=True)
                            graph.replay()
                            return result.cpu()
                    else:
                        def run(i):
                            return model(inp)
                for i in range(12):
                    run(i)
                dt = timed(run,400 if batch==1 else 80,gpu)
                timing.append(dict(method=method,device=device,batch=batch,us=dt*1e6/batch,
                                   decisions_s=batch/dt))
    table("inference",timing)


def report(p):
    restore_check(p)
    benchmark(p)
    analyze(p)


def media(p):
    from .phase120_media import publish
    publish(p)
