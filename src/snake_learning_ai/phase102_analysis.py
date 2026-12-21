"""Phase 10.2. Keep action selection, descriptive replays, and forced branches separate."""
from collections import Counter, defaultdict
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch

from .afterstate import OrderObservation, Scorer, candidates, evaluate_branches
from .game import DIRECTIONS
from .phase906_space import band, cell
from .phase100 import ROOT as PRIOR
from .phase100_eval import space, exposure
from .phase101 import episode
from .phase102 import (LIMIT, PLAN, ROOT, SEEDS, TRIALS, guard, load, load_protocol,
                       read, write_json)


def fixed(p):
    seeds = list(load_protocol().seeds("comparison"))
    assert seeds == list(range(2000000,2000100))
    for verify in (False, True):
        start = perf_counter()
        for i, name in enumerate(TRIALS):
            assert read(ROOT/name/"verified.json")["exact"]
            path = ROOT/name/"fixed.json"
            marker = ROOT/name/"reproduced.json"
            if (marker if verify else path).exists():
                continue
            guard(p,600)
            p.stage("test" if verify else "evaluation", trial=name, seed=SEEDS[name[-1]],
                    evaluated=6000 if verify else 5000+100*i, detail=name+" 固定M0")
            before = perf_counter()
            scorer = Scorer(load(name,LIMIT),"cuda")
            rows = []
            reference = read(path)["rows"] if verify else None
            with OrderObservation(load_protocol().make_env()) as env:
                for j, seed in enumerate(seeds):
                    guard(p)
                    result = episode(env,seed,scorer)[0]
                    if verify:
                        assert reference[j] == result, (name,seed)
                    else:
                        p.evaluation(result["food_eaten"])
                    rows.append(result)
                    k = i*100+j+1
                    label = "再読込照合" if verify else "固定評価"
                    p.update(detail=f"開発5,000件 {label} {k}/1000",
                             remaining_s=(perf_counter()-start)/k*(1000-k))
            elapsed = perf_counter()-before
            if verify:
                write_json(marker, dict(exact=True,n=len(rows),seconds=elapsed))
            else:
                write_json(path,dict(rows=rows,seconds=elapsed))
            del scorer
            print(name, "reproduced" if verify else "fixed", elapsed, flush=True)
    p.update(evaluated=6000)


def key(game,obs):
    return tuple(map(cell,game.snake)), game.direction, int(obs[2].argmax())


def bite(body, direction, food):
    for a, turn in enumerate((0,-1,1)):
        dx,dy = DIRECTIONS[(direction+turn)%4]
        if (body[0]%20+dx,body[0]//20+dy) == (food%20,food//20):
            return a
    return None


def trace(env,row,spatial,*,cycle_origin=False,bucket=band):
    """Event outcomes end at the next bite or episode end, never after a later meal."""
    obs,_ = env.reset(seed=row["seed"])
    game = env.unwrapped._game
    seen, events, states = {}, [], []
    first_loop = None
    for i,a in enumerate(row["actions"]):
        k = key(game,obs)
        if k in seen and first_loop is None:
            first_loop = seen[k] if cycle_origin else i
        b = bite(*k)
        if b is not None:
            events.append(dict(seed=row["seed"],i=i,a=a,b=b,length=len(k[0]),band=band(len(k[0])),
                               unique=k not in seen,taken=a==b))
        seen.setdefault(k,i)
        if spatial:
            states.append(space(game,obs))
        obs,r,_,_,info = env.step(a)
        assert (r==1) == (a==b)
    assert info["food_eaten"]==row["food_eaten"] and info["end_reason"]==row["end_reason"]
    hit = info["end_reason"].endswith("_collision")
    if "loop" in row:
        assert row["loop"] == (first_loop is not None)
    follow = None
    for e in reversed(events):
        if e["taken"]:
            follow = e["i"]
        last = follow is None
        e.update(delay=None if last else follow-e["i"], collision=last and hit,
                 cycle=last and first_loop is not None)
        if cycle_origin:
            e["precycle"] = first_loop is None or e["i"]<first_loop
    assert sum(e["taken"] for e in events)==info["food_eaten"]
    windows = []
    if spatial and hit and not states[-1]["safe"]:
        for lag in (0,1,3,5,10,20):
            if lag < len(states):
                windows.append(dict(seed=row["seed"],lag=lag,final_length=info["length"],
                                    **states[-1-lag]))
    return events, windows, exposure(states,info["end_reason"],bucket=bucket)


def sample(events,name):
    spec = PLAN["counterfactual"]
    rng = np.random.default_rng([spec["sample_seed"],TRIALS.index(name)])
    chosen = defaultdict(list)
    for k in PLAN["bands"]:
        rows = [e for e in events if e["unique"] and not e["taken"] and e["band"]==k]
        for idx in rng.choice(len(rows),min(len(rows),spec["max_per_stratum"]),replace=False):
            e = rows[idx]
            chosen[e["seed"]].append(e)
    return chosen


def fork(env, source, scorer, forced=None, frames=None, *, spatial=None):
    """Copy the ordered snake, hunger, board and draw generator. Never call step on source."""
    env.reset(seed=0)
    game = env.unwrapped._game = deepcopy(source)
    obs = env.observation(env.unwrapped._observation(game))
    seen, actions = set(), []
    loop = False
    maintained = 0
    previous = None
    for i in range(PLAN["counterfactual"]["horizon"]):
        k = key(game,obs)
        repeated = k in seen
        seen.add(k)
        loop |= repeated
        bs = candidates(obs,game.steps_without_food)
        u = scorer.infer(bs)
        q = evaluate_branches(bs,u)
        a = forced if i==0 and forced is not None else int(q.argmax())
        if i==0:
            first = float(q[a])
        if frames is not None:
            from .phase102_media import frame
            f = frame(k,bs,u,q,a,previous,repeated)
            previous = f["tail"]
            frames.append(f)
        actions.append(a)
        obs,_,end,cut,_ = env.step(a)
        if not game.end_reason or cut:
            point = space(game,obs)
            maintained += int(point["tail"])
            if spatial is not None:
                spatial.append(point)
        if end or cut:
            break
    survival = game.survival_steps-source.survival_steps
    hit = (game.end_reason or "").endswith("_collision")
    return dict(q=first,gain=len(game.snake)-len(source.snake),survival=survival,
                collision=hit,loop=loop,tail_steps=maintained,won=game.end_reason=="board_filled",
                end=game.end_reason or "horizon"),actions


def branch(p,name,rows,events,scorer,*,check=guard):
    chosen = sample(events,name)
    results = []
    protocol = load_protocol()
    with OrderObservation(protocol.make_env()) as env, OrderObservation(protocol.make_env()) as copy:
        for row in rows:
            seed = row["seed"]
            if seed not in chosen:
                continue
            check(p)
            targets = {e["i"]:e for e in chosen[seed]}
            env.reset(seed=seed)
            game = env.unwrapped._game
            for i,a in enumerate(row["actions"]):
                if i in targets:
                    event = targets[i]
                    rng = deepcopy(game.rng.bit_generator.state)
                    before = game.info(), tuple(game.snake), game.direction, game.board.tobytes()
                    actual,moves = fork(copy,game,scorer)
                    assert moves == row["actions"][i:i+100]
                    taken,other = fork(copy,game,scorer,event["b"])
                    assert taken["gain"] >= 1 and other[0] != a
                    assert rng == game.rng.bit_generator.state
                    assert before == (game.info(),tuple(game.snake),game.direction,game.board.tobytes())
                    results.append(dict(name=name,**event,
                                        **{"actual_"+k:v for k,v in actual.items()},
                                        **{"bite_"+k:v for k,v in taken.items()}))
                env.step(a)
    return results

@torch.no_grad()
def probe(p,name,step,rows,*,loader=load,check=guard):
    model = loader(name,step)
    scorer = Scorer(model,"cuda")
    tensors = []
    hook = model[-2].register_forward_hook(lambda module,args,y: tensors.append(y))
    order = name.startswith("AS2")
    count = positive = valid = 0
    stats = Counter()
    uu,qq = [],[]
    with OrderObservation(load_protocol().make_env()) as env:
        for row in rows:
            check(p)
            obs,_ = env.reset(seed=row["seed"])
            for i,a in enumerate(row["actions"]):
                if i%PLAN["probe_interval"]==0:
                    bs = candidates(obs,env.unwrapped._game.steps_without_food)
                    used = [j for j,b in enumerate(bs) if not b.terminated]
                    u = scorer.infer(bs)
                    q = evaluate_branches(bs,u)
                    assert int(q.argmax())==a and np.isfinite(u).all() and np.isfinite(q).all()
                    positive += int((tensors[-1][used]>0).sum())
                    valid += len(used)
                    count += 1
                    uu.extend(u[used].tolist())
                    qq.extend(q.tolist())
                    if order:
                        reverse = []
                        for b in bs:
                            rank = (b.planes[7]*400).round()
                            reverse.append(np.where(rank>0,rank.max()+1-rank,0)/400)
                            b.planes[7].fill(0)
                        for change in ("zero","reverse"):
                            if change=="reverse":
                                for b,r in zip(bs,reverse,strict=True):
                                    b.planes[7] = r
                            other = evaluate_branches(bs,scorer.infer(bs))
                            stats[change] += int(other.argmax()!=a)
                            stats[change+"_q"] += float(np.abs(q-other).mean())
                obs = env.step(a)[0]
    hook.remove()
    actions = Counter(a for r in rows for a in r["actions"])
    out = dict(name=name,step=step,probes=count,valid=valid,activation=positive/(128*valid),
               inactive=positive==0,single=len(actions)==1,order_norm=float(model[0].weight[:,7].norm()) if order else None,
               straight=actions[0],left=actions[1],right=actions[2])
    for key_,data in (("u",uu),("q",qq)):
        for f in ("min","mean","std","max"):
            out[key_+"_"+f] = float(getattr(np,f)(data))
    for m in ("zero","reverse"):
        out[m+"_changed"] = stats[m] if order else None
        out[m+"_q_mae"] = stats[m+"_q"]/count if order else None
    return out


def spatial_scan(p,name,rows):
    bands,windows,events = [],[],[]
    with OrderObservation(load_protocol().make_env()) as env:
        for row in rows:
            guard(p)
            e,w,b = trace(env,row,True)
            bands.extend(dict(name=name,seed=row["seed"],length=k,**v) for k,v in b.items())
            windows.extend(w)
            events.extend(e)
    return dict(bands=bands,windows=windows,events=events)


def analysis(p):
    p.stage("aggregation",detail="固定M0・退路喪失・餌の見送りと即時取得の比較")
    for name in TRIALS:
        target = ROOT/name
        assert read(target/"reproduced.json")["exact"]
        for step in range(100000,LIMIT+1,100000):
            out = target/f"probe-{step}.json"
            if out.exists():
                continue
            guard(p,500)
            p.update(trial=name,seed=SEEDS[name[-1]],detail=f"{name} {step:,} 開発入力感度・餌の機会")
            rows = read(target/f"dev-{step}.json")["rows"]
            diag = probe(p,name,step,rows)
            with OrderObservation(load_protocol().make_env()) as env:
                events = [e for row in rows for e in trace(env,row,False)[0]]
            write_json(out,dict(probe=diag,events=events))
        dest = target/"analysis.json"
        if not dest.exists():
            p.update(detail=f"{name} 固定100件・退路と分岐")
            rows = read(target/"fixed.json")["rows"]
            data = spatial_scan(p,name,rows)
            data["branches"] = branch(p,name,rows,data["events"],Scorer(load(name,LIMIT),"cuda"))
            write_json(dest,data)
            print(name,"branches",len(data["branches"]),flush=True)
    # Reuse the two archived M0 action streams, with exactly the same definitions.
    for prefix in ("Wide-","Order-"):
        for label in SEEDS:
            name = prefix+label
            path = ROOT/(name+".json")
            if path.exists():
                continue
            p.update(detail=f"{name} 旧M0行動列の再生")
            folder = PRIOR/"fixed"/name
            actions = read(folder/"actions.json")
            rows = [dict(r,actions=actions[str(r["seed"])]) for r in read(folder/"episodes.json")
                    if r["evaluation"]=="M0"]
            assert len(rows)==100
            write_json(path,spatial_scan(p,name,rows))


def report(p):
    from .phase102_report import publish
    publish(p)


def replay(p):
    from .phase102_media import publish
    publish(p)
