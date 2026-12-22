"""Read-only M0 path diagnostics and first-move counterfactuals."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from statistics import mean

from .phase100_eval import space
from .phase102_analysis import trace, branch, fork, probe
from .phase103 import (PLAN, ROOT, START, STOP, STEPS, NAMES, OrderObservation, Scorer,
                       guard, load, load_protocol, old, read, write_json)

BASE, FIRST, SECOND = "Base-2M","AS1-1M","AS1-2M"
GROUPS = (BASE,FIRST,SECOND)


def records(name,group):
    if group==BASE:
        wide = "Wide-"+name[-1]
        path = Path("outputs/phase4_2")/wide/"fixed-traces.jsonl.gz"
        with gzip.open(path,"rt",encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        saved = read(Path("outputs/phase9_0/fixed")/f"{wide}-2000000.json")
        ref = {r["seed"]:r for r in saved if r["evaluation"]=="M0"}
        for r in rows:
            original = ref[r["seed"]]
            assert original["train_seed"]==NAMES[name]
            assert all(r[k]==original[k] for k in ("steps","end_reason","food_eaten","policy"))
    else:
        root = old.ROOT if group==FIRST else ROOT
        assert read(root/name/"reproduced.json")["exact"]
        rows = read(root/name/"fixed.json")["rows"]
    assert [r["seed"] for r in rows]==list(load_protocol().seeds("comparison"))
    return rows


def scan(p,name,group,rows,*,baseline=BASE):
    fixed,events,bands = [],[],[]
    with OrderObservation(load_protocol().make_env()) as env:
        for r in rows:
            guard(p)
            e,_,lengths = trace(env,r,True,cycle_origin=True,bucket=int)
            events.extend(e)
            bands.extend(dict(name=name,seed=r["seed"],length=k,**v) for k,v in lengths.items())
            flags = {flag:sum(c[flag] for c in lengths.values()) for flag in ("avoidable","forced")}
            if group==baseline:
                loop = repeated(env,r)
            else:
                loop = r["loop"]
                assert all(flags[k]==r["counts"][k] for k in flags)
            fixed.append(dict(group=group,policy=r.get("policy",name),train_seed=NAMES[name],
                              changed=0,loop=loop,steps_per_food=r["steps"]/r["food_eaten"] if r["food_eaten"] else None,
                              **flags,**{k:r[k] for k in ("seed","food_eaten","length","steps","survival_steps",
                                                           "won","end_reason","occupancy")}))
    return dict(fixed=fixed,events=events,bands=bands)


def repeated(env,row):
    obs,_ = env.reset(seed=row["seed"])
    g = env.unwrapped._game
    seen = set()
    for a in row["actions"]:
        state = tuple(g.snake),g.direction,int(obs[2].argmax())
        if state in seen:
            return True
        seen.add(state)
        obs = env.step(a)[0]
    return False


def classify(lag,actual,chosen,outputs):
    assert len(outputs)==3 and outputs[chosen]==actual and actual["survival"]==lag
    other = [r for i,r in enumerate(outputs) if i!=chosen]
    best = max(other,key=lambda r:(r["survival"],r["gain"]))
    return dict(safe_alt=any(r["survival"]>=1 for r in other),
                beyond=best["survival"]>lag,extra10=best["survival"]>=lag+10,
                extra50=best["survival"]>=lag+50,
                extension=best["survival"]-lag,gain_delta=best["gain"]-actual["gain"],
                actual_gain=actual["gain"],best=best["action"])


def branch_point(env,copy,scorer,row,lag):
    g = env.unwrapped._game
    i = g.steps
    assert i==len(row["actions"])-lag-1
    a = row["actions"][i]
    before = deepcopy(g)
    state = space(g,env.observation(env.unwrapped._observation(g)))
    outcomes = []
    for b in range(3):
        path = []
        r,moves = fork(copy,g,scorer,None if a==b else b,spatial=path)
        if a==b:
            assert moves==row["actions"][i:] and r["end"]==row["end_reason"]
            assert len(g.snake)+r["gain"]==row["length"]
        assert r["survival"]==len(path)+int(r["won"])
        outcomes.append(dict(action=b,selected=b==a,safe_now=r["survival"]>0,
                             free_after=path[0]["free"] if path else None,
                             tail_after=path[0]["tail"] if path else None,
                             mean_free=mean(s["free"] for s in path) if path else None,
                             tail_rate=r["tail_steps"]/len(path) if path else None,
                             **r))
    assert g.snake==before.snake and g.info()==before.info() and g.direction==before.direction
    assert g.rng.bit_generator.state==before.rng.bit_generator.state and (g.board==before.board).all()
    return dict(seed=row["seed"],i=i,lag=lag,chosen=a,final_length=row["length"],
                **state,**classify(lag,outcomes[a],a,outcomes)),outcomes


def trapped(p,name,group,rows,fixed,scorer):
    points,arms = [],[]
    protocol = load_protocol()
    with OrderObservation(protocol.make_env()) as env,OrderObservation(protocol.make_env()) as copy:
        for row,summary in zip(rows,fixed,strict=True):
            if not summary["forced"]:
                continue
            guard(p,192)
            env.reset(seed=row["seed"])
            for i,a in enumerate(row["actions"]):
                lag = len(row["actions"])-1-i
                if lag in PLAN["lags"]:
                    point,outcomes = branch_point(env,copy,scorer,row,lag)
                    points.append(point)
                    arms.extend(dict(seed=row["seed"],lag=lag,**r) for r in outcomes)
                env.step(a)
            p.update(detail=f"{group} {name} 全方向衝突 {len(points):,}盤面・{len(arms):,}分岐")
    return dict(points=points,arms=arms)


def analysis(p):
    p.stage("aggregation",detail="開発軌跡の入力診断と固定比較・閉じ込め分析")
    assert PLAN["horizon"]==old.PLAN["counterfactual"]["horizon"]==100
    for name,seed in NAMES.items():
        assert read(ROOT/name/"reproduced.json")["exact"]
        p.update(trial=name,seed=seed)
        for step in STEPS:
            path = ROOT/name/f"probe-{step}.json"
            if not path.exists():
                guard(p,768)
                p.update(detail=f"{name} {step:,} 開発軌跡・活性率")
                rows = read(ROOT/name/f"dev-{step}.json")["rows"]
                write_json(path,probe(p,name,step,rows,loader=load,check=guard))
        for group in GROUPS:
            guard(p,768)
            dest = ROOT/name/(group+".json")
            if dest.exists():
                continue
            p.update(detail=f"{group} {name} 固定100件・退路再生")
            rows = records(name,group)
            data = scan(p,name,group,rows)
            if group!=BASE:
                scorer = Scorer(load(name,START if group==FIRST else STOP),"cuda")
                data["branches"] = (read(old.ROOT/name/"analysis.json")["branches"] if group==FIRST
                                    else branch(p,name,rows,data["events"],scorer,check=guard))
                data.update(trapped(p,name,group,rows,data["fixed"],scorer))
                del scorer
            write_json(dest,data)
            print(name,group,len(data.get("arms",[])),flush=True)


def report(p):
    from .phase103_report import publish
    publish(p)


def replay(p):
    from .phase103_media import publish
    publish(p)
