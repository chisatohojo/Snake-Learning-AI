"""Frozen AS1 inference. Split synchronized episodes only on a decision disagreement."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json

import numpy as np

from .afterstate import OrderObservation, Scorer, candidates, evaluate_branches
from .phase103 import guard, replace_result, load_protocol, read
from .phase105 import RUN, NAMES
from .phase105_analysis import source
from .phase3 import configure
from .phase906_space import BITS, FULL, flood, neighbors
from .progress import Progress

ROOT = Path("outputs/phase10_6")
PUBLIC = Path("docs/phase10_6-results")
OLD = Path("docs/phase10_5-results")
MODES = ("F0", "F1", "F2", "F3")
SEEDS = range(2000000, 2000100)
BUDGETS = range(1, 5)
PLAN = dict(
    base="cfe548dca7f8f9ad25d56f46fbafca6db1280a4c", training=False,
    trial_seeds=NAMES, millions=list(BUDGETS), environment=[20,20,3,400],
    fixed_inclusive=[SEEDS.start, SEEDS.stop-1], gamma=0.99, inference="float32, first argmax straight/left/right",
    F0="unchanged AS1", F1="nonterminal U=max(raw,-1), including timeout. True terminal Q=r",
    F2="ordered body + direction + food repeat within current food interval: take available skipped food",
    F3="F1 then F2", primary="4M F1,F2,F3 minus F0, all episodes through termination",
    secondary="1M,2M,3M; compare F3-F1 and F3-F2. Report raw-Q tie preference disagreements only",
    bootstrap=dict(seed=106010, draws=50000, unit="paired training seed", percentiles=[2.5,97.5]),
    statistics="equal trial weight; sample SD of trial means; steps/food excludes zero; missing denominator=null",
    reach=[30,40,50,60,70,80,90,100], score_lt=[10,20,30], score_ge=[50,60,70,80,100],
    decomposition="min(score,50) + excess; descriptive",
    space="pre-action length, static tail endpoint, previous tail path lost, shared exact length min exposure",
    events="zero based. One cycle per food interval with repeat. Escape=eat on repeat; report subsequent recurrence separately",
    delay="remaining noncollision steps including intervention. First changed action vs matched baseline to end",
    ties="created equal Q among previously unequal safe actions, rank by Q then index",
    causes="wall/self/timeout/clear exclusive, forced/avoidable partition collisions",
    verification="two independent model loads; share identical prefixes only within one seed and pass"
)

# Terminal U is not used. Keep the raw network output for audit, and flag such rows.
TRACE = np.dtype([
    ("u","<3f4"), ("q","<3f4"), ("bounded_u","<3f4"), ("bounded_q","<3f4"),
    ("reward","3i1"), ("terminal","3?"), ("raw","u1"), ("bounded","u1"), ("action","u1"),
    ("origin","i4"), ("length","u2"), ("free","u2"), ("tail","?"), ("split","?"),
])


def freeze():
    plan = dict(PLAN, models={})
    for m in BUDGETS:
        for name in NAMES:
            step = m*1000000
            model = source(step)/name/"models"/f"model-{step:07d}.pt"
            plan["models"][model.as_posix()] = hashlib.sha256(model.read_bytes()).hexdigest()
    for folder in (ROOT, PUBLIC):
        folder.mkdir(exist_ok=True, parents=True)
        path = folder/"design.json"
        if path.exists():
            if read(path) != plan:
                raise ValueError("Plan or model changed")
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(plan, indent=2)+"\n", encoding="utf8")
            replace_result(tmp,path)


def decide(bs, u, repeat):
    q = evaluate_branches(bs, u)
    if not np.isfinite(u).all() or not np.isfinite(q).all():
        raise FloatingPointError("AS1")
    raw = int(q.argmax())
    rewards = tuple(b.reward for b in bs)
    terminal = tuple(b.terminated for b in bs)
    corrected, bounded_q, bounded = u, q, raw
    if u.min() < -1:
        corrected = np.where(terminal, u, np.maximum(u, np.float32(-1)))
        bounded_q = evaluate_branches(bs, corrected)
        bounded = int(bounded_q.argmax())
    # Only one adjacent cell can contain food.
    eat = rewards.index(1) if repeat and 1 in rewards else None
    actions = (raw, bounded, raw if eat is None else eat, bounded if eat is None else eat)
    return actions, (u, q, corrected, bounded_q, rewards, terminal, raw, bounded)


def visit(seen, body, direction, food, i):
    key = (body, direction, food)
    origin = seen.setdefault(key, i)
    return origin if origin != i else -1


def reset_history(seen, reward, done):
    if reward == 1 or done:
        seen.clear()


def space(body):
    head = BITS[body[0]]
    reached = flood(head, FULL ^ sum(BITS[k] for k in body))
    free = reached.bit_count()-1
    return free, bool(neighbors(reached) & BITS[body[-1]]), free < 400-len(body)


def paths(env, seed, scorer, modes=range(4), *, observe_base=None):
    """A shared prefix has exactly the same simulator, food RNG and visit history."""
    traces, ends = {}, {}

    def walk(obs, active, history, rows):
        while True:
            game = env.unwrapped._game
            body = tuple(y*20+x for x,y in game.snake)
            origin = visit(history, body, game.direction, int(obs[2].argmax()), game.steps)
            bs = candidates(obs, game.steps_without_food)
            actions, values = decide(bs, scorer.infer(bs), origin >= 0)
            if observe_base is not None and 0 in active:
                observe_base(bs, values)
            fields = (origin, len(body), *space(body))
            groups = defaultdict(list)
            for mode in active:
                groups[actions[mode]].append(mode)
            for a, subset in groups.items():
                split = len(groups)>1
                if split:
                    env.unwrapped._game = deepcopy(game)
                seen = history.copy() if split else history
                output = rows.copy() if split else rows
                output.append((*values,a,*fields))
                next_obs,r,end,cut,info = env.step(a)
                assert (r,end,cut)==(bs[a].reward,bs[a].terminated,bs[a].truncated)
                reset_history(seen, r, end or cut)
                if end or cut:
                    array = np.array(output, dtype=TRACE)
                    for mode in subset:
                        traces[mode], ends[mode] = array, info
                elif split:
                    walk(next_obs, subset, seen, output)
                else:
                    obs = next_obs
            if split or end or cut:
                return

    walk(env.reset(seed=seed)[0], modes, {}, [])
    return traces, ends


def check_base(ref, trace, info):
    assert all(ref[k]==v for k,v in info.items())
    assert trace["action"].tolist()==ref["actions"]
    assert ref["loop"]==bool((trace["origin"]>=0).any())


def location(m,name):
    return ROOT/f"{m}M"/name


def run_model(p,m,name,index,verify):
    folder = location(m,name)
    folder.mkdir(parents=True, exist_ok=True)
    refs = read(source(m*1000000)/name/"fixed.json")["rows"]
    assert [r["seed"] for r in refs]==list(SEEDS)
    scorer = Scorer(RUN.load(name,m*1000000),"cuda")
    start = perf_counter()
    with OrderObservation(load_protocol().make_env()) as env:
        for i,ref in enumerate(refs):
            guard(p,768)
            seed = ref["seed"]
            traces, ends = paths(env,seed,scorer)
            check_base(ref,traces[0],ends[0])
            path = folder/f"{seed}.npz"
            arrays = {mode:traces[j] for j,mode in enumerate(MODES)}
            arrays["ends"] = np.array([json.dumps(ends[j],sort_keys=True) for j in range(4)])
            if verify or path.exists():
                with np.load(path,allow_pickle=False) as data:
                    assert all(np.array_equal(data[k],v) for k,v in arrays.items())
            else:
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as out:
                    np.savez_compressed(out, **arrays)
                replace_result(tmp,path)
            speed = 4*(i+1)/(perf_counter()-start)
            count = index*400 + (i+1)*4
            p.update(evaluated=min(count,8000), transitions=count, trial_steps=(i+1)*4,
                     score=ends[3]["food_eaten"], remaining_s=(16000-count)/speed,
                     detail=f"{'再照合' if verify else '固定評価'} {m}M {name} F0〜F3 {i+1}/100 · {speed:.1f} 件/秒")
    print(index+1, m,name, round(perf_counter()-start,1),flush=True)


def run(p):
    assert list(load_protocol().seeds("comparison"))==list(SEEDS)
    guard(p,3200)
    freeze()
    with configure("cuda",1):
        for verify in (False,True):
            for m in BUDGETS:
                for j,name in enumerate(NAMES):
                    index = int(verify)*20+(m-1)*5+j
                    p.stage("evaluation",trial=name,seed=NAMES[name],trial_steps=0,trial_total=400,
                            method="AS1 推論介入 / 評価＋再照合",unit="件",transitions=index*400,
                            total_transitions=16000,done_trials=index,total_trials=40,
                            total_evaluations=8000,detail=f"{m}M {name} 読込")
                    guard(p,768)
                    run_model(p,m,name,index,verify)
            freeze()
    p.update(done_trials=40,detail="8,000件と再照合8,000件が一致")
    (ROOT/"verified.json").write_text(json.dumps(dict(exact=8000, reference=2000)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","evaluate","analysis","replay"))
    stage=parser.parse_args().stage
    if stage=="freeze":
        freeze()
        return
    with Progress(ROOT,"10.6",resume=(ROOT/"status.json").exists()) as p:
        if stage=="evaluate":
            run(p)
        elif stage=="analysis":
            from .phase106_analysis import analyze
            analyze(p)
        else:
            from .phase106_media import publish
            publish(p)


if __name__=="__main__":
    main()
