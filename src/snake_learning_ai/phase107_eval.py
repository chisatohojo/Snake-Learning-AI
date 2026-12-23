"""AS2 1M/2M evaluation. Altered observations never enter the decision path."""
from dataclasses import replace
import json
from time import perf_counter

import numpy as np

from . import phase102, phase106
from .afterstate import OrderObservation, Scorer, evaluate_branches
from .phase102_analysis import probe
from .phase103 import guard, read, replace_result, write_json, load_protocol
from .phase106 import SEEDS, MODES, paths, check_base
from .phase107 import NAMES, ROOT, RUN, STEPS

METHODS = ("AS1","AS2")
AGES = (1,2)
ORDER = np.dtype([("action","u1"),("abs_u","f8"),("abs_q","f8")])


def location(m,trial):
    if m not in AGES or trial not in (*NAMES,*phase106.NAMES):
        raise ValueError("Not a paired AS1/AS2 trial")
    base = phase106.ROOT if trial.startswith("AS1-") else ROOT
    return base/f"{m}M"/trial


def records(m,trial,seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    with np.load(location(m,trial)/f"{seed}.npz",allow_pickle=False) as file:
        return {f:(file[f],json.loads(end)) for f,end in zip(MODES,file["ends"],strict=True)}


def changed_order(bs,reverse):
    """First generate real afterstates, then replace only the last plane in copies."""
    altered=[]
    for b in bs:
        planes=b.planes.copy()
        order=planes[7]
        if reverse:
            rank=np.rint(order*400)
            order[:]=np.where(rank>0,rank.max()+1-rank,0)/400
        else:
            order.fill(0)
        altered.append(replace(b,planes=planes))
    return altered


class OrderProbe:
    def __init__(self,scorer):
        self.scorer=scorer
        self.rows=[]

    def __call__(self,bs,values):
        u,q=values[:2]
        valid=[not b.terminated for b in bs]
        row=[]
        for reverse in (False,True):
            alt=self.scorer.infer(changed_order(bs,reverse))
            alt_q=evaluate_branches(bs,alt)
            assert np.isfinite(alt).all()
            row.append((int(alt_q.argmax()),float(np.abs(alt-u)[valid].sum()),
                        float(np.abs(alt_q-q).sum())))
        self.rows.append(row)


def model_run(p,m,trial,index,verify,*,run=RUN,total=4000,post_seconds=260):
    folder=run.root/f"{m}M"/trial
    folder.mkdir(parents=True,exist_ok=True)
    if m==1:
        refs=read(phase102.ROOT/trial/"fixed.json")["rows"]
        assert [r["seed"] for r in refs]==list(SEEDS)
    scorer=Scorer(run.load(trial,m*1000000),"cuda")
    assert scorer.channels==8
    start=perf_counter()
    with OrderObservation(load_protocol().make_env()) as env:
        for i,seed in enumerate(SEEDS):
            guard(p,768)
            path=folder/f"{seed}.npz"
            # The independent second pass omits all OOD calls, testing noninterference.
            monitor=None if verify else OrderProbe(scorer)
            traces,ends=paths(env,seed,scorer,observe_base=monitor)
            if m==1:
                check_base(refs[i],traces[0],ends[0])
            arrays={mode:traces[j] for j,mode in enumerate(MODES)}
            arrays["ends"]=np.array([json.dumps(ends[j],sort_keys=True) for j in range(4)])
            if not verify:
                arrays["order"]=np.array(monitor.rows,dtype=ORDER)
                assert arrays["order"].shape==(len(traces[0]),2)
            if verify or path.exists():
                with np.load(path,allow_pickle=False) as file:
                    for key,value in arrays.items():
                        if not np.array_equal(file[key],value):
                            raise ValueError((m,trial,seed,key))
            else:
                tmp=path.with_suffix(".part")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream,**arrays)
                replace_result(tmp,path)
            speed=4*(i+1)/(perf_counter()-start)
            count=index*400+(i+1)*4
            p.update(evaluated=2500+min(count,total),score=ends[0]["food_eaten"],
                     remaining_s=(2*total-count)/speed+post_seconds,
                     detail=f"{'再照合' if verify else '固定評価＋順序診断'} {m}M {trial} {count-total*int(verify)}/{total} · {speed:.1f} 件/秒")
    elapsed=perf_counter()-start
    write_json(folder/("reproduced.json" if verify else "evaluated.json"),
               dict(seconds=elapsed,episodes=400,verified=verify,order_norm=float(scorer.model[0].weight[:,7].norm())))
    print(m,trial,verify,elapsed,flush=True)


def fixed(p):
    assert list(SEEDS)==list(load_protocol().seeds("comparison"))
    for trial in NAMES:
        assert read(ROOT/trial/"verified.json")["exact"]
    for verify in (False,True):
        for m in AGES:
            for j,(name,seed) in enumerate(NAMES.items()):
                index=int(verify)*10+(m-1)*5+j
                p.stage("evaluation",trial=name,seed=seed,
                        detail=f"{m}M {name} {'再現性検証' if verify else '固定評価'}")
                guard(p,1024)
                model_run(p,m,name,index,verify)
    write_json(ROOT/"fixed-verified.json",dict(checked=4000,reference=500))
    p.stage("aggregation",detail="開発軌跡の活性化・U/Q分布")
    for name in NAMES:
        for step in STEPS:
            guard(p,768)
            dest=ROOT/name/f"probe-{step}.json"
            if not dest.exists():
                p.update(trial=name,seed=NAMES[name],detail=f"{name} {step:,} 活性率")
                dev=read(ROOT/name/f"dev-{step}.json")["rows"]
                write_json(dest,probe(p,name,step,dev,loader=RUN.load,check=guard))
