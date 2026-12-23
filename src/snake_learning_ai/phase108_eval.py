"""Frozen AS2 evaluation. Previous trajectories are read only."""
import csv
import json
from statistics import mean

import numpy as np

from . import phase106, phase107
from .phase102_analysis import probe
from .phase103 import guard, load_protocol, read, write_json
from .phase106 import MODES, SEEDS
from .phase107_eval import model_run
from .phase108 import ROOT, RUN, NAMES, STEPS, STOP, PLAN

METHODS = ("AS1","AS2")
AGES = tuple(PLAN["fixed_millions"])


def location(m,trial):
    if m not in AGES or trial not in (*phase106.NAMES,*NAMES):
        raise ValueError((m,trial))
    if trial.startswith("AS1"):
        return phase106.location(m,trial)
    return (ROOT if m==3 else phase107.ROOT)/f"{m}M"/trial


def records(m,trial,seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    with np.load(location(m,trial)/f"{seed}.npz",allow_pickle=False) as z:
        return {f:(z[f],json.loads(end)) for f,end in zip(MODES,z["ends"],strict=True)}


def audit_previous():
    """Recompute from episode-level CSV, independent of the Phase 10.7 summary."""
    with (phase107.PUBLIC/"fixed.csv").open(encoding="utf8") as fp:
        rows={(int(r["m"]),r["trial"],int(r["seed"])):r for r in csv.DictReader(fp) if r["mode"]=="F0"}
    assert len(rows)==2000
    results={}
    for method,expected in zip(METHODS,([364,199,65,15],[372,237,73,7])):
        lengths=[int(v["length"]) for (m,t,_),v in rows.items() if m==2 and t.startswith(method)]
        counts=[sum(x>=l for x in lengths) for l in (40,50,60,70)]
        assert counts==expected
        results[method]=[round(100*y/x,2) for x,y in zip(counts,counts[1:])]
    deltas=[]
    for name,expected in zip(NAMES,([1,2],[1,16],[14,1],[2,2],[7,0]),strict=True):
        assert [sum(int(rows[m,name,s]["cycles"])>0 for s in SEEDS) for m in (1,2)]==expected
        deltas.append(mean(int(rows[2,name,s]["food_eaten"])-int(rows[2,name.replace("AS2","AS1"),s]["food_eaten"]) for s in SEEDS))
    e70=sum(int(rows[2,"AS2-E",s]["length"])>=70 for s in SEEDS)
    assert (round(mean(deltas),3),round(mean(deltas[:-1]),3),e70)==(.712,.075,5)
    return dict(results,delta=mean(deltas),excluding_e=mean(deltas[:-1]),e70=e70)


def fixed(p):
    assert list(SEEDS)==list(load_protocol().seeds("comparison"))
    assert all(read(ROOT/t/"verified.json")["exact"] for t in NAMES)
    write_json(ROOT/"prior.json",audit_previous())
    for repeat in (False,True):
        for j,(name,seed) in enumerate(NAMES.items()):
            p.stage("evaluation",trial=name,seed=seed,detail=f"{name} 300万 {'再現性照合' if repeat else '固定評価'}")
            guard(p,1024)
            model_run(p,3,name,5*int(repeat)+j,repeat,run=RUN,total=2000,post_seconds=550)
    write_json(ROOT/"fixed-verified.json",dict(exact=2000))
    p.stage("aggregation",detail="学習安定性・活性率の確認")
    for name in NAMES:
        for step in STEPS:
            guard(p,768)
            dest=ROOT/name/f"probe-{step}.json"
            if not dest.exists():
                p.update(trial=name,seed=NAMES[name],detail=f"{name} {step:,} 活性率")
                dev=read(ROOT/name/f"dev-{step}.json")["rows"]
                write_json(dest,probe(p,name,step,dev,loader=RUN.load,check=guard))
