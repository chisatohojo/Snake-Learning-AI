"""Frozen AS2 evaluation. Previous trajectories are read only."""
import csv
import json
from statistics import mean

import numpy as np

from . import phase106, phase107, phase108
from .phase102_analysis import probe
from .phase103 import guard, load_protocol, read, write_json
from .phase106 import MODES, SEEDS
from .phase107_eval import model_run
from .phase109 import ROOT, RUN, NAMES, STEPS, STOP, PLAN

METHODS = ("AS1","AS2")
AGES = tuple(PLAN["fixed_millions"])


def location(m,trial):
    if m not in AGES or trial not in (*phase106.NAMES,*NAMES):
        raise ValueError((m,trial))
    if trial.startswith("AS1"):
        return phase106.location(m,trial)
    return (ROOT if m==4 else phase108.ROOT if m==3 else phase107.ROOT)/f"{m}M"/trial


def records(m,trial,seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    with np.load(location(m,trial)/f"{seed}.npz",allow_pickle=False) as z:
        return {f:(z[f],json.loads(end)) for f,end in zip(MODES,z["ends"],strict=True)}


def audit_previous():
    """Keep F0 and F2 separate in both historical budgets."""
    with (phase108.PUBLIC/"fixed.csv").open(encoding="utf8") as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==12000
    result={}
    for m,expected in [(2,[38.86,45.55]),(3,[42.03,45.90])]:
        for f,value in zip(("F0","F2"),expected,strict=True):
            sample=[r for r in rows if r["trial"]=="AS2-B" and int(r["m"])==m and r["mode"]==f]
            assert sorted(int(x["seed"]) for x in sample)==list(SEEDS)
            result[f"{m}M-{f}"]=mean(int(r["food_eaten"]) for r in sample)
            assert result[f"{m}M-{f}"]==value
    return result


def fixed(p):
    assert list(SEEDS)==list(load_protocol().seeds("comparison"))
    assert all(read(ROOT/t/"verified.json")["exact"] for t in NAMES)
    write_json(ROOT/"prior.json",audit_previous())
    for repeat in (False,True):
        for j,(name,seed) in enumerate(NAMES.items()):
            p.stage("evaluation",trial=name,seed=seed,detail=f"{name} 400万 {'再現性照合' if repeat else '固定評価'}")
            guard(p,1024)
            model_run(p,4,name,5*int(repeat)+j,repeat,run=RUN,total=2000,post_seconds=550)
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
