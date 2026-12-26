"""Allocate disjoint training, validation, dry-run and evaluation environments."""
import numpy as np
import re
from pathlib import Path
from time import perf_counter
from .phase113 import save,read
from .phase1210 import guarded
from .phase1210 import ROOT,PUBLIC,NEW

def partition():
    d = read(ROOT/"partition.json")
    ids = d["train"]+d["diagnostic"]+d["pilot"]
    assert len(ids)==len(set(ids))==15360+640+1024 and max(ids)<1000000
    assert list(NEW)==d["new"] and set(ids).isdisjoint(NEW)
    assert not set(ids).intersection(read(ROOT/"excluded.json"))
    return d


def allocate(p):
    if (ROOT/"partition.json").exists():
        partition()
        return
    assert read(ROOT/"preflight.json")["matches"]==[]
    files = [Path(k) for k in read(ROOT/"protected.json")
             if Path(k).suffix.lower() in (".py",".csv",".json",".jsonl",".md",".html",".yaml",".txt",".toml")]
    p.stage("aggregation",detail="既使用環境を除外",evaluated=0,total_evaluations=len(files))
    prior = Path("outputs/phase12_8")
    used = set(read(prior/"excluded.json"))
    used.update(list(range(100000)))
    known = read(prior/"protected.json")
    now = read(ROOT/"protected.json")
    files = [f for f in files if known.get(str(f))!=now[str(f)]]
    # Ignore fractions, hashes and long counters. Include even non-seed integers.
    pattern = re.compile(rb"(?<![\w.])[1-9]\d{5}(?![\w.])")
    start = perf_counter()
    for i,f in enumerate(files,1):
        with f.open("rb") as stream:
            carry = b""
            while part:=stream.read(2**20):
                data = carry+part
                used.update(map(int,pattern.findall(data)))
                carry = data[-12:]
        if i%500==0:
            guarded(p,0)
            rate = i/(perf_counter()-start)
            p.update(evaluated=i,remaining_s=(len(files)-i)/rate,speed=rate,detail=f"環境履歴照合 {i:,}/{len(files):,}")
    for seed in [1729,2718,3141,5772,7919,104729,130363,155921,196613,262147,90101]:
        gen = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
        used.update(gen.integers(1000000,size=100000).tolist())
    free = sorted(set(range(100000,1000000))-used)
    print("available",len(free),flush=True)
    assert len(free)>=17024
    ids = np.random.default_rng(1210).choice(free,17024,replace=False).tolist()
    save(ROOT/"excluded.json",sorted(used))
    d = dict(train=ids[:15360],diagnostic=ids[15360:16000],pilot=ids[16000:],new=list(NEW),available=len(free))
    save(ROOT/"partition.json",d,lock=True)
    save(PUBLIC/"partition.json",d,lock=True)
    partition()
