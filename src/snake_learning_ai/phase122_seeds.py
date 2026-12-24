"""Audit prior seed logs and reserve paired collection and held-out environments."""
import json
from pathlib import Path
import re

import numpy as np


def reserve():
    used = set()
    files = 0
    number = re.compile(rb"(?:^|[^\d.])(8[6-9]\d{4}|26123\d\d)(?![\d.])")
    for folder in ("outputs","docs","src","tests"):
        for path in Path(folder).rglob("*"):
            ext = path.suffix.lower()
            if ext not in (".csv",".json",".jsonl",".yaml",".py",".md",".toml"):
                continue
            if "phase12_2" in str(path) or "phase122" in str(path):
                continue
            files += 1
            with path.open("rb") as f:
                if ext==".csv":
                    cols = [j for j,k in enumerate(f.readline().lower().split(b",")) if b"seed" in k]
                    if not cols:
                        continue
                    for line in f:
                        if b"8" in line or b"26123" in line:
                            a = line.split(b",")
                            for j in cols:
                                if j<len(a):
                                    used.update(map(int,number.findall(a[j])))
                elif ext in (".json",".jsonl"):
                    # Avoid interpreting training step counters and timings as seeds.
                    # Also include arrays in design, partition and evolution records.
                    array = False
                    for line in f:
                        if b"seed" in line.lower() or array or any(k in line for k in
                                (b'"training"',b'"pilot"',b'"diagnostic"',b'"new"',b'"independent"')):
                            used.update(map(int,number.findall(line)))
                            array = (array or b"[" in line) and b"]" not in line
                else:
                    for line in f:
                        if b"8" in line or b"26123" in line:
                            used.update(map(int,number.findall(line)))
    for folder in ("phase7_0","phase7_1"):
        import csv
        with Path("docs",folder+"-results","generations.csv").open() as fp:
            for r in csv.DictReader(fp):
                used.update(json.loads(r["seeds"]))
    # Conservatively exclude the leading 100k episodes of each legacy training stream.
    for s in [1729,2718,3141,5772,7919,104729,130363,155921,196613,262147,90101]:
        g = np.random.default_rng(np.random.SeedSequence(s).spawn(3)[0])
        a = g.integers(1000000,size=100000)
        used.update(map(int,a[(a>=860000)&(a<900000)]))
    pool = sorted(set(range(860000,900000))-used)
    new = list(range(2612300,2612400))
    print(files,len(pool),sorted(set(new)&used),flush=True)
    assert not used.intersection(new) and len(pool)>=9664
    return dict(training=pool[:9216],pilot=pool[9216:9280],diagnostic=pool[9280:9664],
                new=new,scanned=files,excluded=40000-len(pool))


if __name__=="__main__":
    from .phase113 import save
    save(Path("outputs/phase12_2/partition.json"),reserve(),lock=True)
