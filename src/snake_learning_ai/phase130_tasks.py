"""Process boundaries for archive validation, training, and inference."""
from pathlib import Path
import hashlib
import json
from .phase130 import ROOT,PUBLIC,NEW,guarded

SEEDS = dict(zip("ABCDE",(1729,2718,3141,5772,7919)))
TRIALS = [m+"-"+l for l in SEEDS for m in ("X0","X1")]
BANDS = (3,30,40,50,60,70,80,90,100,120,150)
TRAIN = 6245241
BATCH = 256
PILOT = 130901
SAMPLES = [TRAIN]*5+[4096*BATCH]*12
UPDATES = [(n+BATCH-1)//BATCH for n in SAMPLES]
MARKS = (5,8,11,14,17)
STAGING = Path("outputs/phase12_10/staging")
MAPS = ROOT/"maps"


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def rows(k):
    return read(PUBLIC/(k+".json"))


def table(k,items):
    from .comparison import write_table
    from .phase103 import replace_result
    d=ROOT/"tables"
    d.mkdir(exist_ok=True)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    columns=dict.fromkeys(u for item in items for u in item)
    write_table(d/k,[columns|item for item in items])
    for s in (".csv",".json"):
        replace_result(d/(k+s),PUBLIC/(k+s))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(2**20):
            h.update(chunk)
    return h.hexdigest()


def stage(i):
    return next(k for k,b in enumerate(MARKS,1) if i<=b)


def archive(letter,i):
    k=stage(i)
    phase,method=(("12_4","K2"),("12_4","K2"),("12_6","L1"),("12_8","U2"),("12_10","W1"))[k-1]
    filename=f"stage-{i}" if k<=2 else f"round-{i-MARKS[k-2]}"
    return Path("outputs/phase"+phase)/(method+"-"+letter)/(filename+".pt")


def cp(name,i):
    return ROOT/name/f"stage-{i:02d}.pt"


def run(p,job):
    from .phase120 import configure
    from importlib import import_module
    stage_name,*args=job.split(".")
    gpu=stage_name not in ("panel","prepare","register","summary","check","charts")
    with configure("cuda" if gpu else "cpu",1):
        module={"panel":"panel","prepare":"data","pilot":"pilot","register":"pilot","study":"train","verify":"train",
                "dev":"eval","evaluate":"eval","recheck":"eval","summary":"analysis",
                "probe":"probe","contrast":"branch","media":"media","check":"check","charts":"media"}[stage_name]
        getattr(import_module("snake_learning_ai.phase130_"+module),stage_name)(p,*args)
