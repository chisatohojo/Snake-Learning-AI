"""Food-independent lookahead labels shared across all four training arms."""
from collections import Counter
from time import perf_counter
import csv
import numpy as np
from .phase130_tasks import SEEDS, TRAIN, STAGING, MAPS, sha, read
from .phase130 import headroom
from .phase121_label import masks,replay
from .phase132_inventory import ROOT, PUBLIC, NEW, save, Progress

OFFSET = TRAIN + 547176
from .phase132 import guarded, TRIALS
from .phase131_data import ROOT as OLD, PUBLIC as PREVIOUS
ALL = ("X0","Y0","Z0","Z1","Z2","Z3")
PILOT = 132901


def table(key, rows):
    rows = list(rows)
    save(PUBLIC/(key+".json"), rows)
    out = PUBLIC/(key+".csv")
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)


def rows(key):
    return read(PUBLIC/(key+".json"))


BANDS=(3,30,40,50,60,70,80,90,100,120,150)
OLD_DESIGN=read(OLD/"design.json")


def historical():
    with (PREVIOUS/"auxiliary.csv").open(encoding="utf8") as f:
        source=[x for x in csv.DictReader(f) if x["name"].startswith("Y3-") and x["part"]=="escape_mix"]
    result=[]
    for a in range(3):
        g=[x for x in source if int(x["action"])==a]
        assert len(g)==5
        loss=sum(int(x["tn"])+int(x["fp"]) for x in g)
        detected=sum(int(x["tn"]) for x in g)
        result.append(dict(action=a,loss=loss,detected=detected,recall=detected/loss))
    mixed=Counter()
    for k in ("K2","D2","B2","L1","U2"):
        with np.load(MAPS.parent/"heldout"/(k+".npz")) as panel:
            x=panel["y"][panel["mask"]]
        mixed.update(map(int,x["legal"][(x["tails"]>0)&(x["tails"]!=x["legal"])]))
    print(result,mixed,flush=True)
    table("previous",result)
    table("composition",[dict(legal=k,n=v) for k,v in sorted(mixed.items())])


def training_labels(p):
    from hashlib import sha256
    def stream_ids(letter,r):
        path=MAPS/f"{letter}-{14+r}.npy"
        assert sha(path)==read(MAPS.parent/"maps.json")[path.name]
        x=np.load(path,mmap_mode="r").reshape(4096,256)
        return x[np.random.default_rng([131,SEEDS[letter],r]).permutation(len(x))]
    def digest(x):
        return sha256(x.tobytes()).hexdigest()
    p.stage("aggregation",detail="W1 既存抽出列と教師ラベル",evaluated=0,total_evaluations=15)
    records=[]
    for j,letter in enumerate(SEEDS):
        for r in (1,2,3):
            stream=stream_ids(letter,r)
            assert digest(stream)==OLD_DESIGN["draw_hashes"][letter][r-1]
            for key,root,prefix,idx in [("base",STAGING,"",stream[:,:240].flatten()),
                                         (letter,MAPS,letter+"-",stream[:,240:].flatten()-OFFSET)]:
                a,b=[np.load(root/(prefix+k+".npy"),mmap_mode="r") for k in ("meta","head")]
                bits=np.load(OLD/"labels"/(key+".npy"),mmap_mode="r")
                assert idx.min()>=0 and idx.max()<len(bits)
                counts=np.zeros((len(BANDS),2,64,3),dtype="i8")
                for ids in np.array_split(idx,32):
                    guarded(p)
                    m=a[ids]
                    head=b[m[:,0]]
                    wall=((head%20==0)|(head%20==19)|(head<20)|(head>=380))
                    np.add.at(counts,(np.searchsorted(BANDS,m[:,1],side="right")-1,wall.astype(int),bits[ids],m[:,5]),1)
                for band,side,mask,teacher in zip(*np.nonzero(counts)):
                    records.append(dict(letter=letter,round=r,source=key,band=BANDS[band],wall=int(side),
                        legal=int(mask&7),paths=int(mask>>3),teacher=int(teacher),n=int(counts[band,side,mask,teacher])))
                del a,b,bits
            p.update(evaluated=3*j+r)
    assert sum(x["n"] for x in records)==15728640
    table("observed",records)
    summary=[]
    for tag in ["all","wall","inside",*BANDS]:
        g=[x for x in records if tag=="all" or (x["wall"]==(tag=="wall") if isinstance(tag,str) else x["band"]==tag)]
        for k in range(3):
            legal=[x for x in g if x["legal"]&(1<<k)]
            lost=[x for x in legal if not x["paths"]&(1<<k)]
            def count(data,selected=False):
                return sum(x["n"] for x in data if not selected or x["teacher"]==k)
            summary.append(dict(group=tag,action=k,n=count(g),safe=count(legal),loss=count(lost),
                mixed_loss=count([x for x in lost if x["paths"]]),teacher_safe=count(legal,True),
                teacher_loss=count(lost,True),teacher_mixed_loss=count([x for x in lost if x["paths"]],True)))
    table("teacher",summary)
    print(summary[:3],flush=True)


def pre(p):
    PUBLIC.mkdir(exist_ok=True)
    historical()
    for x in OLD_DESIGN["labels"]:
        key=x["key"]
        root,prefix=(STAGING,"") if key=="base" else (MAPS,key+"-")
        for path,field in [(OLD/"labels"/(key+".npy"),"labels"),(root/(prefix+"meta.npy"),"meta"),
                           (root/(prefix+"head.npy"),"bodies")]:
            guarded(p)
            assert sha(path)==x[field]
    training_labels(p)
    from .phase132_probe import evaluate_panel
    p.stage("aggregation",detail="Y3の予測を再集計",evaluated=0,total_evaluations=5)
    evaluate_panel(p,prior=True)


def bfs(p):
    import gymnasium as gym
    from .policies import make_policy
    p.stage("evaluation",detail="B3 BFS 同一環境での直接比較",evaluated=0,total_evaluations=len(NEW)*2)
    logs=[]
    for s in NEW:
        guarded(p)
        for attempt in range(2):
            with gym.make("SnakeGrid-v0") as env:
                obs,_=env.reset(seed=s)
                policy=make_policy("B3",env,episode_seed=s)
                seq=[]
                while True:
                    a=policy(obs)
                    seq.append(int(a))
                    obs,_,end,limit,info=env.step(a)
                    if end or limit:
                        break
                state=(seq,info["food_eaten"],info["end_reason"])
            if attempt==0:
                original=state
            else:
                assert state==original
        logs.append(dict(seed=s,score=state[1],steps=len(seq),reason=state[2]))
        p.update(evaluated=len(logs)*2,score=state[1])
    table("bfs",logs)
