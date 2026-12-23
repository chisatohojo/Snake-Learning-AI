"""Lossless replay frames. The rule policy has no U or Q fields."""
from base64 import b64encode
from statistics import mean
import numpy as np

from .phase90_media import viewer
from .phase111 import ROOT,PUBLIC,NAMES,MODES,SEEDS,EXTRA,DT,read,load,file,guard,table,replace_result

HEADER=("food","dir","action","origin","hunger","reward","tail","why")
VALUES=("raw","bounded","f3","g0","u","q","bounded_q")


def frame_type(rule):
    return np.dtype([(k,DT[k]) for k in HEADER+(() if rule else VALUES)])


def encode(mode,trial,seed,split):
    rule=mode=="G4"
    t,end=load(file(split,trial,mode,seed))
    buf=np.empty(len(t),frame_type(rule))
    for key in buf.dtype.names:
        buf[key]=t[key]
    assert buf.itemsize==(15 if rule else 55)
    return dict(key=mode,label="F3",model="固定順" if rule else trial,policy=mode,
                packed=b64encode(buf.tobytes()).decode("ascii"),steps=len(t),
                score=end["food_eaten"],life=end["survival_steps"],end=end["end_reason"])


def clip(split,trial,seed):
    modes=MODES if split=="fixed" else ("G0","G2")
    tracks=[encode(m,trial if m!="G4" else "rule",seed,split) for m in modes]
    return dict(condition="AS pair",forage=True,cross=True,interventions=True,routes=True,
                trial=trial[-1],seed=seed,transition=4000000,frames=tracks,
                steps=max(t["steps"] for t in tracks),score=max(t["score"] for t in tracks))


def examples(rows):
    index={(r["trial"],r["mode"],r["seed"]):r for r in rows}
    g2=[r for r in rows if r["mode"]=="G2"]
    net=[r for r in rows if r["mode"]!="G4"]
    def base(r):
        return index[r["trial"],"G0",r["seed"]]
    def diff(r):
        return r["food_eaten"]-base(r)["food_eaten"]
    picks=[]
    def add(label,r,left="G0",focus=0):
        if not r:
            picks.append(dict(label=label,trial=None,seed=None,left=None,right=None,focus=None))
            return
        trial=r["trial"] if r["trial"]!="rule" else "AS1-D"
        picks.append(dict(label=label,trial=trial,seed=r["seed"],left=left,right=r["mode"],focus=int(focus)))
    top=max(rows,key=lambda r:r["food_eaten"])
    add("最高得点",top,"G3" if top["mode"]=="G4" else "G0")
    best=max(net,key=lambda r:r["food_eaten"])
    add("NNあり最高得点",best,"G0" if best["mode"]!="G0" else "G2")
    target=mean(r["food_eaten"] for r in g2)
    add("G2 平均付近",min(g2,key=lambda r:abs(r["food_eaten"]-target)))
    add("AS1-Dの退路維持",max((r for r in g2 if r["trial"]=="AS1-D"),key=lambda r:base(r)["food_eaten"]))
    for title,pool,choose in [
        ("BFS優先による悪化",[r for r in g2 if diff(r)<0],min),
        ("餌取得数の大幅改善",[r for r in g2 if diff(r)>0],max)]:
        r=choose(pool,key=diff,default=None)
        if r:
            t,_=load(file("fixed",r["trial"],r["mode"],r["seed"]))
            add(title,r,focus=np.flatnonzero(t["action"]!=t["g0"])[0])
        else:
            add(title,None)
    for r in sorted(g2,key=diff,reverse=True):
        t,_=load(file("fixed",r["trial"],"G2",r["seed"]))
        food=t["reward"][np.arange(len(t)),t["action"]]==1
        ok=np.flatnonzero(food & (t["hunger"]>=100))
        if ok.size:
            j=ok[0]
            add("無餌100手から取得",r,focus=j-t["hunger"][j])
            break
    else:
        add("無餌100手から取得",None)
    add("G3と固定順の差",max((r for r in rows if r["mode"]=="G3"),
        key=lambda r:abs(r["food_eaten"]-index["rule","G4",r["seed"]]["food_eaten"])),"G4")
    collision=next((r for r in rows if r["mode"]=="G4" and r["end_reason"].endswith("_collision")),None)
    add("再訪で餌を優先した直後に衝突",collision,"G3",collision["steps"]-2 if collision else 0)
    add("完全制覇・全手順",next((r for r in rows if r["won"]),None),"G3")
    return picks


def public_viewer(p):
    p.stage("replay",detail="同一環境seedの比較リプレイ")
    picks=examples(read(PUBLIC/"fixed.json"))
    table("examples",picks)
    with viewer(PUBLIC) as add:
        used={}
        for i,r in enumerate(x for x in picks if x["trial"]):
            guard(p,768)
            key=r["trial"],r["seed"]
            item=clip("fixed",*key)
            ref=used.setdefault(key,i)
            if ref!=i:
                item["frames"]=[]
            add(dict(**item,example=r["label"],left=r["left"],right=r["right"],
                     focus=r["focus"],shared=ref if ref!=i else None))
    # Full successful rule trajectories, each paired with G3 on the same board.
    wins=[r for r in read(PUBLIC/"fixed.json") if r["mode"]=="G4" and r["won"]]
    if wins:
        with viewer(PUBLIC/"clears") as add:
            for r in wins:
                guard(p,768)
                seed=r["seed"]
                tracks=[encode("G3","AS1-D",seed,"fixed"),encode("G4","rule",seed,"fixed")]
                add(dict(condition="AS pair",forage=True,cross=True,interventions=True,routes=True,
                         trial="D",seed=seed,transition=4000000,frames=tracks,
                         steps=max(x["steps"] for x in tracks),score=397,example=f"全マス制覇 {seed}",
                         left="G3",right="G4",focus=0))


def publish(p):
    public_viewer(p)
    library=ROOT/"library"
    links=[]
    for split,seeds,label in (("fixed",SEEDS,"固定"),("validation",EXTRA,"独立")):
        for trial in NAMES:
            for i in range(0,len(seeds),5):
                subset=seeds[i:i+5]
                folder=library/f"{trial}-{subset.start}"
                p.update(detail=f"比較リプレイ {label} {trial} {subset.start}〜{subset.stop-1}")
                with viewer(folder) as add:
                    for seed in subset:
                        guard(p,768)
                        add(dict(**clip(split,trial,seed),example=f"{label} {seed}",left="G0",right="G2"))
                links.append(f'<li><a href="{folder.name}/viewer.html">{label} {trial} {subset.start}〜{subset.stop-1}</a></li>')
    tmp=library/"index.tmp"
    tmp.write_text('<!doctype html><meta charset=utf-8><title>Phase 11.1</title>'
       '<style>body{font:16px/2 Meiryo;margin:4vw;background:#edf5f2}ul{columns:3}a{color:#07587b}</style>'
       '<h1>退路を維持した餌探索</h1>固定はG0〜G4、独立はG0・G2。G4は共通記録。<ul>'
       +''.join(links)+'</ul>',encoding="utf8")
    replace_result(tmp,library/"viewer.html")
