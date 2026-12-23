"""Parallel AS1/AS2 replays with all observed conditions and single-action forks."""

import numpy as np

from .phase90_media import viewer
from .phase103 import guard, read, load_protocol, replace_result
from .phase108_media import append_forks
from .phase107_media import tracks
from .phase109 import ROOT, PUBLIC
from .phase107_analysis import LETTERS
from .phase109_analysis import table
from .phase109_eval import AGES, METHODS, SEEDS, location, records


def examples(rows,branches):
    out=[]
    def add(label,r,left,right,focus=0):
        out.append(dict(label=label,letter=r["trial"][-1] if r else None,seed=r["seed"] if r else None,
                        left=left,right=right,focus=focus))
    f0=[x for x in rows if x["mode"]=="F0" and x["m"]==4]
    lookup={(r["trial"],r["seed"]):r for r in rows if r["m"]==3 and r["mode"]=="F0"}
    for method in METHODS:
        group=[x for x in f0 if x["method"]==method]
        add(method+" 400万 F0 最高得点",max(group,key=lambda r:r["food_eaten"]),"AS1-4-F0","AS2-4-F0")
        choices=[x for x in branches if x["method"]==method and x["alternative"] and x["passed"] and x["lag"]>0]
        hit=max(choices,key=lambda x:(x["survived100"],x["length"],x["food_delta"]),default=None)
        key=f"{method}-4-F0"
        if hit:
            add(method+" 分岐による延命",hit,key,f"{key}-{hit['lag']}-{hit['action']}",hit["start"])
        else:
            add(method+" 分岐による延命",None,key,key)
    for letter,label in (("B","循環の変化"),("E","成長過程")):
        def criterion(x):
            old=lookup[x["trial"],x["seed"]]
            return (letter=="B" and bool(old["cycles"])!=bool(x["cycles"]),
                    x["food_eaten"]-old["food_eaten"])
        hit=max((x for x in f0 if x["trial"]=="AS2-"+letter),key=criterion)
        add("AS2-"+letter+" "+label,hit,"AS2-3-F0","AS2-4-F0")
    high=[r for r in f0 if r["length"]>=70]
    hit=max(high,key=lambda r:r["survival_steps"],default=None)
    add("体長70以上",hit,"AS1-4-F0","AS2-4-F0",max(0,hit["steps"]-80) if hit else 0)
    hit=max((r for r in rows if r["mode"]=="F2" and r["m"]==4 and r["trial"]=="AS2-B" and r["escapes"]),
            key=lambda r:r["food_eaten"],default=None)
    add("AS2-B 循環脱出",hit,"AS2-4-F0","AS2-4-F2",hit["first_repeat"] if hit else 0)
    for x in sorted((r for r in f0 if r["method"]=="AS2"),key=lambda r:-r["length"]):
        with np.load(location(4,x["trial"])/f"{x['seed']}.npz") as z:
            changed=np.flatnonzero((z["order"]["action"]!=z["F0"]["action"][:,None]).any(axis=1))
            if changed.size:
                add("順序面を変えたときの選択差",x,"AS1-4-F0","AS2-4-F0",int(changed[-1]))
                break
    else:
        add("順序面を変えたときの選択差",None,"AS1-4-F0","AS2-4-F0")
    high80=[r for r in f0 if r["length"]>=80]
    hit=max(high80,key=lambda r:r["length"],default=None)
    add("体長80以上",hit,"AS1-4-F0","AS2-4-F0",max(0,hit["steps"]-80) if hit else 0)
    events=read(PUBLIC/"recovery_events.json")
    for recovery,label in [(True,"退路回復"),(False,"回復前の衝突")]:
        group=[x for x in events if x["m"]==4 and x["length"]>=60 and
               x["recovered"]==recovery and (recovery or x["collision"])]
        hit=max(group,key=lambda r:(r["length"],r["duration"]),default=None)
        add(label,hit,"AS1-4-F0","AS2-4-F0",hit["start"] if hit else 0)
    return out


def publish(p):
    p.stage("replay",detail="同一seed 32条件と高体長の行動分岐")
    selected=examples(read(PUBLIC/"fixed.json"),read(PUBLIC/"branches.json"))
    table("examples",selected)
    library=ROOT/"library"
    links=[]
    with viewer(PUBLIC) as public,load_protocol().make_env() as env:
        for letter in LETTERS:
            for part in range(5):
                folder=library/f"{letter}-{part}"
                seeds=SEEDS[20*part:20*(part+1)]
                with viewer(folder) as local:
                    for seed in seeds:
                        guard(p,768)
                        p.update(detail=f"32条件＋分岐 {letter} 環境seed {seed}")
                        clip=tracks(env,letter,seed,ages=AGES,reader=records,folder=location)
                        append_forks(env,clip,root=ROOT,age=4)
                        local(dict(**clip,example=f"環境 {seed}",left="AS1-4-F0",right="AS2-4-F0"))
                        for x in selected:
                            if (x["letter"],x["seed"])==(letter,seed):
                                public(dict(**clip,example=x["label"],left=x["left"],right=x["right"],focus=x["focus"]))
                links.append(f'<li><a href="{folder.name}/viewer.html">{letter} ・ {seeds[0]}～{seeds[-1]}</a></li>')
    tmp=library/"index.tmp"
    tmp.write_text('<!doctype html><meta charset=utf-8><title>Phase 10.9</title>'
                   '<style>body{font:17px/2 Meiryo;margin:4vw;background:#edf5f2}ul{columns:2}a{color:#07587b}</style>'
                   '<h1>AS1 / AS2　100〜400万実遷移</h1>各seedの32条件と、体長60以上の衝突からの反実仮想分岐。<ul>'
                   +''.join(links)+'</ul>',encoding="utf8")
    replace_result(tmp,library/"viewer.html")
