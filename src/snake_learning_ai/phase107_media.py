"""All 16 frozen alternatives for each paired seed, without duplicating identical paths."""
from pathlib import Path

import numpy as np

from .phase90_media import viewer
from .phase106_media import track
from .phase107 import ROOT,PUBLIC
from .phase103 import guard,read,load_protocol,replace_result
from .phase107_analysis import table, LETTERS
from .phase107_eval import records,location,AGES,METHODS,SEEDS,MODES


def examples(rows):
    lookup={(r["method"],r["m"],r["mode"],r["trial"][-1],r["seed"]):r for r in rows}
    out=[]
    def add(label,x,left,right,focus=0):
        out.append(dict(label=label,letter=x["trial"][-1] if x else None,
                        seed=x["seed"] if x else None,left=left,right=right,focus=focus))
    for method in METHODS:
        top=max((r for r in rows if r["method"]==method),key=lambda r:r["food_eaten"])
        m=top["m"]
        add(method+" 最高得点",top,f"AS1-{m}-{top['mode']}",f"AS2-{m}-{top['mode']}")
    group=[r for r in rows if r["method"]=="AS2" and r["mode"]=="F0" and r["m"]==2]
    def base(r):
        return lookup["AS1",2,"F0",r["trial"][-1],r["seed"]]
    for only in METHODS:
        hits=[r for r in group if r["forced"]!=base(r)["forced"] and r["forced"]==(only=="AS2")]
        hit=max(hits,key=lambda r:abs(r["food_eaten"]-base(r)["food_eaten"]),default=None)
        add(only+" のみ全方向衝突",hit,"AS1-2-F0","AS2-2-F0",
            max(0,(hit if only=="AS2" else base(hit))["steps"]-8) if hit else 0)
    for letter in "CE":
        candidates=[r for r in group if r["trial"][-1]==letter]
        def old(r):
            return lookup["AS2",1,"F0",letter,r["seed"]]
        hit=max(candidates,key=lambda r:(int(old(r)["cycles"]>0 and not r["cycles"]),r["food_eaten"]-old(r)["food_eaten"]))
        add("AS2-"+letter+" 100万→200万",hit,"AS2-1-F0","AS2-2-F0")
    high=max(group,key=lambda r:r["length"])
    add("AS2 高体長",high,"AS1-2-F0","AS2-2-F0",max(0,high["steps"]-70))
    rescued=[r for r in rows if r["mode"]=="F2" and r["escapes"] and r["method"]=="AS2"]
    def gain(r):
        return r["food_eaten"]-lookup["AS2",r["m"],"F0",r["trial"][-1],r["seed"]]["food_eaten"]
    hit=max(rescued,key=gain,default=None)
    m=hit["m"] if hit else 2
    add("循環脱出・得点増",hit,f"AS2-{m}-F0",f"AS2-{m}-F2")
    for x in sorted(group,key=lambda r:-r["length"]):
        with np.load(location(2,x["trial"])/f"{x['seed']}.npz") as z:
            t=z["F0"]
            changed=(z["order"]["action"]!=t["action"][:,None]).any(axis=1)
            if changed.any():
                point=int(np.flatnonzero(changed)[-1])
                add("順序面を変えると選択が変わる例",x,"AS1-2-F0","AS2-2-F0",point)
                break
    else:
        add("順序改変での選択差",None,"AS1-2-F0","AS2-2-F0")
    return out


def tracks(env,letter,seed,*,ages=AGES,reader=records,folder=location):
    paths=[]
    for method in METHODS:
        name=method+"-"+letter
        for m in ages:
            identical={}
            for f,(t,end) in reader(m,name,seed).items():
                key=t["action"].tobytes()
                if key in identical:
                    ref=identical[key]
                    row=dict(label=f,ref=ref,score=end["food_eaten"],life=end["survival_steps"],end=end["end_reason"])
                else:
                    identical[key]=len(paths)
                    row=track(env,seed,f,t,end)
                if method=="AS2" and f=="F0":
                    with np.load(folder(m,name)/f"{seed}.npz") as z:
                        row["sensitivity"]=z["order"]["action"].tolist()
                paths.append(dict(**row,model=f"{name} {m}00万",key=f"{method}-{m}-{f}"))
    return dict(condition="AS pair",cross=True,interventions=True,trial=letter,transition=max(ages)*1000000,
                seed=seed,frames=paths,steps=max(len(x.get("frames",[])) for x in paths),
                score=max(x["score"] for x in paths))


def publish(p):
    p.stage("replay",detail="AS1・AS2 同一seed全条件の並列再生")
    selected=examples(read(PUBLIC/"fixed.json"))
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
                        p.update(detail=f"並列リプレイ {letter} 環境seed {seed}")
                        clip=tracks(env,letter,seed)
                        local(dict(**clip,example=f"環境 {seed}",left="AS1-2-F0",right="AS2-2-F0"))
                        for x in selected:
                            if (x["letter"],x["seed"])==(letter,seed):
                                public(dict(**clip,example=x["label"],left=x["left"],right=x["right"],focus=x["focus"]))
                links.append(f'<li><a href="{folder.name}/viewer.html">{letter} ・ {seeds[0]}～{seeds[-1]}</a></li>')
    tmp=library/"index.tmp"
    tmp.write_text('<!doctype html><meta charset=utf-8><title>AS1 / AS2</title>'
                   '<style>body{font:17px/2 Meiryo;margin:4vw;background:#edf5f2}ul{columns:2}a{color:#07587b}</style>'
                   '<h1>AS1 / AS2　同一seedの比較</h1>各環境seedで100万・200万、F0〜F3を切り替え可能。<ul>'
                   +''.join(links)+'</ul>',encoding="utf8")
    replace_result(tmp,library/"viewer.html")
