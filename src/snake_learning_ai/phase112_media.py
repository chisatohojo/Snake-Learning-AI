"""Compact side-by-side policy replays and comparison figures."""
from base64 import b64encode
from contextlib import contextmanager

import numpy as np

from .phase90_media import viewer
from .phase107_plots import axes, label
from .phase111_media import frame_type
from .phase112 import (ORDER, PUBLIC, ROOT, SEEDS, guard, model,
                       old, path, read, replace_result, run, table)


def save(fig,key):
    tmp=ROOT/(key+".png")
    fig.savefig(tmp,dpi=145)
    replace_result(tmp,PUBLIC/tmp.name)


def columns(ax,title,labels,values):
    colors=["#13696d","#cb6a2a","#4172ac","#9e4d77","#52667d","#3e8841"]
    rects=ax.bar(labels,values,width=.68,color=colors[:len(labels)])
    ax.bar_label(rects,fmt="%.2f",padding=4,fontsize=9)
    ax.margins(y=.2)
    label(ax,title)


def plots():
    fixed={r["mode"]:r for r in read(PUBLIC/"fixed_summary.json")}
    new={r["mode"]:r for r in read(PUBLIC/"validation_summary.json")}
    g=read(PUBLIC/"geometry.json")
    fig,a,b=axes("NNを使う局面と平均得点  |  固定環境")
    for ax,k,caption in [(a,"average","平均得点"),(b,"clear_rate","完全制覇率（%）")]:
        columns(ax,caption,["H00","H10","H01","H11"],
                [fixed[m][k]*(100 if k=="clear_rate" else 1) for m in ("P0","H10","H01","H11")])
    save(fig,"factorial")
    fig,a,b=axes("固定順による違い  |  各100環境")
    columns(a,"平均得点",list(ORDER),[fixed[m]["average"] for m in ORDER])
    columns(b,"体長調整後の屈曲密度（%）",list(ORDER),[100*r["density"] for r in g if r["start"]=="matched"])
    save(fig,"orders")
    fig,a,b=axes("行動前の体長帯別  |  横軸は体長帯の下限")
    for m in ORDER:
        v=[
            r for r in g if r["mode"]==m and r["start"]!="matched" and r["steps"] and not (r["start"]==3 and r["stop"]==399)]
        for ax,k in [(a,"density"),(b,"blocked")]:
            ax.plot([r["start"] for r in v],[100*r[k] for r in v],marker=".",label=m)
    for ax,title in [(a,"屈曲密度（%）"),(b,"餌への静的経路がない割合（%）")]:
        ax.legend(ncol=3,frameon=False)
        label(ax,title)
    save(fig,"body")
    fig,a,b=axes("無餌400手での終了  |  G3は500件、P0〜P5は各100件")
    rows=read(PUBLIC/"parity.json")
    labels=["H11",*ORDER]
    for ax,odd in [(a,0),(b,1)]:
        columns(ax,("奇数" if odd else "偶数")+"得点での無餌終了率（全件比 %）",labels,
                [100*next(r["timeout"] for r in rows if r["mode"]==m and r["odd_score"]==odd)/fixed[m]["n"] for m in labels])
    save(fig,"checker")
    fig,a,b=axes("残り2マス探索  |  制覇件数 / 100件")
    for ax,rows,t in [(a,fixed,"固定環境"),(b,new,"新規環境")]:
        columns(ax,t,["G4","G4 + BFS"],[rows[m]["wins"] for m in ("P0","E")])
    save(fig,"endgame")


@contextmanager
def release(folder):
    tmp=ROOT/"viewer-build"
    with viewer(tmp) as add:
        yield add
    folder.mkdir(parents=True,exist_ok=True)
    for filename in ("clips.csv","viewer.html"):
        replace_result(tmp/filename,folder/filename)


def track(mode,trial,seed,net,lookup):
    rule=mode in ORDER or mode=="E"
    t,end=old.load(path(mode,"rule" if rule else trial,seed))
    if mode in ("H01","H10"):
        # Compute Q on every displayed move, even if choice was independent of the network.
        full,again,*_=run(mode,seed,net,full=True)
        assert again==end and np.array_equal(t["action"],full["action"])
        t=full
    buf=np.empty(len(t),frame_type(rule))
    for key in buf.dtype.names:
        buf[key]=t[key]
    name={"P0":"G4 / P0","H11":"G3 / H11","E":"G4 ＋ 終盤探索"}.get(mode,mode)
    if mode in ORDER:
        name+=" "+"→".join("直左右"[i] for i in ORDER[mode])
    search=lookup.get(seed,{}) if mode=="E" else {}
    return dict(key=mode,label="F3",model="固定順" if rule else trial,policy=name,rule=rule,
                start=search.get("start"),solved=search.get("status")=="solved",
                packed=b64encode(buf.tobytes()).decode("ascii"),steps=len(t),
                score=end["food_eaten"],life=end["survival_steps"],end=end["end_reason"])


def publish(p):
    p.stage("replay",detail="同一環境の並列比較・全制覇記録")
    fixed=read(PUBLIC/"fixed.json")
    extra=read(PUBLIC/"validation.json")
    lookup={x["seed"]:x for x in read(PUBLIC/"search.json")}
    index={(r["mode"],r["trial"],r["seed"]):r for r in fixed+extra}
    def add_item(add,seed,trial,modes,left,right,title,net=None,focus=0):
        guard(p,1024)
        p.update(detail=f"比較再生 {title} {seed}")
        tracks=[track(m,trial,seed,net,lookup) for m in modes]
        add(dict(condition="AS pair",forage=True,factorial=True,cross=True,interventions=True,routes=True,
                 trial=trial[-1] if trial!="rule" else "固定順",seed=seed,transition=4000000,frames=tracks,
                 steps=max(t["steps"] for t in tracks),score=max(t["score"] for t in tracks),
                 example=title,left=left,right=right,focus=focus))
    rescues=[r for r in read(PUBLIC/"paired_endgame.json") if r["search"]==397 and r["baseline"]<397]
    with release(PUBLIC) as add:
        pool=[r for r in fixed if r["mode"] in ("H10","H01")]
        def delta(r):
            return r["food_eaten"]-index["H11",r["trial"],r["seed"]]["food_eaten"]
        for op,title in [(max,"G3から改善"),(min,"G3から悪化")]:
            r=op(pool,key=delta)
            trial=r["trial"]
            add_item(add,r["seed"],trial,["H11","P0","H10","H01",*list(ORDER)[1:],"E"],
                     "H11",r["mode"],title,model(trial))
        for r in rescues:
            seed=r["seed"]
            add_item(add,seed,"rule",["P0","E"],"P0","E",
                     ("固定" if seed in SEEDS else "新規")+"・追加制覇",focus=lookup[seed]["start"])
    # Every successful new policy run, including ablations and priority permutations.
    wins=[r for r in fixed+extra if r["won"] and r["mode"]!="H11" and
          not (r["mode"]=="P0" and r["seed"] in SEEDS)]
    table("wins",wins)
    for i in range(0,len(wins),8):
        with release(ROOT/"wins"/str(i//8)) as add:
            for r in wins[i:i+8]:
                m=r["mode"]
                other="E" if m=="P0" else "P0"
                net=model(r["trial"]) if r["trial"]!="rule" else None
                add_item(add,r["seed"],r["trial"],[other,m],other,m,"制覇 "+m,net)
    links="".join(f'<li><a href="{i//8}/viewer.html">{i+1} – {min(i+8,len(wins))}</a></li>'
                  for i in range(0,len(wins),8))
    tmp=ROOT/"wins"/"index.tmp"
    tmp.write_text('<!doctype html><meta charset="utf-8"><title>11.2</title><h1>全新規制覇例</h1>'
                   '<p>wins.csv の行番号順</p><ol>'+links+'</ol>',encoding="utf8")
    replace_result(tmp,tmp.with_suffix(".html"))
