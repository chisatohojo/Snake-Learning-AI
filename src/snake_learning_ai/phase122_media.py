"""Synchronized teacher and student replays; choose demonstrations only after evaluation."""
from statistics import mean
import gc

import numpy as np

from .phase107_plots import axes, label
from .phase90_media import viewer
from .phase120_media import track
from .phase113 import folder
from .phase121_media import bars, annotations, COLORS
from .phase122_analysis import ALL
from .phase122_events import scan
from .phase122_run import (ROOT,PUBLIC,LABELS,MODES,read,save,guarded,model,path,
                           roll,Policy,bc,train,replace_result,table)


def rows(key):
    return read(PUBLIC/(key+".json"))


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=145)
    replace_result(tmp,PUBLIC/tmp.name)


def plots():
    result = rows("results")
    def get(m,mode="M0",split="fixed"):
        return next(v for v in result if (v["method"],v["mode"],v["split"])==(m,mode,split))
    fig,a,b = axes("Phase 12.2   |   自律プレイと補助条件の平均得点")
    bars(a,["Fixed","New"],{m:[get(m,split=k)["score"] for k in ("fixed","new")] for m in ALL},
         "M0　探索・マスクなし")
    bars(b,["M1","M2"],{m:[get(m,k)["score"] for k in MODES[1:]] for m in ALL},
         "固定環境　即時衝突回避 / 退路補助")
    figure(fig,"performance")
    learning = rows("learning")
    prev = read(bc.PUBLIC.parent/"phase12_1-results"/"learning.json")
    fig,a,b = axes("開発評価　点線は学習seed別、実線は3試行平均")
    for ax,field,title in [(a,"dev","M0　開発50局の平均得点"),(b,"teacher","元教師32局の行動一致率（%）")]:
        for i,m in enumerate(ALL):
            curves = []
            rounds = [1,2,3] if i==0 else [3,4,5,6]
            for l in LABELS:
                y = [next(x[field] for x in (prev if r<=3 else learning)
                          if x["name"]==("D2" if r<=3 else m)+"-"+l and x["round"]==r) for r in rounds]
                if field=="teacher":
                    y = np.array(y)*100
                curves.append(y)
                ax.plot(rounds,y,":",alpha=.4,color=COLORS[i])
            ax.plot(rounds,np.mean(curves,axis=0),"o-",label=m,color=COLORS[i])
        ax.legend(ncol=3,frameon=False)
        ax.set_xticks(range(1,7))
        label(ax,title)
    figure(fig,"learning")
    fig,a,b = axes("固定環境 M0   |   体長と退路喪失")
    for i,m in enumerate(ALL):
        xx = list(range(30,101,10))
        a.plot(xx,[100*get(m)["reach_"+str(k)] for k in xx],"o-",label=m,color=COLORS[i])
        v = [x for x in rows("bands") if x["method"]==m and x["mode"]=="M0" and
             x["split"]=="fixed" and x["steps"]>=500]
        b.plot([x["band"] for x in v],[x["repeat1k"] for x in v],"o-",label=m,color=COLORS[i])
    for ax,title in [(a,"体長別到達率（%）"),(b,"再喪失 / 千手　体長帯下限、500手以上")]:
        ax.legend(ncol=3,frameon=False)
        label(ax,title)
    figure(fig,"loss")
    fig,a,b = axes("固定 M0   |   衝突と再計画の一致率")
    bars(a,["Avoidable","Trapped"],{m:[get(m)[k] for k in ("avoidable","trapped")] for m in ALL},
         "即時回避可能な衝突 / 全方向衝突（各300局）","%.0f")
    diag = rows("diagnostic")
    bars(b,["Teacher","Student","Focus"],{m:[
        100*mean(x["accuracy"] for x in diag if x["name"].startswith(m) and x["source"]==s
                 and x["group"]==k and x["round"] in (3,6))
        for s,k in (("teacher","all"),("D2","all"),("D2","focus"))] for m in ALL},
        "元教師 / 独立D2 / 重点抽出の一致率（%）","%.1f")
    figure(fig,"diagnosis")


def examples():
    fixed = [r for r in rows("episodes") if r["split"]=="fixed"]
    ref = {(r["name"][-1],r["seed"]):r["food_eaten"] for r in fixed
           if r["mode"]=="M0" and r["method"]=="D3"}
    records = []
    for l in LABELS:
        final = [r for r in fixed if r["method"]=="D4" and r["name"][-1]==l]
        raw = [r for r in final if r["mode"]=="M0"]
        wins = [r for r in final if r["won"]]
        def delta(r):
            return r["food_eaten"]-ref[l,r["seed"]]
        for title,r in [("改善",max(raw,key=delta)),("悪化",min(raw,key=delta)),
                        ("最高得点",max(raw,key=lambda x:x["food_eaten"])),
                        ("制覇",min(wins,key=lambda x:x["steps"]) if wins else None)]:
            if r:
                records.append(dict(trial=l,seed=r["seed"],example=title,mode=r["mode"],
                                    score=r["food_eaten"],change=delta(r) if r["mode"]=="M0" else None))
    for x in records:
        options = [v for v in records if v["example"]==x["example"]]
        f = min if x["example"]=="悪化" else max
        x["public"] = x is f(options,key=lambda v:v["change"] if x["example"] in ("改善","悪化") else v["score"])
    return records


def media(p):
    p.stage("replay",detail="グラフ・代表リプレイ作成",evaluated=0,total_evaluations=63)
    plots()
    chosen = examples()
    table("examples",chosen)
    n = 0
    with viewer(ROOT/"render") as public, viewer(ROOT/"detail") as local:
        for l in LABELS:
            clips = []
            selectors = [t for t in chosen if t["trial"]==l]
            seeds = sorted(set(t["seed"] for t in selectors))
            for t in selectors:
                seed,mode = t["seed"],t["mode"]
                teacher = read(folder("fixed","B2",seed))
                clips.append(dict(condition="AS pair",imitation=True,dagger=True,recovery=True,
                    forage=True,factorial=True,dynamic=True,cross=True,interventions=True,routes=True,
                    trial=l,seed=seed,transition=0,frames=[track(teacher,"B2","教師 B2")],
                    score=teacher["food_eaten"],left=f"D3 R6 {mode}",right=f"D4 R6 {mode}",focus=0,
                    example=f"{l}　{mode} {t['example']}（D4 {t['score']}点）"))
            for m in ALL:
                name = m+"-"+l
                for r in ([3] if m=="D2" else [4,5,6]):
                    agent = Policy(model(name,r))
                    for mode in MODES:
                        key = f"{m} R{r} {mode}"
                        cache = ROOT/"clips"/f"{name}-{r}-{mode}.json"
                        if not cache.exists():
                            save(cache,roll(agent,seeds,mode,p,key,capture=seeds))
                        by_seed = {row["seed"]:row for row in read(cache)["rows"]}
                        if r in (3,6):
                            stored = read(path("fixed",name,mode))["rows"]
                            if any(stored[s-bc.FIXED.start]["actions"]!=by_seed[s]["actions"] for s in seeds):
                                full = roll(agent,bc.FIXED,mode,p,key,capture=seeds)
                                by_seed = {x["seed"]:x for x in full["rows"] if x["seed"] in seeds}
                            assert all(stored[s-bc.FIXED.start]["actions"]==by_seed[s]["actions"] for s in seeds)
                        for clip in clips:
                            row = by_seed[clip["seed"]]
                            train.simulate(row)
                            assert len(row["probabilities"])==row["steps"]
                            assert np.allclose(np.sum(row["probabilities"],axis=1),1,atol=2e-6)
                            tr = track(row,key,key)
                            ee = scan(row,focus_only=True)[0] if row["losses"] else []
                            tr.update(losses=row["losses"],queries=annotations(row),
                                      recoveries=[e["recovery"] for e in ee if e["recovery"]])
                            clip["frames"].append(tr)
                        n += 1
                        p.update(evaluated=n)
                    del agent
                    gc.collect()
            for c,t in zip(clips,selectors,strict=True):
                c["steps"] = max(v["steps"] for v in c["frames"])
                local(c)
                if t["public"]:
                    public(c)
    for f in ("clips.csv","viewer.html"):
        replace_result(ROOT/"render"/f,PUBLIC/f)
    print("Verified all student tracks",n,flush=True)
