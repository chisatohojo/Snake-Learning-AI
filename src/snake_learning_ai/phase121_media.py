"""Paired tracks on the same fixed seed. All annotations are post-hoc."""
from statistics import mean
import gc

import numpy as np

from .phase107_plots import axes, label, FONT
from .phase90_media import viewer
from .phase120_media import track
from .phase113 import folder
from .phase121_label import query, replay
from .phase121_eval import (ROOT,PUBLIC,LOW,ALL,MODES,LABELS,read,save,guarded,path,
                            roll,Policy,model,bc,ev)
from .phase103 import replace_result

COLORS = ("#566679","#245993","#a84a11","#087762")


def rows(name):
    return read(PUBLIC/(name+".json"))


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=140)
    replace_result(tmp,PUBLIC/tmp.name)


def bars(ax,keys,values,title,fmt="%.2f"):
    for i,(name,series) in enumerate(values.items()):
        w = .8/len(values)
        rect = ax.bar(np.arange(len(keys))-.4+(i+.5)*w,series,w,color=COLORS[i],label=name)
        if len(keys)<=3:
            ax.bar_label(rect,fmt=fmt,fontsize=8,padding=2)
    ax.set_xticks(range(len(keys)),keys)
    ax.margins(y=.3)
    ax.legend(ncol=len(values),fontsize=9,loc="upper center",frameon=False)
    label(ax,title)


def plots():
    final = rows("results")
    learning = rows("learning")
    diag = rows("diagnostic")
    def get(m,mode="M0",split="fixed"):
        return next(x for x in final if (x["method"],x["mode"],x["split"])==(m,mode,split))
    fig,a,b = axes("自律性能   |   最終ラウンド、各方式3学習seed")
    bars(a,["Fixed","New"],{m:[get(m,split=k)["score"] for k in ("fixed","new")] for m in ALL},
         "M0  CNN単独の平均得点")
    bars(b,["M1","M2"],{m:[get(m,k)["score"] for k in MODES[1:]] for m in ALL},
         "ルール補助を加えた平均得点")
    figure(fig,"autonomy")
    old = read(bc.PUBLIC/"development.json")
    fig,a,b = axes("学習曲線   |   R0 は共通の初期 I0、細線は学習seed別")
    for i,m in enumerate(ALL[1:],1):
        for ax,field,title,first in [
            (a,"dev","開発50局のM0平均得点",lambda l:mean(x["score"] for x in old if x["name"]=="I0-"+l and x["epoch"]==5)),
            (b,"teacher","教師32局での一致率（%）",lambda l:next(x["accuracy"] for x in read(bc.PUBLIC/"learning.json") if x["name"]=="I0-"+l and x["epoch"]==5))]:
            curves = []
            for l in LABELS:
                y = np.array([first(l)]+[x[field] for x in learning if x["name"]==m+"-"+l])
                if field=="teacher":
                    y *= 100
                curves.append(y)
                ax.plot(y,color=COLORS[i],alpha=.23)
            ax.plot(np.mean(curves,axis=0),color=COLORS[i],marker="o",label=m)
            ax.set_xticks(range(4),["R0","R1","R2","R3"])
            ax.legend(frameon=False)
            label(ax,title)
    figure(fig,"learning")
    fig,a,b = axes("退路の喪失と補助への依存   |   固定100環境")
    bars(a,["Avoidable","Blocked"],{m:[get(m)[k] for k in ("avoidable","trapped")] for m in ALL},
         "M0  即時回避可能・全方向衝突（局数）","%.0f")
    adjusted = rows("adjusted")
    bars(b,["Observed","Adjusted"],{m:[1000*get(m,"M2")["rate"],
         1000*mean(v["adjusted"] for v in adjusted if v["method"]==m)] for m in ALL},
         "M2  千手あたり介入回数・体長標準化後")
    figure(fig,"retreat")
    fig,a,b = axes("教師と生徒の訪問分布と再計画   |   学習には診断局を使用しない")
    dist = rows("distribution")
    for i,m in enumerate((*ALL,"B2")):
        a.plot(range(len(LOW)),[x["share" if m=="B2" else m+"M0"]*100 for x in dist],
               label=m,marker=".",color=(*COLORS,"#85348f")[i])
    a.legend(frameon=False)
    a.set_xticks(range(len(LOW)),LOW,rotation=35)
    label(a,"体長帯の下限と訪問割合（%）   B2学習局・固定M0")
    bars(b,["All","Loss","Crash"],{m:[100*mean(x["accuracy"] for x in diag if
          x["name"].startswith(m) and x["round"] in (0,3) and x["group"]==k)
          for k in ("all","loss","collision")] for m in ALL},"独立診断のB2再計画と一致（%）","%.1f")
    figure(fig,"states")


def examples():
    scores = {(x["name"],x["seed"]):x for x in rows("episodes")
              if x["split"]=="fixed" and x["mode"]=="M0"}
    options = []
    for l in LABELS:
        clear = [r for r in read(path("fixed","D2-"+l,"M2"))["rows"] if r["won"] and r["diff_step"]]
        gain = {s:scores["D2-"+l,s]["food_eaten"]-scores["I0-"+l,s]["food_eaten"] for s in bc.FIXED}
        best,worst = max(gain,key=gain.get),min(gain,key=gain.get)
        if clear and gain[best]>0>gain[worst]:
            success = next((r["seed"] for r in clear if r["seed"] not in (best,worst)),clear[0]["seed"])
            options.append((l,[(best,"M0 改善","M0"),(worst,"M0 悪化","M0"),
                               (success,"教師と分岐後に制覇・補助あり","M2")]))
    if not options:
        raise ValueError("Check available outcomes before labelling examples")
    return options[0]


def annotations(row):
    history = set()
    points = {1,row["diff_step"],row["steps"],*row["losses"][:20]}
    points.update(row["steps"]-j for j in (1,5,10))
    queries = {}
    for i,b,d,f,h,_,_ in replay(row):
        if not h:
            history.clear()
        if i+1 in points:
            route,k,info = query(b,d,f,h,history)
            queries[str(i+1)] = [route[0],k,info["duration"],info["outcome"]=="valid"]
        history.add(b)
    return queries


def publish(p):
    p.stage("replay",detail="代表例・ラウンド別並列再生",evaluated=0,total_evaluations=30)
    plots()
    letter,selected = examples()
    seeds = [v[0] for v in selected]
    clips = []
    for seed,title,mode in selected:
        teacher = read(folder("fixed","B2",seed))
        clips.append(dict(condition="AS pair",imitation=True,dagger=True,forage=True,factorial=True,
                          dynamic=True,cross=True,interventions=True,routes=True,trial=letter,seed=seed,
                          transition=0,frames=[track(teacher,"B2","教師 B2")],score=teacher["food_eaten"],
                          left=f"I0 R0 {mode}",right=f"D2 R3 {mode}",focus=0,example=title))
    n = 0
    for m in ALL:
        name = m+"-"+letter
        for r in ([0] if m=="I0" else [1,2,3]):
            agent = Policy(model(name,r))
            for mode in MODES:
                key = f"{m} R{r} {mode}"
                cache = ROOT/"clips"/f"{name}-{r}-{mode}.json"
                if not cache.exists():
                    result = roll(agent,seeds,mode,p,key,capture=seeds)
                    save(cache,result)
                for clip,row in zip(clips,read(cache)["rows"],strict=True):
                    assert row["seed"]==clip["seed"]
                    if r in (0,3):
                        stored = read(path("fixed",name,mode))["rows"][row["seed"]-bc.FIXED.start]
                        assert stored["actions"]==row["actions"],(name,mode,row["seed"])
                    tr = track(row,key,key)
                    tr.update(losses=row["losses"],queries=annotations(row))
                    clip["frames"].append(tr)
                n += 1
                p.update(evaluated=n)
            del agent
            gc.collect()
    with viewer(ROOT/"render") as add:
        for c in clips:
            c["steps"] = max(t["steps"] for t in c["frames"])
            add(c)
    for f in ("clips.csv","viewer.html"):
        replace_result(ROOT/"render"/f,PUBLIC/f)
