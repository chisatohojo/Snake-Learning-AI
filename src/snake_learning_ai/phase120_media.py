"""Phase 12 figures and synchronized browser records for a fixed development seed."""
from statistics import mean
from pathlib import Path
import numpy as np

from .phase120 import PUBLIC, ROOT, TRIALS, DEV, table, read, guarded, replace_result
from .phase120_eval import model_at, BatchPolicy, rollout, trace, MODES, play, divergence
from .phase90_media import viewer
from .phase107_plots import axes, label, COLORS, FONT


def rows(name):
    return read(PUBLIC/(name+".json"))


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=145)
    replace_result(tmp,PUBLIC/tmp.name)


def grouped(ax, title, ticks, data, fmt="%.1f"):
    x = np.arange(len(ticks))
    for i,(method,values) in enumerate(data.items()):
        bars = ax.bar(x+(i-.5)*.4,values,width=.38,color=COLORS[i],label=method)
        ax.bar_label(bars,fmt=fmt,fontsize=9,padding=3)
    ax.set_xticks(x,ticks)
    ax.margins(y=.25)
    ax.legend(frameon=False,ncol=2,loc="upper center")
    label(ax,title)


def plots():
    methods = ("I0","I1")
    for file, title, items, fields in [
        ("learning","教師検証と学習損失",rows("learning"),[("accuracy","検証一致率（%）",100),("loss","Cross entropy",1)]),
        ("development","無介入の自律プレイ  |  開発50環境 × 各3試行",rows("development"),
         [("score","平均得点",1),("life","平均生存手数",1)])]:
        fig,a,b = axes(title)
        for ax,(key,heading,mult) in zip([a,b],fields):
            for i,method in enumerate(methods):
                for trial in [method+"-"+l for l in "ABC"]+[method]:
                    y = [mult*mean(r[key] for r in items if r["name"].startswith(trial) and r["epoch"]==e)
                         for e in range(1,6)]
                    ax.plot(range(1,6),y,color=COLORS[i],alpha=1 if trial==method else .2,
                            marker="o" if trial==method else None,label=method if trial==method else None)
            ax.set_xticks(range(1,6))
            ax.set_xlabel("Epoch")
            ax.legend(frameon=False)
            label(ax,heading)
        figure(fig,file)
    agree = rows("agreement")
    final = rows("results")
    def metric(m,k,f):
        return mean(r[f] for r in agree if r["name"].startswith(m+"-") and r["epoch"]==5 and r["group"]==k)
    fig,a,b = axes("教師行動一致率  |  3試行の平均（%）")
    for ax,heading,groups in [(a,"判断の種類",["all","single","multi","different","beam"]),
                              (b,"体長",["3-29","50-99","200-249","350-389","397-399"])]:
        grouped(ax,heading,groups,{m:[100*metric(m,k,"accuracy") for k in groups] for m in methods})
    figure(fig,"accuracy")
    fig,a,b = axes("混同行列  |  行は教師、列は予測  ·  教師行動別の割合（%）")
    for m,ax in zip(methods,[a,b]):
        arr=np.array([[metric(m,"all",f"true{i}_pred{j}") for j in range(3)] for i in range(3)])
        arr=100*arr/arr.sum(1,keepdims=True)
        ax.imshow(arr,cmap="Blues",vmin=0,vmax=100)
        ax.set_title(m)
        ax.set_xticks(range(3),["Forward","Left","Right"])
        ax.set_yticks(range(3),["Forward","Left","Right"])
        for i,j in np.ndindex(3,3):
            ax.text(j,i,f"{arr[i,j]:.2f}",color="white" if arr[i,j]>50 else "#163149",ha="center",va="center")
    figure(fig,"confusion")
    fig,a,b = axes("自律走行  |  各条件100環境 × 3試行")
    for ax,key,title in [(a,"score","平均得点"),(b,"life","平均生存手数")]:
        grouped(ax,title,["M0","M1","M2","New M0"],{m:[r[key] for r in final if r["method"]==m] for m in methods})
    figure(fig,"autonomy")
    fig,a,b = axes("推論時間  |  1判断あたり μs ・ 小さいほど高速")
    timing = rows("inference")
    for ax,batch in [(a,1),(b,64)]:
        methods = [r["method"] for r in timing if r["device"]=="cpu" and r["batch"]==batch]
        grouped(ax,f"Batch {batch}",methods,
               {k:[r["us"] for r in timing if r["device"]==k and r["batch"]==batch] for k in ("cpu","cuda")})
    figure(fig,"speed")


def track(row,key,title):
    return dict(key=key,model="",policy=title,label="F3",rule=True,steps=row["steps"],
        life=row["survival_steps"],score=row["food_eaten"],end=row["end_reason"],
        apples=row["apples"],actions=row["actions"],logs=[],probabilities=row.get("probabilities"),
        first=None if key=="B2" else divergence(row)[0])


def publish(p):
    p.stage("replay",detail="教師と生徒の並列再生",evaluated=0,total_evaluations=54)
    plots()
    seed = DEV.start
    teacher = play("B2",seed)
    count = 0
    clips = []
    for letter in "ABC":
        series = [track(teacher,"B2","教師 B2")]
        for method in ("I0","I1"):
            name = method+"-"+letter
            for epoch in (1,3,5):
                agent = BatchPolicy(model_at(name,epoch))
                for mode in MODES:
                    guarded(p)
                    key = f"{name} {mode} epoch {epoch}"
                    p.update(detail=key)
                    r = rollout(agent,DEV if mode=="M0" else [seed],mode,p,key,[seed])[0]
                    if mode=="M0":
                        saved = read(trace("dev",name,epoch,mode))["rows"][0]
                        assert dict(r,probabilities=None)==saved
                    series.append(track(r,key,key))
                    count += 1
                    p.update(evaluated=count)
                del agent
        clips.append(dict(condition="AS pair",imitation=True,forage=True,factorial=True,dynamic=True,
                      cross=True,interventions=True,routes=True,trial=letter,seed=seed,transition=0,
                      frames=series,steps=max(x["steps"] for x in series),score=teacher["food_eaten"],
                      left="B2",right=f"I1-{letter} M0 epoch 5",focus=0,example=f"模倣学習 {letter}"))
    tmp = ROOT/"render"
    with viewer(tmp) as add:
        for c in clips:
            add(c)
    for file in ("clips.csv","viewer.html"):
        replace_result(tmp/file,PUBLIC/file)
