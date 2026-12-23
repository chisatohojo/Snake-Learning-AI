"""Plots for the matched training budgets."""
import numpy as np
from .phase103 import replace_result
from .phase107_plots import COLORS, axes, bars, label
from .phase108 import ROOT, PUBLIC
from .phase108_eval import METHODS, MODES
from .phase108_branch import LAGS


def save(fig,stem):
    path=ROOT/(stem+".png")
    fig.savefig(path,dpi=140)
    replace_result(path,PUBLIC/path.name)


def lines(ax,groups,key,title,scale=1):
    for (name,x,rows),color in zip(groups,COLORS,strict=True):
        y=[scale*r[key] if r[key] is not None else np.nan for r in rows]
        ax.plot(x,y,"o-",label=name,color=color)
    ax.legend(frameon=False)
    label(ax,title)


def plots(curves,times,stats,data,space,order,branches,*,age=3,output=save):
    ref={(r["method"],r["m"],r["mode"]):r for r in stats if r["letter"]=="all"}
    fig,a,b=axes(f"固定評価  |  {age}00万実遷移・各条件500件")
    for ax,key,title,digits in [(a,"score","平均得点",2),(b,"no_food_limit","無餌打ち切り件数",0)]:
        bars(ax,title,MODES,METHODS,[[ref[k,age,f][key] for f in MODES] for k in METHODS],digits)
    output(fig,"fixed")
    steps=np.arange(10,10*age+1)/10
    dev=[(k,steps,[x for x in curves if x["method"]==k and x["step"]>=1000000]) for k in METHODS]
    for stem,left,right in [
        ("learning",("score","平均得点"),("moving","直近3時点の移動平均")),
        ("scores",("median","中央値"),("maximum","最高得点")),
        ("development",("survival","平均生存手数"),("loop_rate","無餌循環率")),
        ("variation",("sd","試行間標準偏差"),("loops","無餌循環件数"))]:
        fig,a,b=axes(f"開発評価  |  5試行 × 50環境seed")
        for ax,(key,title) in zip((a,b),(left,right)):
            lines(ax,dev,key,title)
            ax.set_xlabel("Environment steps (millions)")
        output(fig,stem)

    fig,a,b=axes(f"{age}00万 F0  |  得点分布と成長")
    for method,c in zip(METHODS,COLORS):
        scores=[r["food_eaten"] for (k,m,f,_,_),r in data.items() if (k,m,f)==(method,age,"F0")]
        a.hist(scores,bins=np.arange(0,max(105,max(scores)+6),5),histtype="step",linewidth=2,color=c,label=method)
        r=ref[method,age,"F0"]
        b.plot([str(i) for i in range(40,101,10)],
               [100*r[f"conditional{i}"] if r[f"conditional{i}"] is not None else np.nan for i in range(40,101,10)],
               "o-",label=method,color=c)
    label(a,"得点分布（5点刻み、件）")
    label(b,"直前の体長帯から次の下限まで到達した割合（%）")
    for ax in (a,b):
        ax.legend(frameon=False)
    output(fig,"distribution")
    bands=["30","40","50","60","70","80"]
    fig,a,b=axes(f"{age}00万 F0  |  同じ体長分布での比較")
    selected=[(k,bands,[r for r in space if r["method"]==k and r["letter"]=="all" and r["m"]==age
                        and r["mode"]=="F0" and r["matched"] and r["band"] in bands]) for k in METHODS]
    lines(a,selected,"loss_1k","退路喪失 / 千手")
    lines(b,selected,"collision_1k","衝突 / 千手")
    for ax in (a,b):
        ax.set_xlabel("Length band (lower edge)")
    output(fig,"space")
    fig,a,b=axes(f"AS2 F0  |  身体順序面の入力感度（分布外診断）")
    for ax,variant,title in [(a,"zero","ゼロ化による行動変更率（%）"),(b,"reverse","反転による行動変更率（%）")]:
        for m in range(1,age+1):
            group=[r for r in order if r["letter"]=="all" and r["variant"]==variant and
                   r["m"]==m and r["band"] in bands]
            ax.plot(bands,[100*r["change_rate"] if r["n"] else np.nan for r in group],"o-",label=f"{m}M")
        ax.legend(frameon=False)
        ax.set_xlabel("Length band (lower edge)")
        label(ax,title)
    output(fig,"order")
    fig,a,b=axes(f"体長60以上で衝突した{age}00万 F0  |  代替2行動のうち長く生存した方")
    chosen=[(m,list(map(str,LAGS)),[r for r in branches if r["rule"]=="alternative" and r["method"]==m]) for m in METHODS]
    lines(a,chosen,"passed","元の衝突時点を超えた割合（%）",100)
    lines(b,chosen,"plus50","50手以上延命した割合（%）",100)
    for ax in (a,b):
        ax.set_xlabel("Steps before collision")
    output(fig,"branches")
    fig,a,b=axes(f"{age-1}00万から{age}00万への延長  |  RTX 3050")
    for ax,key,title in [(a,"speed","実遷移 / 秒"),(b,"rss","最大RAM（MiB）")]:
        bars(ax,title,list("ABCDE"),METHODS,[[r[key] for r in times if r["method"]==k] for k in METHODS],0)
    output(fig,"runtime")
    fig,a,b=axes(f"{age}00万 F0  |  試行間の違い")
    for ax,key,title,digits in [(a,"score","平均得点",2),(b,"cycles","無餌循環件数",0)]:
        bars(ax,title,list("ABCDE"),METHODS,[[r[key] for r in stats if r["letter"]!="all" and r["method"]==k
             and r["m"]==age and r["mode"]=="F0"] for k in METHODS],digits)
    output(fig,"trials")
