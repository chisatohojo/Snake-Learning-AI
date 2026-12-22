"""Figures built from the episode and paired-trial summaries."""
from matplotlib.figure import Figure
import numpy as np

from .phase106_plots import FONT
from .phase107 import PUBLIC, ROOT
from .phase103 import replace_result
from .training_report import style

BLUE, GREEN = "#2c5687","#04816a"
COLORS = [BLUE, GREEN]
METHODS=("AS1","AS2")
MODES=("F0","F1","F2","F3")


def axes(title):
    f=Figure(figsize=(12,5),layout="constrained")
    f.suptitle(title,fontproperties=FONT,fontsize=16)
    return f,*f.subplots(1,2)


def label(ax,title):
    style(ax,title)
    ax.set_title(title,loc="left",fontproperties=FONT)


def save(f,stem):
    path=ROOT/(stem+".png")
    f.savefig(path,dpi=145)
    replace_result(path,PUBLIC/path.name)


def bars(ax,title,labels,names,values,digits=1):
    x=np.arange(len(labels))
    for j,(name,val) in enumerate(zip(names,values,strict=True)):
        b=ax.bar(x+.39*(j-.5),val,width=.37,label=name,color=COLORS[j])
        ax.bar_label(b,fmt=f"%.{digits}f",fontsize=9,padding=2)
    ax.set_xticks(x,labels)
    ax.margins(y=.2)
    ax.legend(ncol=2,frameon=False,loc="upper center")
    label(ax,title)


def plots(curves,times,stats,space,order,release):
    f,a,b=axes("AS1 / AS2   |   開発評価の推移   ·   5試行 × 50環境seed")
    for ax,field,title in [(a,"score","平均得点"),(b,"moving","直近3時点の移動平均")]:
        for method,color in zip(METHODS,COLORS):
            selected=[x for x in curves if x["method"]==method and x["step"]>=1000000]
            ax.plot([x["step"]/1e6 for x in selected],[x[field] for x in selected],
                    marker="o",label=method,color=color)
        ax.set_xlabel("Environment steps (millions)")
        ax.legend(frameon=False)
        label(ax,title)
    save(f,"learning")

    ref={(x["method"],x["m"],x["mode"]):x for x in stats if x["letter"]=="all"}
    def vals(metric,m,scale=1):
        return [[scale*ref[k,m,mode][metric] for mode in MODES] for k in METHODS]
    f,a,b=axes("固定評価   |   F0 単独　F1 下限　F2 循環脱出　F3 併用")
    for m,ax in enumerate((a,b),1):
        bars(ax,f"{m}00万実遷移・平均得点",MODES,METHODS,vals("score",m),2)
    save(f,"fixed")
    f,a,b=axes("無餌循環   |   同一の固定環境seedで比較")
    for m,ax in enumerate((a,b),1):
        bars(ax,f"{m}00万・無餌打ち切り件数 / 500",MODES,METHODS,vals("no_food_limit",m),0)
    save(f,"loops")

    def f0(metric):
        return [[ref[k,m,"F0"][metric] for m in (1,2)] for k in METHODS]
    f,a,b=axes("F0   |   非終端の将来価値と衝突")
    bars(a,"U が −1 未満の割合（1万候補あたり）",["1M","2M"],METHODS,
         [[10000*x for x in line] for line in f0("u_low_rate")],2)
    bars(b,"回避可能な衝突件数 / 500",["1M","2M"],METHODS,f0("avoidable"),0)
    save(f,"bounds")

    bins=["3","10","20","30","40","50","60","70"]
    f,a,b=axes("200万 F0   |   同じ体長分布にそろえた比較")
    for ax,key,title in [(a,"loss_1k","退路喪失 / 千手"),(b,"collision_1k","衝突 / 千手")]:
        for k,c in zip(METHODS,COLORS):
            group=[x for x in space if x["method"]==k and x["m"]==2 and x["matched"] and
                   x["mode"]=="F0" and x["letter"]=="all" and x["band"] in bins]
            ax.plot([x["band"] for x in group],[x[key] for x in group],"o-",color=c,label=k)
        ax.legend(frameon=False)
        ax.set_xlabel("Length band (lower edge)")
        label(ax,title)
    save(f,"space")

    f,a,b=axes("AS2   |   順序面を改変した時の選択変更率（%）・分布外診断")
    for ax,key,title in [(a,"change_rate","全行動前"),(b,"before_rate","退路喪失を招く移動の直前")]:
        for m,c in enumerate(COLORS,1):
            for variant,marker in (("zero","o-"),("reverse","s--")):
                group=[x for x in order if x["m"]==m and x["letter"]=="all" and
                       x["variant"]==variant and x["band"] in bins]
                ax.plot([x["band"] for x in group],[100*x[key] if x[key]!=None else np.nan for x in group],
                        marker,label=f"{m}M {variant}",color=c)
        ax.legend(frameon=False)
        ax.set_xlabel("Length band (lower edge)")
        label(ax,title)
    save(f,"order")

    f,a,b=axes("100万から200万への延長   |   RTX 3050")
    def measure(key):
        return [[x[key] for x in times if x["method"]==k] for k in METHODS]
    bars(a,"学習速度（実遷移 / 秒）",list("ABCDE"),METHODS,measure("speed"),0)
    bars(b,"プロセス最大RAM（MiB）",list("ABCDE"),METHODS,measure("rss"),0)
    save(f,"runtime")
