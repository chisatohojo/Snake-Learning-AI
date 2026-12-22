"""Build the publication figures directly from the verified 500-episode cells."""
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from pathlib import Path
import numpy as np

from .phase106 import PUBLIC, ROOT, MODES, BUDGETS, read, replace_result
from .training_report import style


COLORS = ("#495d73","#cf641f","#008570","#644aac")
FONT = FontProperties(fname="C:/Windows/Fonts/meiryo.ttc") if Path("C:/Windows/Fonts/meiryo.ttc").exists() else None


def canvas(title):
    fig=Figure(figsize=(12,5),layout="constrained")
    fig.suptitle(title,fontsize=16,color="#112c43",fontproperties=FONT)
    return fig,fig.subplots(1,2)


def save(fig,key):
    tmp=ROOT/(key+".png")
    fig.savefig(tmp,dpi=150)
    replace_result(tmp,PUBLIC/tmp.name)
    fig.clear()


def series(ax,data,title,labels=None):
    style(ax,title)
    if FONT:
        ax.set_title(ax.get_title(loc="left"),loc="left",fontproperties=FONT)
    for i,(mode,color,values) in enumerate(zip(MODES,COLORS,data,strict=True)):
        if values in data[:i]:
            continue
        label=" / ".join(f for f,v in zip(MODES,data) if v==values)
        ax.plot(range(len(values)),values,marker="os^D"[i],label=label,color=color,
                lw=2,markersize=7 if i%2==0 else 4,linestyle="--" if i%2 else "-")
    ax.set_xticks(range(len(values)),labels or ["1M","2M","3M","4M"])
    ax.legend(ncol=2,loc="best",frameon=True,edgecolor="none",framealpha=.94)


def plots(summary,events,cycles):
    fixed=read(PUBLIC/"fixed.json")
    grid={(x["mode"],x["m"]):x for x in summary if x["trial"]=="all"}
    def field(key):
        return [[grid[f,m][key] for m in BUDGETS] for f in MODES]

    fig,(a,b)=canvas("AS1   |   固定評価の平均と分布   ·   各条件 500 エピソード")
    series(a,field("score"),"平均得点と実遷移数")
    for i,(f,color) in enumerate(zip(MODES,COLORS)):
        scores=[x["food_eaten"] for x in fixed if x["m"]==4 and x["mode"]==f]
        counts=np.histogram(scores,[0,10,20,30,40,50,60,70,80,401])[0]
        b.bar(np.arange(9)+.19*(i-1.5),counts,width=.185,color=color,label=f)
    b.set_xticks(range(9),[str(10*i)+"+" for i in range(9)])
    style(b,"400万時点の得点帯別件数  (10点幅、80点以上を統合)")
    if FONT:
        b.set_title(b.get_title(loc="left"),loc="left",fontproperties=FONT)
    b.legend(frameon=False)
    save(fig,"scores")

    fig,(a,b)=canvas("将来価値の下限   |   候補の補正と行動の変更")
    x=np.arange(4)
    for i,(key,label,color) in enumerate([("low","U < -1",COLORS[0]),("floor_changes","Action changed",COLORS[1])]):
        a.bar(x+.34*(i-.5),field(key)[1],.33,color=color,label=label)
    style(a,"F1   /   逸脱候補数と選択変更回数")
    if FONT:
        a.set_title(a.get_title(loc="left"),loc="left",fontproperties=FONT)
    a.set_xticks(x,["1M","2M","3M","4M"])
    a.legend(frameon=False)
    delays=[r["survival"] for r in events if r["mode"]=="F1" and r["avoided"] and
            r["m"]==4 and r["i"]==r["first_change"]]
    bars=b.bar(range(5),np.histogram(delays,[1,2,3,10,50,np.inf])[0],color=COLORS[1])
    b.bar_label(bars)
    b.set_xticks(range(5),["1","2","3–9","10–49","50+"])
    style(b,"400万 F1   /   最初の衝突回避からの生存手数別件数")
    if FONT:
        b.set_title(b.get_title(loc="left"),loc="left",fontproperties=FONT)
    save(fig,"floor")

    fig,(a,b)=canvas("無餌循環   |   検出後の転帰")
    series(a,field("no_food_limit"),"無餌打ち切り件数")
    a.set_ylim(0,21)
    a.set_yticks(range(0,21,4))
    for i,f in enumerate(MODES[2:]):
        cases=[r for r in cycles if r["mode"]==f and r["m"]==4]
        counts=[len(cases),sum(r["escaped"] for r in cases),sum(r["another"] for r in cases),
                sum(not r["escaped"] for r in cases)]
        bars=b.bar(x+.36*(i-.5),counts,.345,color=COLORS[2+i],label=f)
        b.bar_label(bars)
    style(b,"400万   /   無餌区間単位の件数")
    if FONT:
        b.set_title(b.get_title(loc="left"),loc="left",fontproperties=FONT)
    b.set_xticks(x,["Detected","Escaped","Recurred","Unresolved"])
    b.legend(frameon=False)
    save(fig,"cycles")

    fig,(a,b)=canvas("得点の分解   |   2 つの平均の和が全件平均")
    series(a,field("capped"),"50点までの部分   /   min(S, 50)")
    series(b,field("excess"),"50点超の部分   /   max(S − 50, 0)")
    save(fig,"components")

    fig,(a,b)=canvas("高体長   |   到達と衝突")
    lengths=read(PUBLIC/"length.json")
    series(a,[[100*grid[f,4][f"reach{l}"] for l in (40,50,60,70,80)] for f in MODES],
           "400万   /   体長別到達率 (%)",["40+","50+","60+","70+","80+"])
    series(b,[[r["collisions_1k"] for r in lengths if r["mode"]==f and r["level"]==60
               and r["trial"]=="all" and r["group"]=="matched"] for f in MODES],
           "体長60以上   /   方式間で体長をそろえた衝突数（千手あたり）")
    save(fig,"length")
