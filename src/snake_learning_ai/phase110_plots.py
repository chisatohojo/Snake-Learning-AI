"""Figures from verified, unselected episodes."""
import numpy as np

from .phase103 import replace_result
from .phase106_plots import COLORS
from .phase107_plots import axes, bars, label
from .phase110 import ROOT, PUBLIC, METHODS, MODES, read


def save(fig,key):
    path=ROOT/(key+".png")
    fig.savefig(path,dpi=140)
    replace_result(path,PUBLIC/path.name)


def plots(scores,stats,space,ratios):
    summary={(r["method"],r["mode"]):r for r in stats}
    matched={(r["method"],r["mode"]):r for r in space if r["matched"] and r["band"]=="60+"}
    def compare(ax,key,title,source=summary,scale=1,digits=2):
        values=[[source[m,k][key]*scale if source[m,k][key] is not None else np.nan for k in MODES]
                for m in METHODS]
        bars(ax,title,MODES,METHODS,values,digits)
        for annotation in ax.texts:
            annotation.set_fontsize(7)
        ax.tick_params(axis="x",labelsize=8)
    for stem,title,left,right in [
        ("score","固定評価  |  各条件500件",("score","平均得点"),("maximum","最高得点",summary,1,0)),
        ("interventions","退路介入  |  E0との差は各エピソードで1回だけ計上",("per_1k","千手あたり介入"),
         ("delta","平均得点差")),
        ("cycles","継続介入の副作用",("new_loops","新規循環エピソード数",summary,1,0),
         ("skipped","餌を取れる手から変更した回数",summary,1,0)),
        ("recovery","体長60以上  |  E0～E3の体長構成を調整",("losses_per_1k","千手あたり喪失",matched),
         ("hits_1k","千手あたり衝突",matched))]:
        fig,a,b=axes(title)
        compare(a,*left)
        compare(b,*right)
        save(fig,stem)
    for f in ("F0","F3"):
        for stem,title in [("scores","得点分布"),("growth","条件付き体長到達率（%）"),
                           ("ratio","初回E1介入のみの得点差と空間比")]:
            fig,a,b=axes(f+"  |  "+title)
            for ax,m in zip((a,b),METHODS):
                for e,color in enumerate(COLORS):
                    mode=f+"-E"+str(e)
                    if stem=="scores":
                        vals=[r["food_eaten"] for r in scores.values() if r["method"]==m and r["mode"]==mode]
                        ax.hist(vals,bins=np.arange(0,max(110,max(vals)+6),5),histtype="step",lw=2,color=color,label=mode)
                    elif stem=="growth":
                        r=summary[m,mode]
                        ax.plot(list(range(40,101,10)),[100*r[f"conditional{i}"] if r[f"conditional{i}"] is not None
                                else np.nan for i in range(40,101,10)],"o-",color=color,label=mode)
                    else:
                        subset=[x for x in ratios if x["method"]==m and x["f"]==f and x["comparison"]=="raw"]
                        values=[x["score"] if x["score"] is not None else np.nan for x in subset]
                        rects=ax.bar([x["bin"] for x in subset],values,color=[COLORS[2] if v>=0 else COLORS[1] for v in values])
                        ax.axhline(0,lw=.7,color=COLORS[0])
                        ax.bar_label(rects,labels=[f'n={x["n"]}' for x in subset],fontsize=8,padding=3)
                        ax.tick_params(axis="x",labelrotation=25)
                        ax.margins(y=.15)
                        break
                if stem!="ratio":
                    ax.legend(frameon=False)
                ax.set_xlabel(dict(scores="Score",growth="Next length threshold",ratio="A / L")[stem])
                label(ax,m)
            save(fig,stem+"_"+f)
    fig,a,b=axes("評価と再照合  |  各モデル800件と初回のみの分岐600件を処理")
    runtime=read(PUBLIC/"runtime.json")
    for ax,key,title in [(a,"speed","固定評価換算 件/秒"),(b,"rss_mib","試行終了時のRSS（MiB）")]:
        bars(ax,title,list("ABCDE"),METHODS,[[x[key] for x in runtime if not x["verify"]
             and x["trial"].startswith(m)] for m in METHODS],1)
    save(fig,"runtime")
    outcomes()


def outcomes():
    aligned={(r["method"],r["mode"]):r for r in read(PUBLIC/"paired_recovery.json")
             if r["band"]=="60+" and r["contrast"]=="F3-E3"}
    fig,a,b=axes("体長60以上の退路喪失  |  E0とE3で喪失時の体長分布を調整")
    keys=("F3-E0","F3-E3")
    for ax,key,title,scale in [(a,"recovery","回復率（%）",100),(b,"latency","回復した場合の平均手数",1)]:
        bars(ax,title,keys,METHODS,[[aligned[m,k][key]*scale for k in keys] for m in METHODS])
    save(fig,"matched_recovery")

    stats={(r["method"],r["mode"]):r for r in read(PUBLIC/"summary.json") if r["letter"]=="all"}
    fig,a,b=axes("無餌終了と再訪の違い  |  各条件500件")
    for ax,key,title in [(a,"no_food_limit","無餌400手で終了"),(b,"repeat_episodes","同一配置の再訪あり（脱出を含む）")]:
        bars(ax,title,MODES,METHODS,[[stats[m,k][key] for k in MODES] for m in METHODS],0)
        ax.tick_params(axis="x",labelsize=8)
    save(fig,"timeout")
