"""Figures for fixed and validation sets, with episode and interval denominators kept separate."""
from statistics import mean
import numpy as np

from .phase103 import replace_result
from .phase106_plots import FONT
from .phase107_plots import axes, label
from .phase111 import ROOT,PUBLIC,read,MODES,NAMES,PLAN

COLORS=["#526980","#058269","#1865be","#a34d80","#c45e26"]


def save(fig,key):
    path=ROOT/(key+".png")
    fig.savefig(path,dpi=140)
    replace_result(path,PUBLIC/path.name)


def columns(ax,names,vals,title,digits=1):
    rects=ax.bar(names,vals,width=.68,color=COLORS[:len(names)])
    ax.bar_label(rects,fmt=f"%.{digits}f",padding=4,fontsize=10)
    ax.margins(y=.18)
    label(ax,title)


def plots():
    rows=read(PUBLIC/"summary.json")
    fixed=read(PUBLIC/"fixed.json")
    times=read(PUBLIC/"runtime.json")
    lengths=read(PUBLIC/"lengths.json")
    for split in ("fixed","validation"):
        modes=MODES if split=="fixed" else MODES[::2][:2]
        title="固定環境  |  G0〜G3は各500件、G4は100件" if split=="fixed" else "新規環境  |  G0・G2 各500件"
        group=[r for r in rows if r["split"]==split and r["trial"]=="all"]
        assert [r["mode"] for r in group]==list(modes)
        fig,a,b=axes(title)
        columns(a,modes,[r["score"] for r in group],"平均得点")
        columns(b,modes,[100*r["no_food_limit_rate"] for r in group],"無餌打ち切り（%）")
        save(fig,"score_"+split)
    fig,a,b=axes("固定環境  |  得点分布と得点到達率")
    for m,c in zip(MODES,COLORS):
        scores=np.array([r["food_eaten"] for r in fixed if r["mode"]==m])
        a.hist(scores,bins=np.arange(0,401,20),weights=np.full(len(scores),100/len(scores)),
               histtype="step",lw=2,label=m,color=c)
        b.plot(PLAN["scores"],[100*np.mean(scores>=s) for s in PLAN["scores"]],"o-",ms=4,label=m,color=c)
    for ax,title in [(a,"得点分布（20点ごとの割合 %）"),(b,"得点到達率（%）")]:
        ax.set_xlabel("Score")
        label(ax,title)
        ax.legend(frameon=False,ncol=3)
    save(fig,"distribution")

    for stem,head,fields in [
        ("food","体長別の餌取得  |  無餌区間の開始体長で分類",
          [("mean","成功時の平均手数",1),("p95","成功時の95パーセンタイル",1)]),
        ("hunger","無餌区間  |  打ち切りを含む全区間",
          [("h100_rate","100手到達率（%）",100),("h400_rate","400手到達率（%）",100)]),
        ("routes","経路の維持  |  全行動前",
          [("tail","静的尻尾経路あり（%）",100),("joint","退路と餌経路を保てる候補あり（%）",100)]),
        ("access","餌への接近  |  全行動前",
          [("has_path","現在の餌への経路あり（%）",100),("progress","BFS距離が短縮する選択（%）",100)])]:
        fig,a,b=axes(head)
        for ax,(field,title,scale) in zip((a,b),fields):
            for mode,c in zip(MODES,COLORS):
                g=[r for r in lengths if r["mode"]==mode and r["trial"]=="all" and
                   r["split"]=="fixed" and r["band"].isdecimal()]
                ax.plot([int(r["band"]) for r in g],[np.nan if r[field] is None else scale*r[field]
                        for r in g],"o-",ms=4,label=mode,color=c)
            ax.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,-.32))
            ax.set_xlabel("Length (lower bound)")
            label(ax,title)
        save(fig,stem)
    fig,a,b=axes("AS1  |  固定環境100件ずつ")
    for ax,field,title in [(a,"score","平均得点"),(b,"steps_per_food","餌1個あたりの手数（0点を除外）")]:
        for mode,c in zip(MODES[:-1],COLORS):
            vals=[x[field] for x in rows if x["mode"]==mode and x["trial"] in NAMES and x["split"]=="fixed"]
            ax.plot(list("ABCDE"),vals,"o-",label=mode,color=c)
        ax.legend(frameon=False,ncol=2)
        label(ax,title)
    save(fig,"trials")

    fig,a,b=axes("推論と経路計算の処理性能  |  G0は新規環境で計測")
    for ax,field,title in [(a,"speed","処理速度（手/秒）"),(b,"rss_mib","各試行の終了時RSS平均（MiB）")]:
        vals=[mean(r[field] for r in times if r["mode"]==m and not r["verify"] and
                   r["split"]==("validation" if m=="G0" else "fixed")) for m in MODES]
        columns(ax,MODES,vals,title,0)
    save(fig,"performance")

    data=read(PUBLIC/"diagnosis.json")
    fig,a,b=axes("G0の無餌終了と取得成功  |  同じ体長に調整した行動前の割合（%）")
    for ax,g,title in [(a,"timeout","終了直前400手"),(b,"success","餌を取得した区間")]:
        names=["blocked","incompatible","declined","adjacent_refused","repeat"]
        vals=[100*next(r["matched_rate"] for r in data if r["group"]==g and r["indicator"]==k) for k in names]
        columns(ax,["経路なし","両立不可","接近せず","隣で見送り","再訪"],vals,title,2)
        for tick in ax.get_xticklabels():
            tick.set_fontproperties(FONT)
        ax.set_ylim(0,100)
    save(fig,"diagnosis")
