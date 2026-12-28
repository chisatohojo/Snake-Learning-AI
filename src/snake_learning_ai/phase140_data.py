"""Published summaries and source-frame cue sheets, with evaluation splits preserved."""
from statistics import mean
from bisect import bisect_right
from pathlib import Path
import csv

from .phase140 import DIRS, FILES, read, csvfile, record, trajectory, BEST, HERO, ALT
from .phase140_media import selected


def results(phase,key):
    p=Path("docs")/f"phase{phase}-results"/(key+".csv")
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def metrics():
    items=[]
    for phase,prefix in [("2","DQN"),("3","DDQN"),("3","CNN")]:
        s=[x for x in results(phase,"summary") if x["policy"].startswith(prefix+"-")]
        items.append((phase,prefix,100*len(s),mean(float(x["score_mean"]) for x in s),
                      max(int(x["score_max"]) for x in s),"summary"))
    for x in results("10_2","summary"):
        if x["group"] in ("Base","AS1","AS2") and x["label"]=="all":
            items.append(("10_2",x["group"],x["n"],x["score"],x["maximum"],"summary"))
    for phase,method in [("12_0","I0"),("12_1","D2"),("12_4","K2"),("13_1","Y3"),("13_2","Z2")]:
        g=next(x for x in results(phase,"results") if x["mode"]=="M0" and x["split"]=="fixed"
               and x.get("method",x.get("name"))==method and x.get("stage","2")=="2")
        items.append((phase,method,g["n"],g["score"],g.get("maximum",g.get("best")),"results"))
    scores=[]
    def add(phase,method,n,avg,high,source,split,mode):
        scores.append(dict(phase=phase.replace("_","."),method=method,mode=mode,split=split,
                           n=int(n),mean_score=round(float(avg),6),maximum=int(high),
                           source=f"docs/phase{phase}-results/{source}.csv"))
    for rec in items:
        add(*rec,"fixed","M0")
    for phase,m in (("13_1","Y3"),("13_2","Z2")):
        for x in results(phase,"results"):
            if x["name"]==m and (x["split"]=="combined" or x["split"]=="fixed" and x["mode"]!="M0"):
                add(phase,m,x["n"],x["score"],x["best"],"results",x["split"],x["mode"])
    bfs=next(x for x in results("3","summary") if x["policy"]=="B3")
    add("3","BFS",100,bfs["score_mean"],bfs["score_max"],"summary","fixed","rule")
    values=[int(x["score"]) for x in results("13_2","bfs")]
    add("13_2","BFS",len(values),mean(values),max(values),"bfs","combined","rule")
    csvfile(DIRS[9]/"research-scores.csv",scores)
    curves=[]
    for k in ("DDQN","CNN","Base","AS1","AS2"):
        old=k in ("DDQN","CNN")
        phase="3" if old else "10_2"
        g=results(phase,"development")
        for t in range(100000,1000001,100000):
            block=[float(x["score_mean" if old else "score"]) for x in g
                   if (x["policy"].startswith(k+"-") if old else x["group"]==k)
                   and int(x["transition" if old else "step"])==t]
            if block:
                curves.append(dict(method=k,transitions=t,mean_score=mean(block),trials=len(block),
                                   source=f"docs/phase{phase}-results/development.csv"))
    csvfile(DIRS[9]/"learning-curves.csv",curves)
    return scores,curves


def tc(frame):
    sec,fr=divmod(int(frame),60)
    return f"{sec//3600:02}:{sec//60%60:02}:{sec%60:02}:{fr:02}"


def timelines():
    entries=read(FILES)
    collection=selected()+[record(s,m) for s in [HERO,ALT] for m in ("M0","M2")]
    scores={}
    for g in collection:
        _,hits=trajectory(g)
        scores[g["source"],g["seed"]]=hits
    series=[]
    highlights=[]
    for name,m in entries.items():
        for j,r in enumerate(m["tracks"]):
            times=scores[r["source"],r["seed"]]
            info=dict(file=name,side="solo" if len(m["tracks"])==1 else ("left","right")[j],
                      model=r["model"],mode=r["mode"],seed=r["seed"])
            for f in [*range(0,m["frames"],60),m["frames"]-1]:
                t=min(r["steps"],m["hi"],m["lo"]+f//(60//m["hz"]))
                series.append(dict(**info,timecode=tc(f),seconds=round(f/60,5),step=t,score=bisect_right(times,t)-1))
            def cue(event,t):
                if m["lo"]<=t<=m["hi"]:
                    f=(t-m["lo"])*(60//m["hz"])
                    highlights.append(dict(**info,event=event,timecode=tc(f),frame=f,step=t,score=bisect_right(times,t)-1))
            for idx,t in enumerate(times[1:],1):
                cue(f"リンゴ{idx}",t)
            if r["seed"] in (HERO,ALT) and r["model"]=="Z2-C":
                cue("M0/M2 初の分岐・退路介入",record(r["seed"],"M2")["intervene_step"])
                cue("同時点のM0が自己衝突",record(r["seed"],"M0")["steps"])
            cue(r["end_reason"],r["steps"])
    csvfile(DIRS[9]/"score-by-time.csv",series)
    highlights.sort(key=lambda x:(x["file"],x["frame"],x["side"]))
    csvfile(DIRS[9]/"event-timecodes.csv",highlights)
    return series


def graphs():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter
    scores,curves=metrics()
    series=timelines()
    colors=["#5ce6ac","#54c3ff","#ffb655","#df98ff","#e7f870"]
    mpl.rcParams.update({"font.family":"Meiryo","font.size":16,"svg.fonttype":"path",
        "figure.facecolor":"#060e1c","axes.facecolor":"#060e1c","axes.edgecolor":"#38516b",
        "xtick.color":"#b7c9de","ytick.color":"#b7c9de","axes.labelcolor":"#dcecf8",
        "text.color":"#f4faff","axes.spines.top":False,"axes.spines.right":False})
    def chart(title,hint,label):
        f,ax=plt.subplots(figsize=(16,9))
        f.subplots_adjust(left=.09,right=.96,bottom=.16,top=.78)
        f.text(.082,.89,title,size=29,weight="bold")
        f.text(.085,.82,hint,color="#9bb6cf",size=15)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#20334a")
        ax.set_ylabel(label,labelpad=15)
        return ax
    def export(k):
        for ext in ("png","svg"):
            plt.savefig(DIRS[8]/(k+"."+ext),dpi=160)
        plt.close()
    def bars(key,title,sub,labels,values,places):
        ax=chart(title,sub,"スコア")
        obj=ax.bar(labels,values,color=["#4599bd"]*(len(values)-1)+colors[:1],width=.66)
        ax.bar_label(obj,fmt="%."+str(places)+"f",padding=7,size=14)
        ax.set_ylim(0,max(values)*1.16)
        export(key)
    ref=[x for x in scores if x["split"]=="fixed" and x["mode"]=="M0"]
    for field,desc,places in [("mean_score","平均得点",2),("maximum","最高得点",0)]:
        bars("phase-"+field,"NN単独での"+desc,"固定100環境 ／ 方式により学習量と試行数が異なる",
             [x["method"] for x in ref],[x[field] for x in ref],places)
    ax=chart("学習が進むと、どこまで伸びる？","開発50環境の平均得点 ／ 10万遷移ごと","平均スコア")
    for m,c in zip(("DDQN","CNN","Base","AS1","AS2"),colors):
        g=[x for x in curves if x["method"]==m]
        ax.plot([x["transitions"]/10000 for x in g],[x["mean_score"] for x in g],lw=3,color=c,marker="o",label=m)
    ax.legend(frameon=False,ncol=5,loc="lower right")
    ax.set_xlabel("学習した手数（万手）")
    export("learning")
    z=[x for x in scores if x["method"]=="Z2" and x["split"]=="fixed"]
    bars("assistance","退路を守る補助の効果","Phase 13.2  Z2 ／ 固定100環境 × 5モデル ／ 平均得点",
         ["M0　NN単独","M1　即時衝突を回避","M2　退路も維持"],[x["mean_score"] for x in z],3)
    bars("bfs","同じ200環境での比較","Phase 13.2 ／ BFSは200局、Z2は5モデルの計1,000局",
         ["BFS　経路探索","Z2　NN単独"],[scores[-1]["mean_score"],next(x["mean_score"] for x in scores
              if x["method"]=="Z2" and x["split"]=="combined")],3)
    for k,file,title,hint in [
        ("clear","snake-clear-397-uncut.mp4","397点までの道のり","Z2-C ／ M2・退路維持補助あり ／ 毎秒60手"),
        ("best","snake-nn-best-134.mp4","NN単独で134点","Z2-C ／ M0・補助なし ／ 毎秒20手")]:
        ax=chart(title,hint,"スコア")
        g=[x for x in series if x["file"]==file]
        if not g:
            plt.close()
            continue
        x=[v["seconds"] for v in g]
        y=[v["score"] for v in g]
        ax.fill_between(x,y,alpha=.12,color=colors[0])
        ax.plot(x,y,color=colors[0],lw=3)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,i:f"{int(v)//60}:{int(v)%60:02}"))
        ax.set_xlim(0,x[-1]+5)
        ax.set_ylim(0,y[-1]*1.15)
        ax.annotate(str(y[-1]),(x[-1],y[-1]),xytext=(-8,12),textcoords="offset points",ha="right",color=colors[0],size=22)
        ax.set_xlabel("映像内の時刻（分・秒）")
        export(k+"-timeline")
