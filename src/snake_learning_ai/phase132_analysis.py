"""Episode-weighted rates and paired inference with five independent model seeds."""
from collections import Counter,defaultdict
from statistics import stdev
from time import perf_counter
import numpy as np
from .phase132 import guarded
from .phase132_data import ROOT,PUBLIC,ALL,SEEDS,table,rows,read,save
from .phase130_events import count_decisions,BANDS

EFFECTS={
    "Z3-Z0":[0,0,-1,0,0,1],
    "Z1-Z0":[0,0,-1,1,0,0],
    "Z2-Z0":[0,0,-1,0,1,0],
    "Z0-Y0":[0,-1,1,0,0,0],
    "Z3-Y0":[0,-1,0,0,0,1],
    "Z3-X0":[-1,0,0,0,0,1],
}


def collect(p):
    from .phase132_eval import path,jobs
    hist=[]
    for l in SEEDS:
        logs=[]
        for name in [m+"-"+l for m in ALL[3:]]:
            from .phase132_train import load
            x=load(name)
            assert x["n"]==12288 and read(ROOT/name/"exact.json")["exact"]
            hist.extend(x["history"])
            logs.append(x["initial"])
            for r,k in enumerate(read(ROOT/"design.json")["draw_hashes"][l],1):
                block=[a for a in x["history"] if a["round"]==r]
                assert sum(v["count"] for v in block)==4096 and all(v["draws"]==k for v in block)
        assert len(set(logs))==1
    table("learning",hist)
    games=[]
    bins=defaultdict(Counter)
    p.stage("aggregation",detail="体長別退路喪失と衝突",evaluated=0,total_evaluations=15000)
    start=perf_counter()
    for name,s,m in jobs():
        target=path(name,s,m)
        records=read(target)["rows"]
        for pos in range(0,len(records),5):
            guarded(p)
            f=ROOT/"analysis"/target.stem/f"{pos}.json"
            batch=records[pos:pos+5]
            if not f.exists():
                from .phase132_data import OLD
                old=OLD/"analysis"/target.stem.replace("Z0-","Y3-")/f.name
                if s=="fixed" and name[:2] in ALL[:3]:
                    assert batch==read(OLD/"games"/target.name.replace("Z0-","Y3-"))["rows"][pos:pos+5]
                    save(f,read(old))
                else:
                    save(f,[count_decisions(row) for row in batch])
            for row,(events,bands,period) in zip(batch,read(f),strict=True):
                assert row["losses"]==[x["step"] for x in events]
                games.append(dict(name=name,split=s,mode=m,seed=row["seed"],score=row["food_eaten"],
                    steps=row["steps"],life=row["survival_steps"],period=period,losses=len(events),reason=row["end_reason"]))
                for b,(steps,a,r) in zip(BANDS,row["assists"],strict=True):
                    if steps:
                        v=bands[str(b)]
                        assert steps==v["steps"]
                        bins[name,s,m,b].update(v)
                        bins[name,s,m,b].update(mask1=a,mask2=r)
            speed=len(games)/(perf_counter()-start)
            p.update(detail=f"{name} {s} {m} 退路と衝突",evaluated=len(games),speed=speed,remaining_s=(15000-len(games))/speed)
    assert len(games)==15000
    table("episodes",games)
    return games,bins


def adjusted(pool):
    for minimum in (3,50,70):
        support=[b for b in BANDS if b>=minimum and all((x,b) in pool for x in ALL)]
        counts=[sum(pool[x,b]["steps"] for x in ALL) for b in support]
        for x in ALL:
            record=dict(method=x,minimum=minimum,steps=sum(counts),support=" ".join(map(str,support)))
            for k in ("loss","first","repeat","recovered","trapped","avoidable","collisions","wall","meals","loops"):
                record[k]=float(np.average([1000*pool[x,b][k]/pool[x,b]["steps"] for b in support],weights=counts))
            yield record


def summary(p):
    from .phase130_analysis import rates,results,crossed,reference
    games,bins=collect(p)
    trials,out,bands,comparison,standard=[],[],[],[],[]
    for split,m in [("combined","M0"),("newA","M0"),("newB","M0"),("fixed","M0"),("fixed","M1"),("fixed","M2")]:
        p.update(detail=split+" "+m+" 対応bootstrap")
        parts=("newA","newB") if split=="combined" else (split,)
        pool={}
        scores=[]
        tag=dict(split=split,mode=m)
        for method in ALL:
            group=[g for g in games if g["split"] in parts and g["mode"]==m and g["name"][:2]==method]
            scores.append([g["score"] for g in sorted(group,key=lambda x:(x["name"],x["seed"]))])
            means=[]
            for letter in [*SEEDS,None]:
                name=method+"-"+letter if letter else method
                subset=[g for g in group if g["name"].startswith(name)]
                cut=defaultdict(Counter)
                for (n,s,k,b),v in bins.items():
                    if n.startswith(name) and s in parts and k==m:
                        cut[b].update(v)
                rec=results(subset,sum(cut.values(),Counter()))
                for b,v in sorted(cut.items()):
                    info=rates(v)
                    bands.append(dict(**tag,name=name,band=b,**info))
                    if not letter:
                        pool[method,b]=info
                for key,predicate in (("early",lambda b:b<50),("late",lambda b:b==70),("upper",lambda b:b>=70)):
                    v=sum([v for b,v in cut.items() if predicate(b)],Counter())
                    for metric in ("steps","trapped","trap1k","avoidable","avoid1k","per1k","repeat1k"):
                        rec[key+"_"+metric]=rates(v)[metric] if v else None
                rec["gain"]=0 if m=="M0" else rec["score"]-next(t["score"] for t in trials+out
                    if t["split"]==split and t["mode"]=="M0" and t["name"]==name)
                if letter:
                    means.append(rec["score"])
                    trials.append(dict(**tag,name=name,**rec))
                else:
                    out.append(dict(**tag,name=name,sd=stdev(means),**rec))
                    print(split,m,name,rec["score"],flush=True)
        standard.extend(dict(**tag,**r) for r in adjusted(pool))
        for effect,coef in EFFECTS.items():
            guarded(p)
            for metric in ("score","life","gain","reach_80","cond_80","cond_90","cond_100","upper_trap1k","recovery_rate","early_avoid1k","late_trap1k","per1k","repeat1k","trap1k","avoid1k","assist1k"):
                v=[]
                for l in SEEDS:
                    values=[next(x[metric] for x in trials if x["split"]==split and x["mode"]==m and x["name"]==method+"-"+l) for method in ALL]
                    v.append(None if None in values else float(np.dot(coef,values)))
                rec=dict(**tag,effect=effect,metric=metric,**dict(zip(SEEDS,v)),**reference(v))
                if metric=="score":
                    delta=np.dot(coef,scores).reshape(5,-1)
                    np.testing.assert_allclose(delta.mean(1),v,atol=1e-10)
                    z=crossed(delta)
                    rec.update(two_lo=z["lower"],two_hi=z["upper"])
                comparison.append(rec)
        if split=="combined":
            bfs=sorted(rows("bfs"),key=lambda x:x["seed"])
            assert len(bfs)==200 and len(set(x["seed"] for x in bfs))==200
            comparison_bfs=[]
            baseline=np.asarray([x["score"] for x in bfs])
            for name,values in zip(ALL,scores,strict=True):
                pair=np.asarray(values).reshape(5,-1)-baseline
                v=pair.mean(1).tolist()
                ci=crossed(pair)
                comparison_bfs.append(dict(method=name,bfs=float(baseline.mean()),**dict(zip(SEEDS,v)),
                    **reference(v),two_lo=ci["lower"],two_hi=ci["upper"],
                    better_env=int((pair.mean(0)>0).sum()),n=len(baseline)))
            table("bfs_comparison",comparison_bfs)
    for k,data in dict(results=out,trials=trials,bands=bands,standardized=standard,effects=comparison).items():
        table(k,data)


def viewer(p):
    import json
    from pathlib import Path
    p.stage("replay",detail="公開版とローカル詳細版の作成")
    template=Path(__file__).with_name("phase132.html").read_text(encoding="utf8")
    items=read(ROOT/"clips.json")
    for root,data in ((PUBLIC,[c for c in items if c["public"]]),(ROOT/"detail",items)):
        root.mkdir(exist_ok=True)
        for c in data:
            assert set(c["tracks"])==set(ALL)
            for m,x in c["tracks"].items():
                assert len(x["pred"])==len(x["labels"])==len(x["actions"])
                assert all(len(row)==(3 if m=="X0" else 9) for row in x["pred"])
        out=root/"viewer.html"
        tmp=out.with_suffix(".tmp")
        tmp.write_text(template.replace("__PANEL__",json.dumps(data,ensure_ascii=False,separators=(",",":"))),encoding="utf8")
        tmp.replace(out)
        print(len(data),out.stat().st_size)


def charts(p):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    p.stage("aggregation",detail="学習・衝突・介入・校正の比較図")
    plt.rcParams.update({"font.family":"Meiryo","font.size":10,"axes.spines.right":False,
                          "axes.spines.top":False,"axes.grid":True,"grid.alpha":.2})
    colors=dict(zip(ALL,["#495d70","#a67324","#178870","#5f55ab","#2d72ab","#cb4e3c"]))

    def plot(key,title,panels):
        fig,axes=plt.subplots(1,len(panels),figsize=(6*len(panels),4.5),layout="constrained",squeeze=False)
        fig.suptitle(title,fontsize=14,fontweight="bold")
        for ax,(label,xlab,ylab,func) in zip(axes[0],panels):
            ax.set_title(label,loc="left")
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            func(ax)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(ncol=2,fontsize=8)
        fig.savefig(PUBLIC/(key+".png"),dpi=145)
        plt.close(fig)
    data=rows("results")
    main=[r for r in data if r["split"]=="combined"]
    def bars(k):
        def draw(ax):
            vals=[d[k] for d in main]
            b=ax.bar(ALL,vals,color=list(colors.values()))
            ax.bar_label(b,fmt="%.3f",padding=2)
            ax.set_ylim(0,max(vals)*1.2)
        return draw
    plot("performance","新規200環境 · 自律プレイ M0",[
        ("平均得点","方式","点",bars("score")),("体長70→80 到達率","方式","割合",bars("cond_80"))])
    plot("risk","新規200環境 · 各体長帯での衝突",[
        ("体長50未満で即時回避可能","方式","件 / 1,000手",bars("early_avoid1k")),
        ("体長70〜79で全方向衝突","方式","件 / 1,000手",bars("late_trap1k"))])
    hist=rows("learning")
    def learning(k):
        def draw(ax):
            for m in ALL[3:]:
                levels=[]
                for i in range(1024,12289,1024):
                    chunk=[r for r in hist if r["name"][:2]==m and i-1024<r["n"]<=i]
                    levels.append(np.average([r[k] for r in chunk],weights=[r["count"] for r in chunk]))
                ax.plot(np.arange(1,13)*1024,levels,color=colors[m],label=m)
        return draw
    plot("training","5学習seed平均 · 1,024更新ごとの訓練値",[
        ("行動模倣","追加更新","交差エントロピー",learning("ce")),
        ("勾配","追加更新","クリップ前ノルム",learning("grad"))])
    episodes=rows("episodes")
    def distribution(ax):
        for m in ALL:
            vals=sorted(x["score"] for x in episodes if x["name"][:2]==m and x["split"]!="fixed")
            ax.step(vals,np.arange(1,len(vals)+1)/len(vals),color=colors[m],label=m)
    def reach(ax):
        x=[50,60,70,80,90,100,120,150]
        for m,d in zip(ALL,main):
            ax.plot(x,[d[f"reach_{v}"] for v in x],"o-",color=colors[m],label=m)
    plot("distribution","新規200環境 · M0各1,000局",[
        ("得点分布","得点","累積割合",distribution),("体長別到達率","体長","割合",reach)])
    cal=rows("calibration")
    def curve(k):
        def draw(ax):
            ax.plot([0,1],[0,1],"--",color="gray")
            for m in ALL[2:]:
                points=[]
                for i in range(10):
                    chunk=[v for v in cal if v["bin"]==i and v["name"][:2]==m and v["sample"]=="old" and v["part"]=="escape_mix" and v["target"]==k and v["n"]]
                    n=sum(v["n"] for v in chunk)
                    if n:
                        points.append((sum(v["n"]*v["prediction"] for v in chunk)/n,sum(v["positive"] for v in chunk)/n))
                ax.plot(*zip(*points),"o-",color=colors[m],label=m)
        return draw
    plot("calibration","退路混在盤面 · 3行動合算",[
        ("退路喪失","予測確率","実測割合",curve("loss")),
        ("静的退路（即時安全手のみ）","予測確率","実測割合",curve("keep"))])

    diag=rows("decisions")
    aux=rows("auxiliary")
    def metric_plot(kind):
        def draw(ax):
            names=ALL[2:]
            values=[]
            for m in names:
                if kind=="forward":
                    g=[v for v in aux if v["sample"]=="old" and v["part"]=="escape_mix" and v["action"]==0 and v["target"]=="loss" and v["name"].startswith(m)]
                    values.append(sum(v["tp"] for v in g)/sum(v["tp"]+v["fn"] for v in g))
                else:
                    g=[v for v in diag if v["sample"]=="old" and v["part"]=="lr" and v["name"].startswith(m)]
                    values.append(sum(v["rank"] for v in g)/len(g))
            ax.bar_label(ax.bar(names,values,color=[colors[m] for m in names]),fmt="%.4f")
            ax.set_ylim(0,1.03)
        return draw
    plot("heads","旧診断群の退路混在盤面",[
        ("直進の喪失検出率","方式","割合",metric_plot("forward")),
        ("左右のみ安全な盤面の順位正解率","方式","割合",metric_plot("lr"))])
