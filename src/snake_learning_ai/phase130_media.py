"""Synchronized playbacks and figures with both policy and diagnostic views."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import json
from .phase130_tasks import ROOT,PUBLIC,MARKS,SEEDS,TRIALS,rows,table,read,guarded
from .phase130_eval import run_games,model,path,bc
from .phase103 import replace_result
from .phase113 import save
from .phase121_train import simulate
ALL=("X0","X1")


def examples():
    candidates=defaultdict(dict)
    for g in rows("episodes"):
        if g["stage"]==5 and g["mode"]=="M0":
            key=g["split"],g["name"][-1],g["seed"]
            candidates[key][g["name"][:2]]=g["score"]
    picked={}
    def take(title,key,public):
        split,l,seed=key
        entry=picked.setdefault(key,dict(title=title,letter=l,split=split,seed=seed,public=public,**candidates[key]))
        if title not in entry["title"]:
            entry["title"]+=" · "+title
    for m in ALL:
        take(m+" 最高得点",max(candidates,key=lambda k:candidates[k][m]),True)
    for split in ("fixed","newA","newB"):
        order=sorted((k for k in candidates if k[0]==split),key=lambda k:candidates[k]["X1"]-candidates[k]["X0"])
        for label,key in (("改善",order[-1]),("悪化",order[0])):
            take(split+" "+label,key,split=="fixed")
    for l in SEEDS:
        take("高体長",max((k for k in candidates if k[1]==l),key=lambda k:sum(candidates[k].values())),False)
    return list(picked.values())


def tracks(p,spec):
    from .phase130_tasks import NEW
    clips=[dict(**e,tracks=[]) for e in spec]
    for j,name in enumerate(TRIALS):
        for t,i in enumerate(MARKS,1):
            batch=[e for e in clips if e["letter"]==name[-1]]
            for split,seeds in (("fixed",bc.FIXED),("newA",NEW[:100]),("newB",NEW[100:])):
                work=[e for e in batch if e["split"]==split]
                if not work:
                    continue
                f=ROOT/"clips"/f"{name}-{split}-{i}.json"
                if not f.exists():
                    picked=[e["seed"] for e in work]
                    rows0=run_games(model(name,i),seeds if path(name,i,split,"M0").exists() else picked,
                                "M0",p,f"再生素材 {name} 第{t}段階",picked)["rows"]
                    if path(name,i,split,"M0").exists():
                        assert [g["actions"] for g in rows0]==[g["actions"] for g in read(path(name,i,split,"M0"))["rows"]]
                    save(f,{str(r["seed"]):r for r in rows0 if r["seed"] in picked})
                for clip in work:
                    row=read(f)[str(clip["seed"])]
                    simulate(row)
                    assert len(row["probabilities"])==row["steps"]
                    if t==5:
                        assert clip[name[:2]]==row["food_eaten"]
                    clip["tracks"].append(dict(stage=t,method=name[:2],**{k:row[k] for k in
                        ("actions","apples","probabilities","losses","events","food_eaten","end_reason")}))
            p.update(evaluated=j*5+t)
    return clips


def spatial(p):
    import numpy as np
    from .phase130_panel import PANEL,PAIRS
    from .phase1210_probe import train
    from .phase123_data import inputs
    examples=[]
    for group in PAIRS:
        with np.load(PANEL/(group+".npz")) as file:
            y,b=file["y"],file["b"]
        data=train.append_boards(None,y,b)
        boards=list(inputs(y,b))
        for l in SEEDS:
            guarded(p)
            a,c=[bc.predict(model(m+"-"+l,17),data,256) for m in ALL]
            def good(pred):
                return (pred.argmax(1)==y["act"]).reshape(-1,2).all(1)
            for title,mask in (("改善",~good(a)&good(c)),("悪化",good(a)&~good(c)),("両方正解",good(a)&good(c)),("両方失敗",~good(a)&~good(c))):
                if not mask.any():
                    continue
                i=int(np.flatnonzero(mask)[0])*2
                examples.append(dict(group=group,title=title,letter=l,boards=boards[i:i+2],target=y["act"][i:i+2].tolist(),
                      actions=[v[i:i+2].argmax(1).tolist() for v in (a,c)]))
    return examples


def media(p):
    p.stage("replay",detail="代表例・遠方対照・反実仮想の再生照合",evaluated=0,total_evaluations=50)
    branches()
    spec=examples()
    table("examples",spec)
    scenes=spatial(p)
    clips=tracks(p,spec)
    template=Path(__file__).with_name("phase130.html").read_text(encoding="utf8")
    for folder in (PUBLIC,ROOT/"detail"):
        subset=[c for c in clips if folder!=PUBLIC or c["public"]]
        save(ROOT/("public.json" if folder==PUBLIC else "detail.json"),subset)
        state=dict(clips=subset,scenes=scenes,maps=read(ROOT/"maps-summary.json"))
        tmp=ROOT/"play.tmp"
        tmp.write_text(template.replace("__PANEL__",json.dumps(state,separators=(",",":"),ensure_ascii=False)),encoding="utf8")
        replace_result(tmp,folder/"viewer.html")


def branches():
    from pathlib import Path
    import json
    from collections import defaultdict
    from .phase1210_branch import original,shared_cases
    template = Path(__file__).with_name("phase128_branches.html").read_text(encoding="utf8")
    template = (template.replace("12.8","13.0").replace("固定環境 M0","独立診断 M0")
        .replace("最初の一手で、その後はどう変わるか","初手と後続方策を入れ替える")
        .replace("min(320px","min(255px")
        .replace("以降は同じ生徒が自律行動します","各列の後続モデルが2手目以降を選びます。確率は後続モデルの出力です")
        .replace("'+names[v.action]+(v.action===v.student?' ・生徒':'')","'+v.first+' → '+v.model.slice(0,2)+'　'+names[v.action]")
        .replace("　生徒 ","　X0 ").replace("　生徒の","　X0の"))
    chosen = {}
    for s,cases in (("L1",list(original())),("U2",list(shared_cases()))):
        ids = {row["seed"]:i//20 for i,(row,_) in enumerate(cases)}
        groups = defaultdict(list)
        for x in rows("branches_"+s):
            if x["group"]!="same":
                groups[x["method"],x["group"],x["letter"],x["seed"]].append(x)
        for m in ALL[1:]:
            for kind,title in (("drop_keep","退路を訂正"),("keep_drop","維持から喪失"),
                               ("keep_keep","別の維持行動"),("keep_unsafe","衝突に変更"),
                               ("unsafe_keep","即時衝突を回避")):
                found = [(k,v) for k,v in groups.items() if k[:2]==(m,kind)]
                if not found:
                    continue
                for j,(k,v) in enumerate(sorted(found,key=lambda t:t[1][1]["gain"]-t[1][0]["gain"])):
                    if j not in (0,len(found)-1) and j>=4:
                        continue
                    _,_,l,seed = k
                    chosen[s,m,l,seed] = (ids[seed],title,v,j in (0,len(found)-1) and kind in ("drop_keep","keep_drop"))
    both = []
    for (s,m,l,seed),(i,title,v,public) in chosen.items():
        group = []
        for method in ("X0",m):
            data = read(ROOT/"branches"/f"{s}-{method}-{l}-{i}.json")
            for first in ("X0",m):
                row = v[len(group)]
                assert row["arm"]==str(int(first==m))+str(int(method==m))
                item = next(x for x in data if x["seed"]==seed and x["action"]==row["action"])
                group.append(dict(**item,first=first))
        diff = v[1]["gain"]-v[0]["gain"]
        both.append((public,[f"{s} {m}-{l}",seed,f"{title}　初手差 {diff:+}点",group]))
    for folder in (PUBLIC,ROOT/"detail"):
        folder.mkdir(exist_ok=True,parents=True)
        data = [x for public,x in both if public or folder!=PUBLIC]
        assert data
        tmp = ROOT/"branches.tmp"
        tmp.write_text(template.replace("__DATA__",json.dumps(data,separators=(",",":"))),encoding="utf8")
        replace_result(tmp,folder/"branches.html")


def charts(p):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    p.stage("aggregation",detail="学習曲線・性能・経路・特徴量の比較図")
    plt.rcParams.update({"font.family":"Meiryo","font.size":10,"axes.spines.right":False,
                         "axes.spines.top":False,"axes.grid":True,"grid.alpha":.21})
    colors=["#146180","#c55424"]

    def draw(name,panels):
        fig,ax=plt.subplots(1,len(panels),figsize=(6*len(panels),4),layout="constrained",squeeze=False)
        for cell,(title,labels,unit,pair) in zip(ax[0],panels):
            cell.set_title(title,loc="left",fontweight="bold",pad=12)
            cell.set_ylabel(unit)
            for j,(m,v) in enumerate(zip(ALL,pair)):
                cell.plot(range(len(labels)),v,"o-",label=m+"   "+str(4+j*2)+"段",color=colors[j],markersize=4)
            cell.set_xticks(range(len(labels)),labels,rotation=30 if len(labels)>8 else 0)
            cell.legend(frameon=False)
        export(fig,name)

    def export(fig,name):
        f=ROOT/(name+".png")
        fig.savefig(f,dpi=150)
        plt.close(fig)
        replace_result(f,PUBLIC/f.name)

    learn=rows("learning")
    def metric(k):
        return [[mean(t[k] for t in learn if t["method"]==m and t["block"]==i) for i in range(1,18)] for m in ALL]
    ticks=["E"+str(i) for i in range(1,6)]+[a+str(i) for a in "KLUW" for i in range(1,4)]
    draw("learning",[("開発50局 × 5試行",ticks,"平均得点",metric("score")),
                     ("学習損失",ticks,"交差エントロピー",metric("loss"))])
    draw("compute",[("処理速度",ticks,"標本 / 秒",metric("speed")),
                    ("学習本体の累積所要時間",ticks,"分",np.cumsum(metric("seconds"),axis=1)/60)])
    bands=[t for t in rows("bands") if t["split"]=="combined"]
    def rates(k):
        return [[next((v[k] for v in bands if v["method"]==m and v["band"]==str(b)),None)
                for b in (3,30,40,50,60,70,80,90,100)] for m in ALL]
    axis=["3–29","30","40","50","60","70","80","90","100–119"]
    draw("routes",[("体長帯別の全方向衝突",axis,"件 / 千手",rates("trap1k")),
                   ("静的な退路喪失",axis,"件 / 千手",rates("per1k"))])
    def reach(k):
        return [[100*v[k] if v[k]!=None else None for v in rows("reach") if v["split"]=="combined" and
                 40<=v["band"]<=100 and v["method"]==m] for m in ALL]
    axis=list(range(40,101,10))
    draw("reach",[("新規統合 M0 ・ 体長到達率",axis,"全局の %",reach("rate")),
                  ("直前の体長帯からの到達率",axis,"到達局の %",reach("conditional"))])
    g=rows("episodes")
    draw("distribution",[("新規統合 M0 得点分布",list(range(0,141,10)),"局数（横軸は得点帯の下端）",
         [[sum(x["name"][:2]==m and x["split"].startswith("new") and n<=x["score"]<n+10 for x in g)
          for n in range(0,141,10)] for m in ALL]),
         ("対応する学習 seed",list(SEEDS),"新規統合 M0 平均得点",[[t[m] for t in rows("paired") if t["split"]=="combined"] for m in ALL])])
    controls=rows("controls")
    draw("spatial",[("人工対照 ・ 両盤面正解",["原型","壁際","内部"],"ペアの %",
               [[100*mean(v["both_rate"] for v in controls if v["source"]==s and v["method"]==m)
                 for s in ("original","wall","interior")] for m in ALL]),
         ("頭から5マス以上離れた位置への入力感度",["I","II","III","IV","V"],"空間4面の勾配割合 %",
          [[100*mean(v["remote"] for v in rows("remote") if v["block"]==i and v["name"][:2]==m)
            for i in MARKS] for m in ALL])])
    fig,a=plt.subplots(2,3,figsize=(11,6),layout="constrained")
    for j,(title,kind) in enumerate([("接続可能マス","cells"),("最終畳み込み後の活性 RMS","feature"),("最大 logit 入力勾配の絶対値割合","grad")]):
        images=[]
        for i,m in enumerate(ALL):
            if kind=="cells":
                images.append(np.array([r["accessible"] for r in rows("cells") if r["depth"]==4+2*i]).reshape(5,5))
            else:
                images.append(np.mean([r[kind] for r in read(ROOT/"maps-summary.json") if r["block"]==17 and r["name"][:2]==m],axis=0))
        for i,m in enumerate(ALL):
            ax=a[i,j]
            ax.grid(False)
            panel=ax.imshow(images[i],vmin=0,vmax=np.max(images),cmap="magma")
            ax.set_title(m+"   "+title)
            ax.set_axis_off()
        fig.colorbar(panel,ax=a[:,j],shrink=.75)
    export(fig,"maps")
    fig,a=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,key,title in zip(a,["alive100","gain"],["100手生存率","追加得点"]):
        for i,src in enumerate(("L1","U2")):
            data=[v for v in rows("counterfactual") if v["source"]==src and v["group"]=="all"]
            ax.bar(np.arange(4)+.36*i,[v[key] for v in data],.34,color=colors[i],label=src)
        ax.set_title(title+"   初手 → 後続")
        ax.set_xticks(np.arange(4)+.18,["4→4","4→6","6→4","6→6"])
        ax.legend()
    export(fig,"branches")
