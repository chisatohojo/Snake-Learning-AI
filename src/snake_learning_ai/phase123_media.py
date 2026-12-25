"""Matched, simultaneous M0 traces and receptive-field overlays."""
from statistics import mean
import numpy as np
from matplotlib.figure import Figure

from .phase107_plots import axes,label,FONT
from .phase90_media import viewer
from .phase120_media import track
from .phase121_media import bars,COLORS
from .phase122_events import scan
from .phase123_run import (ROOT,PUBLIC,LABELS,METHODS,read,model,path,roll,Policy,
                           bc,train,replace_result,table,support)


def rows(key):
    return read(PUBLIC/(key+".json"))


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=150)
    replace_result(tmp,PUBLIC/tmp.name)


def plots():
    result = rows("results")
    def get(m,mode="M0",split="fixed",stage=2):
        return next(v for v in result if (v["method"],v["mode"],v["split"],v["stage"])==(m,mode,split,stage))
    fig,a,b = axes("Phase 12.3    |    M0 自律プレイと参考条件の平均得点")
    bars(a,["I  fixed","II  fixed","II  new"],{m:[get(m,stage=1)["score"],get(m)["score"],
         get(m,split="new")["score"]] for m in METHODS},"M0   マスクなし")
    bars(b,["M1","M2"],{m:[get(m,k)["score"] for k in ("M1","M2")] for m in METHODS},
         "固定環境   即時回避 / 退路維持補助")
    figure(fig,"scores")

    curve = rows("development")
    losses = rows("learning")
    fig,a,b = axes("学習の推移    |    各方式 5 試行平均")
    for ax,title,series,field in [(a,"開発 M0 平均得点",curve,"score"),(b,"学習中の交差エントロピー",losses,"loss")]:
        for method,color in zip(METHODS,COLORS):
            ax.plot(range(8),[mean(x[field] for x in series if x["block"]==k and x["name"].startswith(method))
                              for k in range(1,9)],"o-",color=color,label=method)
        ax.axvline(4.5,ls="--",color="#888888")
        ax.set_xticks(range(8),["E1","E2","E3","E4","E5","R1","R2","R3"])
        ax.legend(frameon=False)
        label(ax,title)
    figure(fig,"curve")

    diag = rows("diagnostic")
    strata = rows("bands")
    fig,a,b = axes("固定 M0 退路喪失と独立 D2 診断    |    第 2 段階")
    for m,c in zip(METHODS,COLORS):
        d = [r for r in strata if r["method"]==m and r["stage"]==2 and r["mode"]=="M0"
             and r["split"]=="fixed" and r["band"]<80 and r["opportunities"]]
        a.plot([r["band"] for r in d],[r["opportunity_loss"]*100 for r in d],"o-",label=m,color=c)
    a.legend(frameon=False)
    a.set_xlabel("Length band (lower edge)")
    label(a,"選択機会中の退路喪失率（%）")
    def rate(m,k):
        return 100*mean(x[k] for x in diag if x["source"]=="D2" and x["band"]=="avoidable_loss"
                        and x["name"].startswith(m) and x["stage"]==2)
    bars(b,["B2 agreement","Tail path"],{m:[rate(m,k) for k in ("accuracy","retention")]
                                         for m in METHODS},"回避可能な喪失 514 盤面（%）")
    figure(fig,"retreat")

    fig = Figure(figsize=(11,10),layout="constrained")
    fig.suptitle("理論上の接続と入力勾配    |    第 2 段階・独立 D2 診断 256 盤面",fontproperties=FONT,fontsize=16)
    panels = fig.subplots(3,3)
    grad = rows("gradients")
    for i,m in enumerate(METHODS):
        layers,fields,matrices = support(m)
        n = matrices[-1][2]
        img = np.outer(n,n)
        ax = panels[0,i]
        ax.set_title(f"{m}   {layers[3]['rf']} × {layers[3]['rf']}   /   {layers[3]['mean_cells']:.2f} cells")
        ax.imshow(img,cmap="Blues",vmin=0,vmax=81)
        for j,output in enumerate(("conv4","margin"),1):
            x = np.mean([v["values"] for v in grad if v["stage"]==2 and v["name"].startswith(m)
                         and v["output"]==output],axis=0)
            panels[j,i].imshow(x,cmap="magma",vmin=0,vmax=.01)
        for ax in panels[:,i]:
            ax.set_xticks([]); ax.set_yticks([])
    for ax,title in zip(panels[:,0],("Conv4 center / path count","Conv4 center / gradient","Logit margin / gradient")):
        ax.set_ylabel(title)
    figure(fig,"fields")


def examples():
    records = []
    for l in LABELS:
        scores = np.array([[r["food_eaten"] for r in read(path(8,"fixed",m+"-"+l,"M0"))["rows"]]
                            for m in METHODS])
        changes = scores[1:]-scores[0]
        for title,values,func in (("改善",changes,np.argmax),("悪化",changes,np.argmin),("最高得点",scores,np.argmax)):
            i,j = np.unravel_index(func(values),values.shape)
            item = int(values[i,j])
            if (title=="改善" and item<=0) or (title=="悪化" and item>=0):
                continue
            records.append(dict(trial=l,seed=bc.FIXED[int(j)],example=title,value=item,
                                subject=METHODS[i+int(title!="最高得点")],scores=scores[:,j].tolist()))
    for x in records:
        choose = min if x["example"]=="悪化" else max
        x["public"] = x is choose((y for y in records if y["example"]==x["example"]),key=lambda y:y["value"])
    return records


def media(p):
    p.stage("replay",detail="受容野比較・グラフとリプレイ",evaluated=0,total_evaluations=30)
    plots()
    chosen = examples()
    table("examples",chosen)
    fields = [[{k:r[k] for k in ("x","y","x0","y0","x1","y1","cells","gaps")} for r in support(m)[1]]
              for m in METHODS]
    count = 0
    with viewer(ROOT/"render") as public, viewer(ROOT/"detail") as local:
        for l in LABELS:
            selectors = [x for x in chosen if x["trial"]==l]
            seeds = sorted({t["seed"] for t in selectors})
            clips = [dict(condition="AS pair",imitation=True,dagger=True,recovery=True,rf=fields,
                         forage=True,factorial=True,dynamic=True,cross=True,interventions=True,routes=True,
                         trial=l,seed=t["seed"],transition=0,frames=[],score=max(t["scores"]),
                         example=f"{l}　{t['subject']} {t['example']}（{t['value']:+}点）") for t in selectors]
            for block in (5,8):
                for m in METHODS:
                    name = m+"-"+l
                    agent = Policy(model(name,block))
                    stored = read(path(block,"fixed",name,"M0"))["rows"]
                    def capture(subset):
                        rr = roll(agent,subset,"M0",p,f"{name} M0 代表例",capture=seeds)
                        return {r["seed"]:r for r in rr["rows"] if r["seed"] in seeds}
                    items = capture(seeds)
                    if any(items[s]["actions"]!=stored[s-bc.FIXED.start]["actions"] for s in seeds):
                        items = capture(bc.FIXED)
                    for clip in clips:
                        s = clip["seed"]
                        row = items[s]
                        assert row["actions"]==stored[s-bc.FIXED.start]["actions"]
                        train.simulate(row)
                        assert len(row["probabilities"])==row["steps"]
                        assert np.allclose(np.sum(row["probabilities"],axis=1),1,atol=2e-6)
                        tr = track(row,m,m)
                        events = scan(row,focus_only=True)[0]
                        tr.update(stage=1 if block==5 else 2,losses=row["losses"],
                                  recoveries=[e["recovery"] for e in events if e["recovery"]])
                        clip["frames"].append(tr)
                    count += 1
                    p.update(evaluated=count)
            for c,t in zip(clips,selectors,strict=True):
                c["steps"] = max(v["steps"] for v in c["frames"])
                local(c)
                if t["public"]:
                    public(c)
    for f in ("clips.csv","viewer.html"):
        replace_result(ROOT/"render"/f,PUBLIC/f)
    p.wait("分析とリプレイ生成完了","保全・テスト・報告書・Git照合へ")
