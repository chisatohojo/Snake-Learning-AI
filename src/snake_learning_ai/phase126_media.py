"""Phase 12.6 charts and synchronized comparisons on matching environment seeds."""
from statistics import mean
from .phase90_media import viewer
from .phase107_plots import axes,label
from .phase113 import folder
from .phase120_media import track as simple
from .phase121_media import bars,COLORS
from .phase121_label import replay,masks
from .phase122_events import scan
from .phase124_media import track,fields
from .phase126_run import (old,ROOT,PUBLIC,ALL,bc,ev,train,LABELS,read,model,path,rows,table,
                           save,replace_result,guarded,Policy,roll)


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=155)
    replace_result(tmp,PUBLIC/tmp.name)


def plots():
    summary = rows("results")
    def outcome(m,mode="M0",split="fixed"):
        return next(x for x in summary if (x["method"],x["split"],x["mode"])==(m,split,mode))
    fig,a,b = axes("Phase 12.6    |    5 学習 seed 平均・最終モデル")
    bars(a,["Fixed","New"],{m:[outcome(m,split=s)["score"] for s in ("fixed","new")] for m in ALL},
         "M0　自律プレイの平均得点")
    bars(b,["M1","M2"],{m:[outcome(m,k)["score"] for k in ("M1","M2")] for m in ALL},
         "固定環境　即時回避 / 退路維持補助")
    figure(fig,"scores")
    fig,a,b = axes("第3ラウンド    |    5試行の実投入率と固定環境の得点")
    d = [x for x in rows("draws") if x["round"]==3]
    bars(a,["All J2","Latest J2"],{m:[100*mean(x[k] for x in d if x["name"].startswith(m))
        for k in ("new_fraction","latest_fraction")] for m in ALL},"学習バッチに占める割合（%）")
    for c,l in zip((*COLORS,"#9467bd"),LABELS):
        b.plot(ALL,[next(x["score"] for x in rows("trials") if x["name"]==m+"-"+l and
                  x["mode"]=="M0" and x["split"]=="fixed") for m in ALL],"o-",color=c,label=l)
    b.legend(ncol=5,frameon=False)
    b.margins(y=.25)
    label(b,"固定 M0 得点　対応する学習 seed ごとの比較")
    figure(fig,"mix")
    fig,a,b = axes("追加学習の推移    |    同じラウンドを比較")
    for ax,title,series,field in [(a,"開発 M0 平均得点",rows("development"),"score"),
                                  (b,"学習交差エントロピー",rows("learning"),"loss")]:
        previous = old.rows("development" if field=="score" else "learning")
        series.extend(dict(x,name="L0-"+x["name"][-1]) for x in previous if x["name"].startswith("J2"))
        for method,color in zip(ALL,COLORS):
            ax.plot([1,2,3],[mean(x[field] for x in series if x["round"]==r and x["name"].startswith(method))
                              for r in (1,2,3)],"o-",color=color,label=method)
        ax.set_xticks([1,2,3],["R1","R2","R3"])
        ax.legend(frameon=False)
        label(ax,title)
    figure(fig,"curve")
    fig,a,b = axes("固定 M0　体長帯ごとの危険    |    分母は各帯の全行動")
    data = rows("bands")
    for ax,metric,title in [(a,"avoid1k","即時回避可能な衝突 / 1,000手"),(b,"trap1k","全方向衝突 / 1,000手")]:
        bars(ax,["3–29","30–39","40–59","60–79","80+"],
             {m:[x[metric] for x in data if x["method"]==m and x["split"]=="fixed" and x["mode"]=="M0"] for m in ALL},title)
    figure(fig,"collision")
    fig,a,b = axes("K2 独立診断    |    学習入力と一致した盤面を除外")
    data = rows("diagnosis")
    for ax,metric,title in [(a,"accuracy","教師行動との一致（%）"),(b,"retention","退路維持可能な行動の選択率（%）")]:
        bars(ax,["Mixed","First loss","Repeat","Wall"],
            {m:[100*mean(x[metric] for x in data if x["name"].startswith(m) and x["round"]==3
             and x["source"]=="K2" and x["axis"].startswith("heldout_") and x["band"]==k)
             for k in ("mixed_safe","first_loss","repeat_loss","wall")] for m in ALL},title)
    figure(fig,"behavior")


def examples():
    choices = []
    for l in LABELS:
        games = {m:read(path("fixed",m+"-"+l,"M0"))["rows"] for m in ALL}
        for i,seed in enumerate(bc.FIXED):
            scores = [games[m][i]["food_eaten"] for m in ALL]
            choices.append(dict(trial=l,seed=seed,scores=scores,change=scores[-1]-scores[0],wall=any(games[m][i]["end_reason"]=="wall_collision" for m in ALL)))
    result = {}
    def take(x,title,public=True):
        idx = x["trial"],x["seed"]
        if idx in result:
            result[idx]["example"] += "・"+title
        else:
            result[idx] = dict(**x,example=title,public=public)
    take(max(choices,key=lambda x:x["change"]),"L3 対 L0 改善")
    take(min(choices,key=lambda x:x["change"]),"L3 対 L0 低下")
    take(max(choices,key=lambda x:max(x["scores"])),"固定 M0 最高点")
    walls = [x for x in choices if x["wall"]]
    if walls:
        take(max(walls,key=lambda x:max(x["scores"])-min(x["scores"])),"壁衝突")
    for l in LABELS:
        clears = set()
        for m in ALL:
            clears.update(r["seed"] for r in read(path("fixed",m+"-"+l,"M2"))["rows"] if r["won"])
        if clears:
            take(next(x for x in choices if x["trial"]==l and x["seed"] in clears),"M2 制覇",not any("制覇" in y["example"] for y in result.values()))
        if not any(x["trial"]==l for x in result.values()):
            take(max((x for x in choices if x["trial"]==l),key=lambda x:x["scores"][-1]),"L3 代表",False)
    return list(result.values())


def attach(t,row):
    events,_ = scan(row,focus_only=True)
    t["recoveries"] = [x["recovery"] for x in events if x["recovery"]]
    t["losses"] = [x["step"] for x in events]
    t["paths"] = "".join(str(masks(b,d,f,free)[1]) for _,b,d,f,_,free,_ in replay(row))
    if t["key"]!="B2":
        assert len(t["probabilities"])==row["steps"]
    return t


def media(p):
    p.stage("replay",detail="同一seedの教師と生徒を照合",evaluated=0,total_evaluations=195)
    plots()
    selected = examples()
    table("examples",selected)
    count = 0
    rf = [fields("K2")]*6
    with viewer(ROOT/"render") as public,viewer(ROOT/"detail") as local:
        for l in LABELS:
            specs = [x for x in selected if x["trial"]==l]
            seeds = [x["seed"] for x in specs]
            clips = [dict(condition="AS pair",imitation=True,dagger=True,recovery=True,rf=rf,tutor=True,mixture=True,
                         forage=True,factorial=True,dynamic=True,cross=True,interventions=True,routes=True,
                         trial=l,seed=x["seed"],transition=0,frames=[],score=max(x["scores"]),
                         example=f"{l}　{x['example']}（R3 M0差 {x['change']:+}）") for x in specs]
            for m in ("K2",*ALL):
                name = m+"-"+l
                for r in ((0,) if m=="K2" else (1,2,3)):
                    net = model(name,r)
                    for mode in ev.MODES:
                        guarded(p,0)
                        tag = f"{name} R{r} {mode} 教師と比較"
                        p.update(detail=tag)
                        if r in (1,2):
                            out = ROOT/"clips"/f"{name}-{mode}-{r}.json"
                            if not out.exists():
                                save(out,roll(Policy(net),seeds,mode,p,tag,capture=seeds))
                            episodes = read(out)["rows"]
                            for c,row in zip(clips,episodes,strict=True):
                                assert c["seed"]==row["seed"]
                                train.simulate(row)
                                t = dict(key=m,stage=r,mode=mode,steps=row["steps"],score=row["food_eaten"],
                                         end=row["end_reason"],actions=row["actions"],apples=row["apples"],
                                         logs=[],probabilities=row["probabilities"],first=None)
                                c["frames"].append(attach(t,row))
                        else:
                            episodes = read(path("fixed",name,mode))["rows"]
                            for c in clips:
                                row = episodes[c["seed"]-bc.FIXED.start]
                                t = track(net,episodes,c["seed"],m,8,mode)
                                t["stage"] = r
                                c["frames"].append(attach(t,row))
                        count += 1
                        p.update(evaluated=count)
            for c,spec in zip(clips,specs,strict=True):
                teacher = read(folder("fixed","B2",c["seed"]))
                c["frames"].append(attach(simple(teacher,"B2","教師 B2"),teacher))
                c["steps"] = max(v["steps"] for v in c["frames"])
                local(c)
                if spec["public"]:
                    public(c)
    for f in ("clips.csv","viewer.html"):
        replace_result(ROOT/"render"/f,PUBLIC/f)
    p.wait("分析・リプレイ生成完了","テスト・報告・資産照合・Git反映へ")
