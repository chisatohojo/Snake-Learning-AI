"""Phase 12.10 charts and synchronized comparisons on matching environment seeds."""
from statistics import mean
from time import perf_counter
from .phase103 import replace_result
from .phase128_media import attach
from .phase90_media import viewer
from .phase107_plots import axes,label
from .phase113 import folder
from .phase120_media import track as simple
from .phase121_media import bars,COLORS
from .phase121_label import replay,masks
from .phase124_media import track,fields
from .phase1210_run import (ROOT,PUBLIC,ALL,bc,ev,train,LABELS,read,model,path,rows,table,
                           save,guarded,Policy,roll)


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=155)
    replace_result(tmp,PUBLIC/tmp.name)


def plots():
    summary = rows("results")
    def outcome(m,mode="M0",split="fixed"):
        return next(x for x in summary if (x["method"],x["split"],x["mode"])==(m,split,mode))
    fig,a,b = axes("Phase 12.10    |    5 学習 seed 平均・最終モデル")
    bars(a,["Fixed","New"],{m:[outcome(m,split=s)["score"] for s in ("fixed","combined")] for m in ALL},
         "M0　自律プレイの平均得点")
    bars(b,["M1","M2"],{m:[outcome(m,k)["score"] for k in ("M1","M2")] for m in ALL},
         "固定環境　即時回避 / 退路維持補助")
    figure(fig,"scores")
    fig,a,b = axes("累積収集    |    同じ学習seed内で既存教師と照合")
    d = rows("novelty")
    bars(a,["R1","R2","R3"],{m:[sum(x["novel"] for x in d if x["method"]==m and
         x["round"]==r and x["band"]>=60) for r in (1,2,3)] for m in ALL[2:]},"体長60以上の初出入力数")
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
        for method,color in zip(ALL[1:],COLORS[1:]):
            ax.plot([1,2,3],[mean(x[field] for x in series if x["round"]==r and x["name"].startswith(method))
                              for r in (1,2,3)],"o-",color=color,label=method)
        ax.set_xticks([1,2,3],["R1","R2","R3"])
        ax.legend(frameon=False)
        label(ax,title)
    figure(fig,"curve")
    fig,a,b = axes("固定 M0　体長帯ごとの危険    |    分母は各帯の全行動")
    data = rows("bands")
    for ax,metric,title in [(a,"avoid1k","即時回避可能な衝突 / 1,000手"),(b,"trap1k","全方向衝突 / 1,000手")]:
        bars(ax,["3–29","30s","40s","50s","60s","70s","80–99","100–119","120+"],
             {m:[next((x[metric] for x in data if x["method"]==m and x["split"]=="fixed" and
                    x["mode"]=="M0" and x["band"]==k),float("nan")) for k in (3,30,40,50,60,70,80,100,120)]
              for m in ALL},title)
        ax.tick_params(axis="x",labelrotation=32)
    figure(fig,"collision")
    fig,a,b = axes("固定 M0    |    到達率と退路喪失")
    for m,c in zip(ALL,COLORS):
        for ax,key,source in ((a,"rate",rows("reach")),(b,"repeat1k",data)):
            group = [x for x in source if x["split"]=="fixed" and x["method"]==m and
                     x["mode"]=="M0" and x["band"]<=120]
            ax.plot([x["band"] for x in group],[x[key]*(100 if ax==a else 1) for x in group],"o-",label=m,color=c)
            ax.legend(frameon=False)
    label(a,"体長別到達率（%）")
    label(b,"各体長帯の再喪失 / 1,000手")
    figure(fig,"reach")
    fig,a,b = axes("自律プレイ M0    |    得点分布（固定500局・新規統合1,000局）")
    games = read(ROOT/"episodes.json")
    for ax,split in ((a,"fixed"),(b,"combined")):
        for m,c in zip(ALL,COLORS):
            vals = sorted(x["food_eaten"] for x in games if x["method"]==m and (x["split"]==split or (split=="combined" and x["split"].startswith("new"))) and x["mode"]=="M0")
            ax.step(vals,[100*(len(vals)-i)/len(vals) for i in range(len(vals))],label=m,color=c,where="pre")
        label(ax,split+"　得点以上の割合（%）")
        ax.legend(frameon=False)
    figure(fig,"distribution")
    fig,a,b = axes("L1 独立診断    |    学習入力と一致した盤面を除外")
    data = rows("diagnosis")
    for ax,metric,title in [(a,"accuracy","教師行動との一致（%）"),(b,"retention","退路維持可能な行動の選択率（%）")]:
        bars(ax,["Mixed","First loss","Repeat","Wall"],
            {m:[100*mean(x[metric] for x in data if x["name"].startswith(m) and x["round"]==3
             and x["source"]=="L1" and x["axis"].startswith("heldout_") and x["band"]==k)
             for k in ("A","D","E","F")] for m in ALL},title)
    figure(fig,"behavior")
    changes = rows("branch_change")
    for source in ("L1","U2"):
        fig,a,b = axes(source+" 独立混在盤面    |    W0との差・各1,000組")
        for ax,metric,title in ((a,"gain","追加得点の合計差"),(b,"alive100","100手生存数の差")):
            bars(ax,["First","Follow","Both"],{m:[next(x[k] for x in changes if
              x["source"]==source and x["method"]==m and x["group"]=="all" and x["metric"]==metric)
              for k in ("first","follow","total")] for m in ALL[1:]},title)
        figure(fig,"branch_"+source)


def examples():
    choices = []
    for l in LABELS:
        games = {m:read(path("fixed",m+"-"+l,"M0"))["rows"] for m in ALL}
        for i,seed in enumerate(bc.FIXED):
            scores = [games[m][i]["food_eaten"] for m in ALL]
            choices.append(dict(trial=l,seed=seed,scores=scores,change=scores[3]-scores[1],wall=any(games[m][i]["end_reason"]=="wall_collision" for m in ALL)))
    result = {}
    def take(x,title,public=True):
        idx = x["trial"],x["seed"]
        if idx in result:
            result[idx]["example"] += "・"+title
            if "divergence" in x:
                result[idx]["divergence"] = x["divergence"]
        else:
            result[idx] = dict(**x,example=title,public=public)
    take(max(choices,key=lambda x:x["change"]),"W3 対 W1 改善")
    take(min(choices,key=lambda x:x["change"]),"W3 対 W1 低下")
    take(max(choices,key=lambda x:max(x["scores"])),"固定 M0 最高点")
    # Compare the first divergent action while both students are still on the same board.
    matched = []
    for l in LABELS:
        rows0,rows2 = [read(path("fixed",m+"-"+l,"M0"))["rows"] for m in ("W0","W3")]
        for old,new in zip(rows0,rows2,strict=True):
            diff = next((i for i,(a,b) in enumerate(zip(old["actions"],new["actions"])) if a!=b),None)
            if diff is None:
                continue
            for i,b,d,f,h,free,a in replay(old):
                if i==diff:
                    safe,paths = masks(b,d,f,free)
                    if (safe&~paths)&(1<<a) and paths&(1<<int(new["actions"][i])):
                        row = next(x for x in choices if x["trial"]==l and x["seed"]==old["seed"])
                        matched.append(dict(**row,divergence=i+1))
                    break
    if matched:
        for row in [max(matched,key=lambda x:x["change"]),min(matched,key=lambda x:x["change"])]:
            take(row,f'初分岐{row["divergence"]}手目 W3退路維持'+("・得点低下" if row["change"]<0 else ""))
    for l in LABELS:
        clears = set()
        for m in ALL:
            clears.update(r["seed"] for r in read(path("fixed",m+"-"+l,"M2"))["rows"] if r["won"])
        if clears:
            take(next(x for x in choices if x["trial"]==l and x["seed"] in clears),"M2 制覇",not any("制覇" in y["example"] for y in result.values()))
        if not any(x["trial"]==l for x in result.values()):
            take(max((x for x in choices if x["trial"]==l),key=lambda x:x["scores"][-1]),"W3 代表",False)
    return [dict({"divergence":None},**x) for x in result.values()]


def media(p):
    p.stage("replay",detail="同一seedの教師と生徒を照合",evaluated=0,total_evaluations=195)
    plots()
    branches()
    selected = examples()
    table("examples",selected)
    start = perf_counter()
    count = 0
    rf = [fields("K2")]*6
    with viewer(ROOT/"render") as public,viewer(ROOT/"detail") as local:
        for l in LABELS:
            specs = [x for x in selected if x["trial"]==l]
            seeds = [x["seed"] for x in specs]
            clips = [dict(condition="AS pair",imitation=True,dagger=True,recovery=True,rf=rf,tutor=True,mixture=True,extension=True,
                         forage=True,factorial=True,dynamic=True,cross=True,interventions=True,routes=True,
                         trial=l,seed=x["seed"],transition=0,frames=[],score=max(x["scores"]),
                         example=f"{l}　{x['example']}（R3 M0・W3−W1差 {x['change']:+}）") for x in specs]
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
                        rate = count/(perf_counter()-start)
                        p.update(evaluated=count,speed=rate,remaining_s=(195-count)/rate)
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


def branches():
    from pathlib import Path
    import json
    from collections import defaultdict
    from .phase1210_branch import original,shared_cases
    template = Path(__file__).with_name("phase128_branches.html").read_text(encoding="utf8")
    template = (template.replace("12.8","12.10").replace("固定環境 M0","独立診断 M0")
        .replace("最初の一手で、その後はどう変わるか","初手と後続方策を入れ替える")
        .replace("min(320px","min(255px")
        .replace("以降は同じ生徒が自律行動します","各列の後続モデルが2手目以降を選びます。確率は後続モデルの出力です")
        .replace("'+names[v.action]+(v.action===v.student?' ・生徒':'')","'+v.first+' → '+v.model.slice(0,2)+'　'+names[v.action]")
        .replace("　生徒 ","　W0 ").replace("　生徒の","　W0の"))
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
        for method in ("W0",m):
            data = read(ROOT/"branches"/f"{s}-{method}-{l}-{i}.json")
            for first in ("W0",m):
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
