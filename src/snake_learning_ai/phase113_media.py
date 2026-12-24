"""Paired episode viewer with compact ordered head history and search overlays."""
from concurrent.futures import ProcessPoolExecutor

from .phase113 import ROOT, PUBLIC, SPLITS, folder, frozen, read, play, guarded, table
from .phase113_analysis import milestones
from .phase113_search import WIDTH,beam


def plots():
    from .phase107_plots import axes,label
    from .phase103 import replace_result
    rows=read(PUBLIC/"summary.json")
    def figure(fig,name):
        temp=ROOT/(name+".png")
        fig.savefig(temp,dpi=145)
        replace_result(temp,PUBLIC/temp.name)
    def bars(ax,title,group,metric,mult=1):
        ax.set_ylim(bottom=0)
        rects=ax.bar([r["mode"] for r in group],[r[metric]*mult for r in group],
                     color=["#586a78","#067769","#136bb1","#6947a6","#9d3776","#c25d23","#af8b0b","#253243"])
        ax.bar_label(rects,fmt="%.1f",padding=4,fontsize=9)
        ax.set_autoscaley_on(True)
        ax.margins(y=.17)
        label(ax,title)
    for split,title in zip(SPLITS,["固定","既存検証","新規独立"]):
        group=sorted((r for r in rows if r["split"]==split),key=lambda r:r["mode"])
        fig,a,b=axes(title+"100環境  |  1方式につき100局")
        bars(a,"平均得点",group,"score")
        bars(b,"完全制覇率（%）",group,"win_rate",100)
        figure(fig,split)
    group=sorted((r for r in rows if r["split"]=="new"),key=lambda r:r["mode"])
    fig,a,b=axes("新規100環境  |  計算量と移動手数")
    bars(a,"方策処理時間（μs / 手）",group,"us_decision")
    bars(b,"制覇時のみの平均手数",group,"win_steps")
    figure(fig,"load")
    fig,a,b=axes("B2の得点到達と制覇  |  各100環境")
    reach=read(PUBLIC/"reach.json")
    for split,c in zip(SPLITS,["#136bb1","#c25d23","#067769"]):
        v=[r for r in reach if r["split"]==split and r["mode"]=="B2" and r["score"]>=390]
        for ax,key in [(a,"rate"),(b,"conditional")]:
            ax.plot([str(r["score"]) for r in v],[r[key]*100 for r in v],marker="o",color=c,label=split)
            ax.legend(frameon=False)
            ax.set_ylim(0,105)
    label(a,"得点への到達率（%）")
    label(b,"到達後の完全制覇率（%）")
    figure(fig,"reach")


def render(job):
    split,seed,modes=job
    tracks=[]
    for m in modes:
        r=play("P0",seed) if m=="P0" else read(folder(split,m,seed))
        states=milestones(r) if r["logs"] else {}
        events=[]
        for e in r["logs"]:
            v={k:e[k] for k in ("start","kind","status","duration")}
            if e["kind"]=="beam":
                b,d,apple,i=states[e["length"]]
                assert i==e["start"]
                frames=[]
                seq,expanded,cut=beam(b,d,apple,WIDTH.get(m,16),frames=frames)
                assert expanded==e["expanded"] and cut==e["pruned"]
                if seq:
                    assert "".join(map(str,seq))==r["actions"][i:i+len(seq)]
                    frames.append([apple])
                v["heads"]=frames
            events.append(v)
        tracks.append(dict(key=m,policy=m,model="HC" if m=="HC" else "",label="F3",rule=True,
            steps=r["steps"],life=r["survival_steps"],score=r["food_eaten"],end=r["end_reason"],
            apples=r["apples"],actions=r["actions"],logs=events))
    return dict(condition="AS pair",forage=True,factorial=True,dynamic=True,cross=True,interventions=True,
                routes=True,trial=split,seed=seed,transition=0,frames=tracks,steps=max(t["steps"] for t in tracks),
                score=max(t["score"] for t in tracks),left="B0",right="B2",focus=0,example=split+" "+str(seed))


def release(dest,clips):
    from .phase90_media import viewer
    from .phase103 import replace_result
    temp=ROOT/"rendered"
    with viewer(temp) as add:
        for item in clips:
            add(item)
    dest.mkdir(parents=True,exist_ok=True)
    for k in ("clips.csv","viewer.html"):
        replace_result(temp/k,dest/k)


def picks():
    choices=[]
    for split,a,b,title in [("fixed","B0","B1","ビームで改善"),("previous","B1","B2","全配置で制覇"),
                            ("new","B2","B5","残り4マスの事例"),("fixed","B1","B2","衝突の事例"),
                            ("new","B2","B4","幅の比較"),("previous","B2","HC","閉路との比較")]:
        rows=read(PUBLIC/(split+".json"))
        index={(r["mode"],r["seed"]):r for r in rows}
        def rank(s):
            x,y=index[a,s],index[b,s]
            if title=="衝突の事例":
                return int(y["end_reason"].endswith("_collision"))
            if b=="HC":
                return x["won"],y["steps"]-x["steps"]
            return int(y["won"])-int(x["won"]),y["food_eaten"]-x["food_eaten"]
        seed=max(SPLITS[split],key=rank)
        choices.append(dict(split=split,seed=seed,left=a,right=b,example=title))
    return choices


def publish(p):
    cfg=frozen()
    workers=cfg["workers"]
    modes=("P0",*sorted(cfg["selected"]))
    p.stage("replay",detail="全環境の並列再生・候補軌跡照合")
    guarded(p,768+512*workers)
    examples=picks()
    table("examples",examples)
    sample={}
    done=0
    win_rows=[]
    from time import perf_counter
    start=perf_counter()
    dest=ROOT/"library"
    links=[]
    with ProcessPoolExecutor(workers) as pool:
        for split,seeds in SPLITS.items():
            for seed0 in range(seeds.start,seeds.stop,4):
                guarded(p,1024)
                clips=list(pool.map(render,[(split,s,modes) for s in range(seed0,seed0+4)]))
                for c in clips:
                    for track in c["frames"]:
                        if track["score"]==397:
                            win_rows.append(dict(split=split,seed=c["seed"],mode=track["key"],steps=track["steps"],
                                                 file=f"{seed0}/viewer.html"))
                    for i,e in enumerate(examples):
                        if e["seed"]==c["seed"]:
                            t=next(t for t in c["frames"] if t["key"]==e["right"])
                            offset=t["logs"][0]["start"] if t["logs"] else 0
                            if e["right"] in ("B5","B2"):
                                offset=next((x["start"] for x in t["logs"] if x["kind"] in ("exact4","exact3")),offset)
                            sample[i]=dict(c,**e,focus=offset)
                release(dest/str(seed0),clips)
                links.append(f'<li><a href="{seed0}/viewer.html">{split} {seed0}–{seed0+3}</a></li>')
                done+=len(clips)
                p.update(detail=f"全方式の並列再生 {done}/300環境",
                         remaining_s=(perf_counter()-start)/done*(300-done))
    release(PUBLIC,[sample[i] for i in range(len(examples))])
    from .phase103 import replace_result
    tmp=dest/"index.tmp"
    tmp.write_text('<!doctype html><meta charset="utf-8"><title>11.3</title>'
        '<style>body{font:16px/2 Meiryo;margin:4vw;background:#f1f8f9}ul{columns:3}</style>'
        '<h1>全300環境・動的経路比較</h1><ul>'+"".join(links)+"</ul>",encoding="utf8")
    replace_result(tmp,dest/"index.html")
    table("wins",win_rows)
    p.update(remaining_s=None)
