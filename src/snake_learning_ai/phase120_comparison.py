"""Matched summaries and trajectory geometry for the frozen imitation study."""
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .phase120_data import (ROOT, PUBLIC, BANDS, SEEDS, guarded, table, read, Progress)
from .phase113_search import START, BITS, NEXT, TURNS, spaces
from .phase906_space import flood, neighbors


def region_features(actions, apples, counters):
    """Count straight runs starting in a band. Geometry uses pre-action states."""
    body = START
    empty = spaces(body)
    direction = 1
    bends = 0
    run = 0
    for a in actions:
        n = len(body)
        band = next(v for v in reversed(BANDS) if v<=n)
        c = counters[band]
        apple = apples[n-3]
        reach = flood(BITS[body[0]],empty)
        c["steps"] += 1
        c["tail"] += int(bool(neighbors(reach)&BITS[body[-1]]))
        c["food_path"] += int(bool(reach & BITS[apple]))
        c["disconnected"] += int((reach & empty)!=empty)
        c["bend"] += bends/(n-2)
        if a==0:
            if not run:
                origin = c
                origin["runs"] += 1
            run += 1
            c["straight"] += 1
            origin["run_steps"] += 1
            origin["longest"] = max(run,origin["longest"])
        else:
            run = 0
            bends += 1
        direction = (direction+TURNS[a])%4
        x = NEXT[body[0]][direction]
        if x<0:
            break
        if x!=apple:
            bends -= int(body[-3]+body[-1]!=2*body[-2])
            empty |= BITS[body[-1]]
            body = body[:-1]
        body = (x,)+body
        empty &= ~BITS[x]


def distribution(p):
    from .phase120_eval import trace
    p.stage("aggregation",detail="体長帯・餌の経路・直進区間")
    records = []
    for method in ("B2","I0","I1"):
        counts = defaultdict(Counter)
        # Teacher and student use the same fixed seeds for this diagnostic only.
        for seed in ([None] if method=="B2" else SEEDS):
            guarded(p)
            p.update(detail=f"固定M0 身体配置・静的経路 {method} {seed or ''}")
            if seed is None:
                from .phase113 import folder
                from .phase120_data import FIXED
                rows = (read(folder("fixed","B2",s)) for s in FIXED)
            else:
                name = method+"-"+"ABC"[SEEDS.index(seed)]
                rows = read(trace("fixed",name,5,"M0"))["rows"]
            for index,r in enumerate(rows):
                if not index%10:
                    guarded(p)
                region_features(map(int,r["actions"]),r["apples"],counts)
        overall = Counter()
        for c in counts.values():
            overall.update(c)
        overall["longest"] = max(c["longest"] for c in counts.values())
        for band,c in [("all",overall)]+[(str(v),counts[v]) for v in BANDS[:-1]]:
            records.append(dict(method=method,lower=band,steps=c["steps"],
                **{k:c[k]/c["steps"] if c["steps"] else None for k in
                   ("tail","food_path","disconnected","bend","straight")},
                runs=c["runs"],mean_run=c["run_steps"]/c["runs"] if c["runs"] else None,
                longest=c["longest"] if c["runs"] else None))
    table("geometry",records)


def comparison():
    from .phase120_media import figure
    from .phase107_plots import axes,label
    def archive(phase,file):
        with Path(f"docs/phase{phase}-results/{file}.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    v = read(PUBLIC/"results.json")
    differences = read(PUBLIC/"paired.json")
    intervals = []
    for split,mode in sorted({(r["split"],r["mode"]) for r in differences}):
        sample = [r["delta"] for r in differences if (r["split"],r["mode"])==(split,mode)]
        assert len(sample)==3
        # Enumerate every resampling of the three matched training seeds.
        means = [mean(draw) for draw in product(sample,repeat=3)]
        lo,hi = np.percentile(means,[2.5,97.5]).tolist()
        intervals.append(dict(split=split,mode=mode,delta=mean(sample),sd=stdev(sample),
                              improved=sum(x>0 for x in sample),lower=lo,upper=hi))
    table("intervals",intervals)
    timing = read(PUBLIC/"inference.json")
    baselines = []
    def add(policy,score,category,budget,microseconds,timing):
        baselines.append(dict(policy=policy,score=score,category=category,budget=budget,
                              us=microseconds,timing=timing))
    speed = {r["method"]:r["us"] for r in timing if r["batch"]==1 and r["device"]=="cpu"}
    cnn = [r for r in archive("3","summary") if r["policy"].startswith("CNN-")]
    assert len(cnn)==5
    add("CNN",mean(float(r["score_mean"]) for r in cnn),"DDQN","1M",speed["CNN"],"CPU, input ready")
    for method,m in (("AS1",4),("AS2",3),("AS2",4)):
        r, = [r for r in archive("10_9","summary") if
              (r["method"],r["m"],r["letter"],r["mode"])==(method,str(m),"all","F0")]
        add(method+" "+str(m)+"M",float(r["score"]),"Afterstate",f"{m}M",speed[method],
            "CPU, 4M model A, input ready plus 3 candidates")
    for r in v:
        if r["split"]=="fixed" and r["mode"]=="M0":
            m = r["method"]
            add(m,r["score"],"BC","31.226M samples",speed[m+"-A"],"CPU, input ready")
    for r in archive("1","summary"):
        if r["policy"] in ("B3","B4"):
            add(r["name"],float(r["score_mean"]),"rule",None,
                1e6*float(r["policy_seconds"])/int(r["steps"]),"historical policy")
    r0 = [r for r in archive("11_2","fixed") if r["mode"]=="P0"]
    add("P0",mean(int(r["food_eaten"]) for r in r0),"rule",None,
        1e6*sum(float(r["seconds"]) for r in r0)/sum(int(r["steps"]) for r in r0),"historical episode")
    for r in read(Path("docs/phase11_3-results/summary.json")):
        if r["split"]=="fixed" and r["mode"] in ("B2","HC"):
            add(r["mode"],r["score"],"rule",None,r["us_decision"],"historical policy")
    table("comparison",baselines)
    fig,a,b = axes("固定100環境  |  単独推論とルール方策の平均得点")
    for ax,title,subset,color in [(a,"学習方式ごとに予算・入力が異なる",baselines[:6],"#116953"),
                                  (b,"ルール方策と模倣学習",baselines[4:],"#285288")]:
        bars=ax.barh([x["policy"] for x in subset],[x["score"] for x in subset],
                     color=["#af4c16" if x["category"]=="BC" else color for x in subset])
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.margins(x=.18)
        label(ax,title)
    figure(fig,"comparison")


def rare_gap(p):
    """Training-fit diagnostic only. No sampling, gradients or checkpoint selection."""
    import torch
    from .phase120 import configure, TRAIN, dataset, Boards
    from .phase120_eval import model_at, TRIALS
    p.stage("evaluation", detail="P0相違局面の学習内一致率と検証一致率を照合")
    guarded(p, 1536)
    with configure("cuda", 1), torch.inference_mode():
        rows, offsets = dataset(TRAIN)
        indices = np.flatnonzero(rows["diff"])
        groups = read(PUBLIC/"agreement.json")
        data = Boards(rows, offsets, "cuda")
        ids = torch.tensor(indices, device="cuda")
        output = []
        for name, seed in TRIALS:
            guarded(p)
            p.update(detail=f"{name} P0相違の汎化検査")
            for epoch in range(1, 6):
                model = model_at(name, epoch)
                pred = torch.cat([model(data.decode(i)[0]).argmax(1) for i in ids.split(512)])
                fit = float(np.mean(pred.cpu().numpy()==rows["act"][indices]))
                val, = [r for r in groups if r["name"]==name and r["epoch"]==epoch and r["group"]=="different"]
                output.append(dict(name=name,seed=seed,epoch=epoch,train_n=len(indices),
                                   train=fit,val_n=val["n"],validation=val["accuracy"],
                                   gap=fit-val["accuracy"]))
        table("rare", output)
    rare_figure()


def rare_figure():
    from .phase120_media import figure
    from .phase107_plots import axes, label, FONT
    rows = read(PUBLIC/"rare.json")
    fig, a, b = axes("P0とB2が異なる手の一致率  |  元の行を1回ずつ評価、3試行平均")
    for ax, method in [(a,"I0"),(b,"I1")]:
        for key, title, color in [("train","学習元 3,163手","#0b766a"),
                                  ("validation","検証 737手","#b64417")]:
            pct = [100*mean(r[key] for r in rows if r["name"].startswith(method) and r["epoch"]==ep)
                   for ep in range(1,6)]
            ax.plot(range(1,6),pct,marker="o",color=color,label=title)
            ax.annotate(f"{pct[-1]:.1f}%",(5,pct[-1]),xytext=(5,4 if key=="train" else -11),
                        textcoords="offset points",color=color)
        ax.set_ylim(0,108)
        ax.set_xlim(.8,5.6)
        ax.set_xticks(range(1,6))
        ax.set_xlabel("Epoch")
        ax.legend(frameon=False,loc="center left" if method=="I0" else "lower left",prop=FONT)
        label(ax,method+"  一致率（%）")
    figure(fig,"rare_gap")


if __name__=="__main__":
    with Progress(ROOT,"12.0",resume=True) as p:
        rare_gap(p)
        distribution(p)
        comparison()
