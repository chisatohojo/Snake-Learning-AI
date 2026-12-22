"""Comparable, verified AS1 paths and retrospective safe alternatives."""
from . import phase102, phase103, phase104
from .phase90_media import viewer
from .phase103_media import play, intervention
from .phase104_media import mark_laps
from .phase105 import ROOT, PUBLIC, RUN, NAMES, START, STOP, STEPS
from .phase105_analysis import BUDGETS, FOURTH, source
from .phase103 import guard, read


def publish(p):
    p.stage("replay",detail="同一seedの時点比較・安全な別行動・循環")
    seed = phase102.PLAN["trace_seed"]
    fixed = read(PUBLIC/"fixed.json")
    pairs = read(PUBLIC/"matched.json")
    events = read(PUBLIC/"events.json")
    outcomes = read(PUBLIC/"arms.json")

    def path(name,step,s):
        guard(p,512)
        return play(name,step,s,loader=RUN.load,source=source(step))

    with viewer(PUBLIC) as public, viewer(ROOT/"library") as full:
        def save(name,step,s,label,tracks,shared=True,branch=False):
            for t in tracks:
                mark_laps(t["frames"])
                for f in t["frames"]:
                    f["low"] = any(b["u"] is not None and b["u"]<-1 for b in f["branches"])
            clip = dict(condition="AS pair",trial=name[-1],transition=step,seed=s,example=label,
                        branch=branch,steps=max(len(t["frames"]) for t in tracks),
                        frames=tracks,score=max(t["score"] for t in tracks))
            full(clip)
            if shared:
                public(clip)

        for name in NAMES:
            final = path(name,STOP,seed)
            for step in [*phase102.STAGES,*phase103.STEPS,*phase104.STEPS,*STEPS]:
                p.update(trial=name,seed=NAMES[name],detail=f"開発 {name} {step:,}")
                tracks = ([final,path(name,START,seed)] if step==STOP else [path(name,step,seed),final])
                save(name,step,seed,"開発",tracks,step in BUDGETS.values())
            best = max((r for r in fixed if r["group"]==FOURTH and r["policy"]==name),
                       key=lambda r:r["food_eaten"])
            s = best["seed"]
            save(name,STOP,s,f"400万 {name} 最高得点・体長{best['length']}",
                 [path(name,t,s) for t in (START,STOP)])

        for g,t in BUDGETS.items():
            for name in NAMES:
                pool = [r for r in events if r["group"]==g and r["trial"]==name]
                if not pool:
                    continue
                guard(p,768)
                event = max(pool,key=lambda r:r["gap"])
                s = event["seed"]
                alt = next(a for a in outcomes if a["trial"]==name and a["group"]==g
                           and a["seed"]==s and a["best_safe"])
                point = dict(event,best=event["best_safe"],lag=0,extension=alt["survival"])
                tracks = intervention(name,t,point,loader=RUN.load,source=source(t))
                tracks[1]["label"] = "安全候補の最高Q・生存"+str(alt["survival"])+"手"
                save(name,t,s,f"{t//10000}万 {name} 衝突と安全手",tracks,True,True)

        # The extremes illustrate the range of outcomes. Neither is a model selection.
        examples = [r for r in outcomes if r["trial"]=="AS1-A" and r["group"]==FOURTH and r["best_safe"]]
        if examples:
            for pick in (min,max):
                alt = pick(examples,key=lambda r:(r["survival"],r["gain"]))
                n,s,name = alt["survival"],alt["seed"],alt["trial"]
                point = dict(alt,best=alt["action"],lag=0,extension=n)
                tracks = intervention(name,STOP,point,loader=RUN.load,source=ROOT)
                tracks[1]["label"] = f"安全候補の最高Q・生存{n}手"
                save(name,STOP,s,f"A 安全手で{n}手生存",tracks,True,True)

        for label,category in (("循環発生","onset"),("循環解消","resolved")):
            subset = [r for r in pairs if r["category"]==category and
                      (BUDGETS[r["before"]],BUDGETS[r["after"]])==(START,STOP)]
            if subset:
                r = max(subset,key=lambda r:abs(r["delta"]))
                name,s = r["trial"],r["seed"]
                save(name,STOP,s,label,[path(name,t,s) for t in (START,STOP)])
        pool = [r for r in read(PUBLIC/"cycles.json") if r["group"]==FOURTH]
        if pool:
            r = max(pool,key=lambda r:r["opportunities"])
            name,s = r["trial"],r["seed"]
            save(name,STOP,s,"循環中の見送り",[path(name,t,s) for t in (START,STOP)])
