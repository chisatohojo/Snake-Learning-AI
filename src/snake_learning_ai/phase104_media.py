"""Matched tracks for AS1 learning, rare events and spatial recurrences."""
from . import phase102, phase103
from .phase90_media import viewer
from .phase103_media import play, intervention
from .phase104 import ROOT, PUBLIC, RUN, NAMES, START, STOP, STEPS
from .phase104_analysis import BUDGETS, THIRD, source
from .phase103 import guard, read


def mark_laps(frames):
    seen = {}
    for i,f in enumerate(frames):
        f["trapped"] = all(b["r"]==-1 for b in f["branches"])
        key = tuple(f["body"]), f["direction"], f["food"]
        if key in seen and "period" not in f:
            start = seen[key]
            period = i-start
            for j,step in enumerate(frames[start:]):
                step.update(period=period,lap=1+j//period,repeat=True)
        seen.setdefault(key,i)


def publish(p):
    p.stage("replay",detail="AS1 同一seed比較・循環の発生と解消")
    seed = phase102.PLAN["trace_seed"]
    fixed = read(PUBLIC/"fixed.json")
    pairs = read(PUBLIC/"matched.json")

    def path(name,step,s):
        guard(p,512)
        item = play(name,step,s,loader=RUN.load,source=source(step))
        mark_laps(item["frames"])
        return item

    with viewer(PUBLIC) as public, viewer(ROOT/"library") as full:
        def save(name,step,s,label,tracks,shared=True,branch=False):
            if branch:
                for t in tracks:
                    mark_laps(t["frames"])
            clip = dict(condition="AS pair",trial=name[-1],transition=step,seed=s,example=label,
                        branch=branch,steps=max(len(t["frames"]) for t in tracks),
                        frames=tracks,score=max(t["score"] for t in tracks))
            full(clip)
            if shared:
                public(clip)

        for name in NAMES:
            final = path(name,STOP,seed)
            base = path(name,START,seed)
            for step in [*phase102.STAGES,*phase103.STEPS,*STEPS]:
                p.update(trial=name,seed=NAMES[name],detail=f"開発 {name} {step:,}")
                # Selected checkpoint first. The three public choices cover all pairs.
                tracks = ([final,path(name,phase102.LIMIT,seed)] if step==STOP else
                          [base,final] if step==START else [path(name,step,seed),base])
                save(name,step,seed,"開発",tracks,step in BUDGETS.values())

        for group,step in BUDGETS.items():
            best = max((r for r in fixed if r["group"]==group),key=lambda r:r["food_eaten"])
            name,s = best["policy"],best["seed"]
            save(name,step,s,f"{step//10000}万 最高得点",
                 [path(name,t,s) for t in (step,START if step==STOP else STOP)])
        for label,category in (("循環発生","onset"),("循環解消","resolved")):
            for left,right in ((phase102.LIMIT,START),(START,STOP)):
                subset = [r for r in pairs if r["category"]==category and
                          (BUDGETS[r["before"]],BUDGETS[r["after"]])==(left,right)]
                if not subset:
                    continue
                r = max(subset,key=lambda r:(r["trial"]=="AS1-B",abs(r["delta"])))
                name,s = r["trial"],r["seed"]
                save(name,right,s,f"{label} {left//10000}→{right//10000}万",
                     [path(name,t,s) for t in (left,right)])
        loops = read(PUBLIC/"cycles.json")
        cases = [r for r in loops if r["group"]==THIRD and r["trial"]=="AS1-B"]
        if cases:
            case = max(cases,key=lambda r:r["opportunities"])
            name,s = case["trial"],case["seed"]
            save(name,STOP,s,f"B 循環中の餌取得機会 {case['opportunities']}回",
                 [path(name,t,s) for t in (START,STOP)])
        pool = [dict(name=name,**r) for name in NAMES
                for r in read(ROOT/name/(THIRD+".json"))["points"] if r["lag"]==5 and r["safe_alt"]]
        for flag,label in ((True,"50手以上延命"),(False,"安全手でも延命なし")):
            choices = [r for r in pool if (r["extra50"] if flag else not r["beyond"])]
            if choices:
                guard(p,768)
                point = max(choices,key=lambda r:r["length"])
                name = point["name"]
                tracks = intervention(name,STOP,point,loader=RUN.load,source=ROOT)
                save(name,STOP,point["seed"],"衝突5手前・"+label,tracks,branch=True)
