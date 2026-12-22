"""Phase 10.3 paired AS1 paths and replayable one-action interventions."""
from .phase90_media import viewer
from .phase102_media import annotate
from .phase102_analysis import fork
from .phase103 import (START, STOP, STEPS, NAMES, ROOT, PUBLIC, Scorer, OrderObservation, load_protocol,
                       old, load, guard, read, episode)
from .phase103_analysis import FIRST,SECOND


def play(name,step,seed,*,loader=load,source=None):
    with OrderObservation(load_protocol().make_env()) as env:
        row,frames = episode(env,seed,Scorer(loader(name,step),"cuda"),capture=True)
    root = source or (old.ROOT if step<=START else ROOT)
    if seed>=2000000 or (step and step%100000==0):
        file = "fixed.json" if seed>=2000000 else f"dev-{step}.json"
        assert row==next(r for r in read(root/name/file)["rows"] if r["seed"]==seed)
    seen = set()
    prev = None
    for f in frames:
        key = tuple(f["body"]),f["direction"],f["food"]
        prev = annotate(f,prev,key in seen)["tail"]
        seen.add(key)
    return dict(label=f"{name} {step//10000}万",frames=frames,end=row["end_reason"],score=row["food_eaten"])


def intervention(name,step,point,*,loader=load,source=None):
    root = source or (old.ROOT if step==START else ROOT)
    row = next(r for r in read(root/name/"fixed.json")["rows"] if r["seed"]==point["seed"])
    scorer = Scorer(loader(name,step),"cuda")
    tracks = []
    with OrderObservation(load_protocol().make_env()) as env,OrderObservation(load_protocol().make_env()) as copy:
        env.reset(seed=row["seed"])
        for a in row["actions"][:point["i"]]:
            env.step(a)
        for label,forced in (("実際",None),("代替",point["best"])):
            frames = []
            out,moves = fork(copy,env.unwrapped._game,scorer,forced,frames)
            if forced is None:
                assert moves==row["actions"][point["i"]:]
            else:
                assert out["survival"]-point["lag"]==point["extension"]
            tracks.append(dict(label=f"{label}・生存{out['survival']}手",frames=frames,
                               end=out["end"],score=out["gain"]))
    return tracks


def publish(p):
    p.stage("replay",detail="AS1の時点比較・全方向衝突の並列再生")
    seed = old.PLAN["trace_seed"]
    fixed = read(PUBLIC/"fixed.json")
    with viewer(PUBLIC) as public,viewer(ROOT/"library") as full:
        def save(name,step,env_seed,example,tracks,shared,branch=False):
            for t in tracks:
                for f in t["frames"]:
                    f["trapped"] = all(b["r"]==-1 for b in f["branches"])
            clip = dict(condition="AS pair",trial=name[-1],transition=step,seed=env_seed,
                        example=example,branch=branch,steps=max(len(t["frames"]) for t in tracks),
                        frames=tracks,score=max(t["score"] for t in tracks))
            full(clip)
            if shared:
                public(clip)
        for name in NAMES:
            guard(p,768)
            base = play(name,START,seed)
            final = play(name,STOP,seed)
            for step in [*old.STAGES,*STEPS]:
                guard(p,512)
                p.update(trial=name,seed=NAMES[name],detail=f"開発 {name} {step:,}")
                tracks = ([base,final] if step==START else [play(name,1500000,seed),final] if step==STOP
                          else [base,play(name,step,seed)])
                save(name,step,seed,"開発",tracks,step in (START,1500000,STOP))
        for group,step in ((FIRST,START),(SECOND,STOP)):
            guard(p,768)
            best = max((r for r in fixed if r["group"]==group),key=lambda r:r["food_eaten"])
            name = best["policy"]
            save(name,step,best["seed"],f"{step//10000}万 最高得点",
                 [play(name,s,best["seed"]) for s in (START,STOP)],True)
            pool = []
            for name in NAMES:
                points = read(ROOT/name/(group+".json"))["points"]
                pool.extend(dict(name=name,**r) for r in points if r["lag"]==5 and r["safe_alt"])
            for escaped,title in ((True,"50手以上延命"),(False,"別の安全手でも延命なし")):
                subset = [r for r in pool if (r["extra50"] if escaped else not r["beyond"])]
                if subset:
                    point = max(subset,key=lambda r:r["length"])
                    name = point["name"]
                    save(name,step,point["seed"],f"衝突5手前・{title}",intervention(name,step,point),True,True)
