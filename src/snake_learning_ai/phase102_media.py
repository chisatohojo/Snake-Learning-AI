"""Paired board and branch replays. Public examples are also present in the full local set."""
from .afterstate import GAMMA, OrderObservation, Scorer
from .phase90_media import viewer
from .phase906_space import static
from .phase101 import episode
from .phase102 import STAGES, SEEDS, LIMIT, PLAN, ROOT, PUBLIC, guard, load, load_protocol, read, write_json
from .phase102_analysis import fork


def annotate(f,previous,repeated):
    tail = static(f["body"],f["direction"],f["food"])["tail"]
    f.update(tail=tail,lost=bool(previous and not tail),repeat=repeated,
             skip=any(b["r"]==1 for b in f["branches"]) and f["branches"][f["action"]]["r"]!=1)
    for b in f["branches"]:
        b["head"] = b.pop("body")[0]
        for k in ("q","u","future"):
            if b[k] is not None:
                b[k] = round(b[k],7)
    return f


def frame(k,bs,u,q,a,previous,repeated):
    body,direction,food = k
    f = dict(body=body,direction=direction,food=food,action=a,branches=[])
    for i,b in enumerate(bs):
        f["branches"].append(dict(body=[int(b.planes[0].argmax())],
                                   food=None if b.reward==1 else food,r=b.reward,
                                   direction=int(b.planes[3:7,0,0].argmax()),reason=b.reason,
                                   u=None if b.terminated else float(u[i]),
                                   future=0 if b.terminated else float(GAMMA*u[i]),q=float(q[i])))
    return annotate(f,previous,repeated)


def play(name,step,seed):
    with OrderObservation(load_protocol().make_env()) as env:
        row,frames = episode(env,seed,Scorer(load(name,step),"cuda"),capture=True)
    if seed>=2000000 or step and step%100000==0:
        path = "fixed.json" if seed>=2000000 else f"dev-{step}.json"
        assert row==next(r for r in read(ROOT/name/path)["rows"] if r["seed"]==seed)
    seen = set()
    previous = None
    for f in frames:
        key = tuple(f["body"]),f["direction"],f["food"]
        previous = annotate(f,previous,key in seen)["tail"]
        seen.add(key)
    return dict(label=name,frames=frames,end=row["end_reason"],score=row["food_eaten"])


def alternative(row):
    name = row["name"]
    seed = row["seed"]
    original = next(r for r in read(ROOT/name/"fixed.json")["rows"] if r["seed"]==seed)
    scorer = Scorer(load(name,LIMIT),"cuda")
    clips = []
    with OrderObservation(load_protocol().make_env()) as env, OrderObservation(load_protocol().make_env()) as copy:
        env.reset(seed=seed)
        for a in original["actions"][:row["i"]]:
            env.step(a)
        for label,action,key in (("実際の判断",None,"actual"),("初手だけ取得",row["b"],"bite")):
            frames = []
            out,moves = fork(copy,env.unwrapped._game,scorer,action,frames)
            assert all(out[k]==row[key+"_"+k] for k in out)
            clips.append(dict(label=label,frames=frames,end=out["end"],score=out["gain"]))
    return clips


def publish(p):
    p.stage("replay",detail="対応5組・学習時点と固定比較のリプレイ")
    matches = read(PUBLIC/"branches.json")
    fixed = read(PUBLIC/"fixed.json")
    library = ROOT/"library"
    with viewer(PUBLIC) as public, viewer(library) as full:
        def save(label,step,seed,example,tracks,shared):
            clip = dict(condition="AS pair",trial=label,transition=step,seed=seed,
                        example=example,frames=tracks,steps=max(len(t["frames"]) for t in tracks),
                        score=max(t["score"] for t in tracks))
            full(clip)
            if shared:
                public(clip)
        for label in SEEDS:
            for step in STAGES:
                guard(p,512)
                p.update(detail=f"{label} ペア・{step:,} 遷移")
                seed = PLAN["trace_seed"]
                save(label,step,seed,"開発", [play(m+"-"+label,step,seed) for m in PLAN["methods"]],
                     step in (100000,500000,LIMIT))
        for group in PLAN["methods"]:
            rows = [r for r in fixed if r["group"]==group]
            for example,pool in (("最高得点",[max(rows,key=lambda x:x["food_eaten"])]),
                                 ("無餌循環",[r for r in rows if r["loop"]][:1])):
                for r in pool:
                    guard(p,512)
                    seed,label = r["seed"],r["policy"][-1]
                    save(label,LIMIT,seed,group+" "+example,
                         [play(m+"-"+label,LIMIT,seed) for m in PLAN["methods"]],True)
            pool = [r for r in matches if r["name"][:3]==group]
            if pool:
                pool.sort(key=lambda r:(r["actual_gain"]-r["bite_gain"],r["actual_survival"]-r["bite_survival"]))
                for i in sorted({0,len(pool)-1}):
                    guard(p,512)
                    r = pool[i]
                    save(r["name"],LIMIT,r["seed"],f"見送り分岐 {r['i']+1}手目",alternative(r),True)
    write_json(ROOT/"media.json",dict(local=len(STAGES)*5,public=15,extras=True))
