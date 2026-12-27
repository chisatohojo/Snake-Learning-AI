"""Within-seed intervention analysis, then head-blind policy evaluation."""
from statistics import mean
from time import perf_counter
import gc
import numpy as np
from .phase130_eval import Track, Policy
from .phase131_train import Multi, Depth, original, load, bc
from .phase131_data import ROOT, NEW, SEEDS, MAPS, ALL, save, read, sha, table, pre
from .phase131 import guarded


def model(name,strip=False,device="cuda"):
    letter=name[-1]
    if name.startswith("X0"):
        net=Depth(SEEDS[letter],"X0")
        net.load_state_dict(original(name,17)["model"])
    else:
        net=Multi(SEEDS[letter])
        net.load_state_dict(load(name)["model"])
        assert bc.weights_id(net)==read(ROOT/name/"exact.json")["weights"]
        if strip:
            del net.safe,net.escape
    return net.eval().to(device)


def actual(mode,length,interventions):
    if mode=="once":
        return "M0" if interventions else "M1"
    if mode=="early":
        return "M1" if length<50 else "M0"
    if mode=="late":
        return "M1" if length>=50 else "M0"
    return mode


def play(p,net,seeds,mode,tag):
    policy=Policy(net)
    games=[Track(s) for s in seeds]
    active=games
    t=perf_counter()
    steps=tick=0
    while active:
        if not tick%500:
            guarded(p)
            p.update(detail=f"{tag} {tick}手 残{len(active)}局",speed=steps/max(.001,perf_counter()-t))
        out=policy(active)
        assert np.isfinite(out).all()
        for g,z in zip(active,out,strict=True):
            g.advance(actual(mode,len(g.body),g.interventions),z)
        steps+=len(active)
        tick+=1
        active=[g for g in active if not g.g.end_reason]
    return dict(rows=[g.result() for g in games],steps=steps,seconds=perf_counter()-t)


def rescue(p):
    data=pre()
    p.stage("evaluation",detail="X0 初回介入と体長別介入",evaluated=0,total_evaluations=1500)
    for j,l in enumerate(SEEDS):
        net=model("X0-"+l)
        group=data[j*100:j*100+100]
        check=[read(MAPS.parent/"games"/f"X0-{l}-17-fixed-{m}.json")["rows"] for m in ("M0","M1")]
        for k,m in enumerate(("once","early","late")):
            f=ROOT/"rescue"/f"{l}-{m}.json"
            if not f.exists():
                save(f,play(p,net,bc.FIXED,m,l+" "+m))
            for g,row,a,b in zip(read(f)["rows"],group,*check,strict=True):
                assert g["seed"]==row["seed"]
                if m=="once":
                    assert g["interventions"]==int(a["avoidable"])
                    assert g["actions"][:a["steps"]-1]==a["actions"][:-1]
                if m=="late" and a["length"]<50:
                    assert g["actions"]==a["actions"]
                if m=="early" and a["length"]>=50:
                    assert g["actions"]==a["actions"]
                row[m]=g["food_eaten"]
                row[m+"_count"]=g["interventions"]
                row["M1_count"]=b["interventions"]
            p.update(evaluated=(j*3+k+1)*100)
    table("rescue",data)
    summary=[]
    for label,group in [("all",data)]+[(l,[x for x in data if x["letter"]==l]) for l in SEEDS]:
        summary.append(dict(letter=label,**{k:mean(x[k] for x in group) for k in ("M0","once","early","late","M1")},
                            single=mean(x["once"]-x["M0"] for x in group),continued=mean(x["M1"]-x["once"] for x in group)))
    print(summary[0],flush=True)
    table("rescue_mean",summary)


def jobs():
    for l in SEEDS:
        for m in ALL:
            for split,mode in (("newA","M0"),("newB","M0"),("fixed","M0"),("fixed","M1"),("fixed","M2")):
                yield m+"-"+l,split,mode


def path(n,s,m):
    return ROOT/"games"/f"{n}-{s}-{m}.json"


def execute(p,reload):
    title="再読込・補助ヘッド削除照合" if reload else "正式評価"
    p.stage("evaluation",detail=title,evaluated=0,total_evaluations=12500)
    work=list(jobs())
    logs=[]
    times={"M0":6,"M1":7,"M2":115}
    for j,(n,s,m) in enumerate(work):
        guarded(p)
        tag=f"{title} {n} {s} {m}"
        p.update(trial=n,seed=SEEDS[n[-1]],method=n[:2],detail=tag,remaining_s=sum(times[v] for _,_,v in work[j:]))
        dest=path(n,s,m)
        seeds=dict(fixed=bc.FIXED,newA=NEW[:100],newB=NEW[100:])[s]
        record=ROOT/"recheck"/dest.name
        if reload and record.exists():
            log=read(record)
            assert log["hash"]==sha(dest)
        else:
            if reload or not dest.exists():
                net=model(n,strip=reload)
                result=play(p,net,seeds,m,tag)
                del net
                gc.collect()
                if reload:
                    assert result["rows"]==read(dest)["rows"]
                else:
                    save(dest,result)
            else:
                result=read(dest)
            g=result["rows"]
            if n.startswith("X0") and s=="fixed":
                old=read(MAPS.parent/"games"/f"{n}-17-fixed-{m}.json")["rows"]
                assert all(x["actions"]==y["actions"] for x,y in zip(g,old,strict=True))
            assert [x["seed"] for x in g]==list(seeds)
            log=dict(name=n,split=s,mode=m,score=mean(x["food_eaten"] for x in g),
                     steps=result["steps"],seconds=result["seconds"],hash=sha(dest))
            if reload:
                save(record,log)
        logs.append(log)
        times[m]=log["seconds"]
        print(tag,log["score"],flush=True)
        p.update(evaluated=(j+1)*100,score=log["score"])
    table("recheck" if reload else "timing",logs)


def evaluate(p):
    execute(p,False)


def recheck(p):
    execute(p,True)
