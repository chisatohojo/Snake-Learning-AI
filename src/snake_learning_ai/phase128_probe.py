"""Held-out diagnostics. The frozen B2 trajectories and labels are read only."""
from hashlib import sha256
from time import perf_counter
import gc

import numpy as np
import torch

from .phase121_label import replay
from .phase113_search import spatial,spaces,INF
from .phase124_probe import old as probe,controls,control_result
from .phase125_probe import groups,diagnostic_sites
from .phase128_run import (ROOT,old,bc,train,read,save,table,rows,guarded,model,
                           LABELS,ALL,digest,cp)
from .phase126_mix import archives


def held_out(p):
    keys = ["diagnostic-"+l for l in LABELS]
    k2 = train.extra(keys,old.old.ROOT)
    d2 = train.extra(keys[:3],old.old.prev.prev.old.ROOT)
    b2 = read(old.old.ROOT/"b2_games.json")
    assert [g["seed"] for g in b2]==list(old.old.prev.PROBE)
    records = [(b,d,f,h,a) for g in b2 for i,b,d,f,h,free,a in replay(g) if i%20==0]
    sets = dict(K2=k2,D2=d2,B2=probe.pack(probe.unseen(records)))
    assert [len(y) for y,_ in sets.values()]==[21590,11346,12175]
    from .phase128_data import load_flags,FLAGS
    l1_keys = ["L1-"+l for l in LABELS]
    sets["L1"] = train.extra(l1_keys,ROOT)
    new_flags = load_flags(l1_keys)
    for key,pairs in controls():
        sets[key] = probe.pack(pairs)
    p.update(detail="全診断入力と訓練候補の完全照合")
    observed = {s for y,b in sets.values() for s in probe.inputs(y,b)}
    clean = {t[:4] for t in probe.unseen([(*k,0) for k in observed])}
    for letter in LABELS:
        guarded(p,0)
        clean.difference_update(probe.inputs(*train.extra(archives(letter,3),old.old.ROOT)))
        from .phase128_mix import fresh
        for method in ALL[2:]:
            clean.difference_update(probe.inputs(*fresh(method+"-"+letter,3)))
    games = [g for k in keys for g in read(old.old.ROOT/"collections"/k/"roll.json")["rows"]]
    assert len(games)==640
    flags = diagnostic_sites(games)
    sources,overlap = {},[]
    for key,(y,b) in sets.items():
        guarded(p,0)
        p.update(detail=key+" 層別診断の確定")
        mask = np.array([s in clean for s in probe.inputs(y,b)])
        parts = []
        if key in ("K2","D2","B2","L1"):
            parts.extend(groups(y,b,key,clean,flags))
            length = np.array([spatial(body[0],body[-1],spaces(body),f)[0]
                               for body,d,f,h in probe.inputs(y,b)])
            for lo,hi in ((0,10),(10,20),(20,30),(30,50),(50,INF),(INF,INF+1)):
                sl = (length>=lo)&(length<hi)
                parts.extend([("food_distance",str(lo),sl),("heldout_food_distance",str(lo),sl&mask)])
            if key=="L1":
                for j,label in enumerate(FLAGS):
                    parts.append(("heldout_decision",label,mask&new_flags[:,j]))
                parts.append(("heldout_decision","ordinary",mask&~new_flags.any(1)))
            if key=="D2":
                disagree = y["student"]!=y["act"]
                parts.extend([("event","disagreement",disagree),("heldout_event","disagreement",disagree&mask)])
        else:
            mask = mask.reshape(-1,2).all(1).repeat(2)
        overlap.append(dict(source=key,n=len(y),excluded=int((~mask).sum()),clean=int(mask.sum()),
                            rows=digest(y),body=digest(b),heldout=digest(mask)))
        if parts:
            parts = [(axis,band,ix&mask) for axis,band,ix in parts if axis.startswith("heldout_") and (ix&mask).any()]
        sources[key] = train.append_boards(None,y,b),y,mask,parts
    table("probe_overlap",overlap)
    return sources,overlap


def classes(labels,pred):
    for a in (0,1,2):
        n = int((labels==a).sum())
        guess = int((pred==a).sum())
        hit = int(((pred==a)&(labels==a)).sum())
        yield dict(action=a,true=n,predicted=guess,hit=hit,
                   precision=hit/guess if guess else None,recall=hit/n if n else None,
                   f1=2*hit/(n+guess) if n+guess else None)


def score(data,y,mask,parts,net,batch):
    logits = bc.predict(net,data,batch)
    assert np.isfinite(logits).all()
    pred = logits.argmax(1)
    if not parts:
        return dict(pairs=[dict(subset=key,**control_result(y[g],pred[g]))
                       for key,g in (("all",np.ones(len(y),bool)),("heldout",mask))])
    truth = y["act"]
    z = logits.astype(np.float64)
    lp = z-np.logaddexp.reduce(z,axis=1)[:,None]
    ce = -lp[np.arange(len(y)),truth]
    prob = np.exp(lp)
    perf = []
    for row,(_,_,ix) in zip(probe.performance(y,pred,parts),parts,strict=True):
        perf.append(dict(**row,cross_entropy=float(ce[ix].mean()),p_teacher=float(np.exp(-ce[ix]).mean()),
                   p_max=float(prob.max(1)[ix].mean()),
                   confident_errors=int((ix&(truth!=pred)&(prob.max(1)>=.9)).sum()),safe_other=int((ix&(pred!=truth)&((y["legal"]&(1<<pred))!=0)).sum()),
                   unsafe=int((ix&((y["legal"]&(1<<pred))==0)).sum()),
                   **{f"p{k}":float(prob[ix,k].mean()) for k in range(3)}))
    return dict(performance=perf,actions=list(classes(truth[mask],pred[mask])))


@torch.inference_mode()
def agreement(p,net,data,ids,batch):
    total = torch.zeros((),dtype=torch.int64,device="cuda")
    for i,sl in enumerate(ids.split(batch)):
        if i%128==0:
            guarded(p,0)
        x,y = data.decode(sl)
        out = net(x)
        total += (out.argmax(1)==y).sum()
    return total.item()/len(ids)


def original_data(p):
    original = {}
    for rec in rows("samples"):
        key = rec["source"]
        guarded(p,1200)
        a,off = bc.dataset(bc.TRAIN if key=="training" else bc.VALID)
        ix = np.load(ROOT/(key+".npy"))
        assert rec["data"]==digest(a) and rec["ids"]==digest(ix)
        original[key] = bc.Boards(a,off,"cuda"),torch.from_numpy(ix).cuda()
        del a,off
    return original


def diagnostic(p):
    p.stage("evaluation",detail="独立入力・層別診断の復元",evaluated=0,total_evaluations=50)
    sources,overlap = held_out(p)
    original = original_data(p)
    batch = rows("design")["diagnostic_batch"]
    tasks = [(m+"-"+l,r) for l in LABELS for m in ALL for r in ((3,) if m=="U0" else (1,2,3))]
    report,actions,control,agreement_rows = [],[],[],[]
    inputs = sha256(str((overlap,rows("samples"),batch)).encode()).hexdigest()
    start = perf_counter()
    for i,(name,r) in enumerate(tasks,1):
        guarded(p,0)
        p.update(trial=name,epoch=r,detail=f"{name} R{r} 教師一致・退路・遠方対照")
        net = model(name,r)
        model_id = bc.weights_id(net)
        archive = ROOT/"diagnosis"/f"{model_id}.json"
        reused = archive.exists()
        if not reused:
            results = {}
            for key,(data,y,mask,parts) in sources.items():
                results[key] = score(data,y,mask,parts,net,batch)
            acc = {k:agreement(p,net,data,idx,batch) for k,(data,idx) in original.items()}
            acc["full_validation"] = None
            if r==3:
                p.update(detail=f"{name} 元教師検証777,078件")
                valid = original["validation"][0]
                assert valid.n==777078
                acc["full_validation"] = agreement(p,net,valid,torch.arange(valid.n,device="cuda"),batch)
            save(archive,dict(model=model_id,inputs=inputs,metrics=results,accuracy=acc))
        saved = read(archive)
        assert saved["model"]==model_id and saved["inputs"]==inputs
        if name.startswith("U0") and r==3:
            past = next(x for x in old.rows("forgetting") if x["name"]=="L1-"+name[-1] and x["round"]==3)
            assert abs(saved["accuracy"]["full_validation"]-past["full_validation"])<1e-5
        tag = dict(name=name,round=r)
        agreement_rows.append(dict(**tag,**saved["accuracy"],model=model_id,inputs=inputs,reused=reused))
        for source,metrics in saved["metrics"].items():
            for dest,k in ((report,"performance"),(actions,"actions"),(control,"pairs")):
                dest.extend(dict(**tag,source=source,**t) for t in metrics.get(k,[]))
        del net
        gc.collect()
        speed = i/(perf_counter()-start)
        p.update(evaluated=i,speed=speed,remaining_s=(50-i)/speed)
    table("diagnosis",report)
    table("classification",actions)
    table("controls",control)
    table("forgetting",agreement_rows)
    p.update(detail="L1の壁衝突・初回喪失に対する同一盤面診断")
    failures(p,batch)


def failures(p,batch):
    """Single-decision, post hoc cross-scoring of matched L1 failures."""
    from .phase128_run import path
    from .phase121_label import NEXT,TURNS
    out = []
    for l in LABELS:
        guarded(p,0)
        labels,states = [],[]
        for split in ("fixed","new"):
            games = read(path(split,"U0-"+l,"M0"))["rows"]
            for g in games:
                wall = g["end_reason"]=="wall_collision"
                if not wall and not g["losses"]:
                    continue
                for i,b,d,f,h,_,a in replay(g):
                    if wall and i+1==g["steps"]:
                        kind = "wall"
                    elif g["losses"] and i+1==g["losses"][0]:
                        kind = "first"
                    else:
                        continue
                    states.append((b,d,f,h,a))
                    labels.append(dict(split=split,seed=g["seed"],trial=l,step=i+1,kind=kind,
                                       length=len(b),hunger=h,chosen=a,meal=NEXT[b[0]][(d+TURNS[a])%4]==f))
        y,b = probe.pack(states)
        data = train.append_boards(None,y,b)
        for m in ("K2",*ALL):
            net = model(m+"-"+l,3)
            logits = bc.predict(net,data,batch)
            del net
            for tag,v,row in zip(labels,logits,y,strict=True):
                a = int(v.argmax())
                legal = int(row["legal"])
                paths = int(row["tails"])
                if m=="U0":
                    assert a==tag["chosen"]
                pr = np.exp(v-v.max())
                out.append(dict(**tag,method=m,action=a,probability=float(pr[a]/pr.sum()),
                          margin=float(v.max()-np.partition(v,1)[1]),options=legal.bit_count(),
                          exits=paths.bit_count(),safe=bool(legal&(1<<a)),retains=bool(paths&(1<<a))))
    table("matched_failures",out)
