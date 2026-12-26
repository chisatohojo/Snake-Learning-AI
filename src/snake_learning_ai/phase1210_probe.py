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
from .phase128_probe import score
from .phase1210_run import (ROOT,prev,old,bc,train,read,save,table,rows,guarded,model,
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
    sets["L1"] = train.extra(l1_keys,prev.ROOT)
    u2_keys = ["U2-"+l for l in LABELS]
    sets["U2"] = train.extra(u2_keys,ROOT)
    archived = {"L1":load_flags(l1_keys),"U2":load_flags(u2_keys,ROOT)}
    for key,pairs in controls():
        sets[key] = probe.pack(pairs)
    p.update(detail="全診断入力と訓練候補の完全照合")
    observed = {s for y,b in sets.values() for s in probe.inputs(y,b)}
    clean = {t[:4] for t in probe.unseen([(*k,0) for k in observed])}
    for letter in LABELS:
        guarded(p,0)
        clean.difference_update(probe.inputs(*train.extra(archives(letter,3),old.old.ROOT)))
        from .phase128_mix import fresh
        for method in ("U2","U3"):
            clean.difference_update(probe.inputs(*fresh(method+"-"+letter,3)))
        from .phase1210_mix import collection
        for m in ("W2","W3"):
            keys2 = [collection(m+"-"+letter,j) for j in (1,2,3)]
            clean.difference_update(probe.inputs(*train.extra(keys2,ROOT)))
    games = [g for k in keys for g in read(old.old.ROOT/"collections"/k/"roll.json")["rows"]]
    assert len(games)==640
    flags = diagnostic_sites(games)
    sources,overlap = {},[]
    for key,(y,b) in sets.items():
        guarded(p,0)
        p.update(detail=key+" 層別診断の確定")
        mask = np.array([s in clean for s in probe.inputs(y,b)])
        parts = []
        if key in ("K2","D2","B2","L1","U2"):
            parts.extend(groups(y,b,key,clean,flags))
            length = np.array([spatial(body[0],body[-1],spaces(body),f)[0]
                               for body,d,f,h in probe.inputs(y,b)])
            for lo,hi in ((0,10),(10,20),(20,30),(30,50),(50,INF),(INF,INF+1)):
                sl = (length>=lo)&(length<hi)
                parts.extend([("food_distance",str(lo),sl),("heldout_food_distance",str(lo),sl&mask)])
            if key in archived:
                new_flags = archived[key]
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
    # Freeze a common panel from the first eligible novel episode sites, before
    # examining any prediction or branch outcome.
    y,b = sets["U2"]
    from .phase129_plan import classes
    from .phase129 import ROOT as old_root
    baseline = read(old_root/"common.json")
    seen = {(x["seed"],x["at"]) for x in baseline}
    support = [dict(seed=int(x["seed"]),at=int(x["step"])-1,heldout=bool(v)) for x,v in
               zip(sets["L1"][0],sources["L1"][2]) if (int(x["seed"]),int(x["step"])-1) in seen]
    assert len(support)==200
    table("common_overlap",support)
    chosen = []
    visited = set()
    for l,k in zip(LABELS,u2_keys):
        ids = read(prev.archive(k,ROOT)/"seeds.json")
        candidates = np.flatnonzero(sources["U2"][2]&classes(y)[0]&np.isin(y["seed"],ids))
        for i in candidates:
            if int(y[i]["seed"]) in visited:
                continue
            visited.add(int(y[i]["seed"]))
            chosen.append(dict(letter=l,seed=int(y[i]["seed"]),at=int(y[i]["step"])-1,
                   teacher=int(y[i]["act"]),collected=int(y[i]["student"])))
            if sum(x["letter"]==l for x in chosen)==40:
                break
    assert len(chosen)==200
    save(ROOT/"common.json",chosen,lock=True)
    return sources,overlap


@torch.inference_mode()
def agreement(p,net,data,ids,batch):
    total = torch.zeros((),dtype=torch.int64,device="cuda")
    for i,sl in enumerate(ids.split(batch)):
        if i%128==0:
            guarded(p)
        x,y = data.decode(sl)
        total += (net(x).argmax(1)==y).sum()
    return total.item()/len(ids)


def original_data(p):
    original = {}
    for rec in prev.rows("samples"):
        key = rec["source"]
        guarded(p,800)
        a,off = bc.dataset(bc.TRAIN if key=="training" else bc.VALID)
        ix = np.load(prev.ROOT/(key+".npy"))
        assert rec["data"]==digest(a) and rec["ids"]==digest(ix)
        if key=="training":
            # Only the fixed 100k probe is ever evaluated on this split.
            board = bc.Boards(a,off,"cpu")
            m = board.meta[ix].numpy().copy()
            h = board.heads.numpy()
            del board
            x = object.__new__(bc.Boards)
            x.device = "cuda"
            x.index = torch.arange(400,device=x.device)
            x.directions = torch.eye(4,device=x.device)
            x.levels = torch.from_numpy(np.arange(401,dtype=np.float32)/400).cuda()
            x.heads = torch.empty(len(m)*400,device=x.device,dtype=torch.int16)
            for j in range(0,len(m),1024):
                values = h[m[j:j+1024,0,None]+np.arange(-399,1)]
                x.heads[j*400:(j+1024)*400].copy_(torch.from_numpy(values.ravel().astype(np.int16)))
            m[:,0] = np.arange(399,len(m)*400,400)
            x.meta = torch.from_numpy(m).cuda()
            x.n = len(m)
            original[key] = x,torch.arange(len(m),device=x.device)
            del h
        else:
            original[key] = bc.Boards(a,off,"cuda"),torch.from_numpy(ix).cuda()
        del a,off
    return original


def diagnostic(p):
    p.stage("evaluation",detail="独立入力・層別診断の復元",evaluated=0,total_evaluations=50)
    sources,overlap = held_out(p)
    original = original_data(p)
    batch = rows("design")["diagnostic_batch"]
    tasks = [(m+"-"+l,r) for l in LABELS for m in ALL for r in ((3,) if m=="W0" else (1,2,3))]
    report,actions,control,agreement_rows = [],[],[],[]
    inputs = sha256(str((overlap,prev.rows("samples"),batch)).encode()).hexdigest()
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
        if name.startswith("W0") and r==3:
            past = next(x for x in prev.rows("forgetting") if x["name"]=="U2-"+name[-1] and x["round"]==3)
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


def change(y,before,after,use):
    z = after.astype(np.float64)
    log_probs = z-np.logaddexp.reduce(z,axis=1)[:,None]
    pred = z.argmax(1)
    prob = np.exp(log_probs)
    true = y["act"]
    ok = pred==true
    high = (~ok)&(prob.max(1)>=.9)
    def routes(action):
        return (y["tails"]&(1<<action))!=0
    def dropped(action):
        return ((y["legal"]&(1<<action))!=0)&~routes(action)
    pre = before.argmax(1)
    pre_p = np.exp(before-before.max(1,keepdims=True))
    was = (pre!=true)&(1/pre_p.sum(1)>=.9)
    n = int(use.sum())
    def count(v):
        return int(np.count_nonzero(use&v))
    return dict(n=n,agree=count(ok),accuracy=count(ok)/n,
        retained=count(routes(pred)),retention=count(routes(pred))/n,
        dropped_before=count(dropped(pre)),kept_before=count(routes(pre)),
        corrected=count(dropped(pre)&routes(pred)),worse=count(routes(pre)&dropped(pred)),
        other_keep=count((~ok)&routes(pred)),to_other_keep=count((pre!=pred)&~ok&routes(pred)),
        high_error=count(high),new_high=count(high&~was),
        unsafe=count((y["legal"]&(1<<pred))==0),changed=count(pre!=pred),
        collection_diff=count(y["student"]!=pred),
        confidence=float(prob.max(1)[use].mean()),
        p_teacher=float(prob[np.arange(len(y)),true][use].mean()),
        ce=float(-log_probs[np.arange(len(y)),true][use].mean()))


def decision_change(y,before,after,use):
    meta = change(y,before,after,use)
    a,b = before.argmax(1),after.argmax(1)
    correct,updated = (a==y["act"]),(b==y["act"])
    safe,legal = (y["legal"]&(1<<a))!=0,(y["legal"]&(1<<b))!=0
    held,kept = (y["tails"]&(1<<a))!=0,(y["tails"]&(1<<b))!=0
    def count(x):
        return int(np.count_nonzero(use&x))
    return dict(**meta,other_path=count(held&kept&(a!=b)),unsafe_safe=count(~safe&legal),
        safe_unsafe=count(safe&~legal),right=count(~correct&updated),wrong=count(correct&~updated),
        net_teacher=count(updated)-count(correct),net_safe=count(legal)-count(safe),
        net_paths=count(kept)-count(held),net_drop_keep=meta["corrected"]-meta["worse"])


def correction(p):
    p.stage("evaluation",detail="同一診断入力でU2からの改善・悪化を分離",evaluated=0,total_evaluations=45)
    sources,_ = held_out(p)
    batch = rows("design")["diagnostic_batch"]
    output = []
    start = perf_counter()
    done = 0
    for l in LABELS:
        initial = model("W0-"+l,3)
        base = {k:bc.predict(initial,v[0],batch) for k,v in sources.items() if v[3]}
        del initial
        for m in ALL[1:]:
            name = m+"-"+l
            for r in range(1,4):
                guarded(p)
                net = model(name,r)
                for k,prior in base.items():
                    data,y,mask,parts = sources[k]
                    after = bc.predict(net,data,batch)
                    for axis,level,ix in parts:
                        if axis in ("heldout_decision","heldout_total","heldout_band"):
                            output.append(dict(name=name,round=r,source=k,axis=axis,band=level,
                                               **decision_change(y,prior,after,ix)))
                del net
                done += 1
                speed = done/(perf_counter()-start)
                p.update(detail=f"{name} R{r} 訂正・悪化・過信",evaluated=done,speed=speed,remaining_s=(45-done)/speed)
        torch.cuda.empty_cache()
    table("correction",output)
