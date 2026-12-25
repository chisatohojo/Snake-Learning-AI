"""Frozen-model spatial diagnostics. Probes never enter the training archive."""
from functools import partial
from statistics import mean
import numpy as np
import torch

from .phase113 import play
from .phase113_search import spaces,spatial,INF,BITS,NEXT
from .phase121_label import replay
from . import phase123_probe as old
from .phase124_controls import controls
from .phase124_run import (ROOT,TRIALS,LABELS,METHODS,model,bc,prev,train,table,guarded,save,read,
                           DEV_COUNTS,COUNTS,PROBE,Policy,roll,rows,prior)


def extra_groups(y,t):
    """One-cell corridors: an empty cell with just two opposite open neighbors."""
    depths,narrow = [],[]
    for b,d,f,h in old.inputs(y,t):
        free = spaces(b)
        distance,_ = spatial(b[0],b[-1],free,f)
        depths.append(distance)
        tight = False
        for i,(n,e,s,w) in enumerate(NEXT):
            if not free & BITS[i]:
                continue
            def open_cell(k):
                return k>=0 and bool(free & BITS[k])
            ns,ew = open_cell(n),open_cell(e)
            if ns!=ew and ns==open_cell(s) and ew==open_cell(w):
                tight = True
                break
        narrow.append(tight)
    for value in (0,1):
        yield "corridor",str(value),np.asarray(narrow)==value
    levels = [0,5,10,20,30,50,INF]
    for a,b in zip(levels,levels[1:]+[INF+1]):
        mask = (np.asarray(depths)>=a)&(np.asarray(depths)<b)
        if mask.any():
            yield "food_distance",str(a),mask


def datasets(p,pool):
    labels,body = train.extra(["diagnostic-"+l for l in "ABC"],prev.old.ROOT)
    assert len(labels)==11346
    dest = ROOT/"probe.json"
    if not dest.exists():
        save(dest,list(pool.map(partial(play,"B2"),PROBE)))
    pool.shutdown()
    games = read(dest)
    assert [g["seed"] for g in games]==list(PROBE)
    guarded(p,1000)
    candidates = [(b,d,f,h,a) for g in games for i,b,d,f,h,free,a in replay(g) if i%20==0]
    heldout = old.unseen(candidates)
    table("probe",[dict(sampled=len(candidates),heldout=len(heldout),removed=len(candidates)-len(heldout))])
    sources = {}
    for key,(y,t) in (("D2",(labels,body)),("B2",old.pack(heldout))):
        parts = list(old.groups(y,t,key))+list(extra_groups(y,t))
        sources[key] = (train.append_boards(None,y,t),y,parts)
    pairs = {}
    for key,records in controls():
        y,t = old.pack(records)
        pairs[key] = train.append_boards(None,y,t),y
    return sources,pairs


def control_result(y,pred):
    actions = pred.reshape(-1,2)
    correct = actions==y["act"].reshape(-1,2)
    switch = int(np.count_nonzero(actions[:,0]!=actions[:,1]))
    both = int(correct.all(1).sum())
    return dict(pairs=len(actions),switch=switch,both=both,one=int((correct.sum(1)==1).sum()),
                neither=int((~correct.any(1)).sum()),keep=float(correct.mean()),both_rate=both/len(actions),
                collision=int((actions==0).sum()))


def jacobian(net,x,method):
    if method=="K0":
        return old.gradients(net,x)
    # Present the sequential pre-ReLU Conv4 output at index 6, as in Phase 12.3.
    class Repeat(torch.nn.Module):
        def forward(self,h):
            for i in range(4):
                h,_ = net.step(h,i)
            return h
    layers = [*net.front,Repeat(),torch.nn.Identity(),*net.back]
    wrapped = torch.nn.Sequential(*layers)
    return old.gradients(wrapped,x)


def features(net,x,k):
    """Return decision logits, raw intermediate states and increments for a small batch."""
    h = net.front(x)
    yield h,None,net.back(h)
    for i in range(k):
        h,r = net.step(h,i)
        yield h,r,net.back(h)


@torch.inference_mode()
def trace(net,data,limit):
    chunks = []
    for ids in torch.arange(data.n,device=data.device).split(512):
        x = data.decode(ids)[0]
        frames = []
        h0 = prev_h = delta = None
        for h,r,logits in features(net,x,limit):
            norm = h.flatten(1).norm(dim=1)
            zero = torch.zeros_like(norm)
            if h0 is None:
                h0 = norm
            dif = h-prev_h if r is not None else None
            change = dif.flatten(1).norm(dim=1) if r is not None else zero
            frac = change/prev_h.flatten(1).norm(dim=1).clamp_min(1e-12) if r is not None else zero
            cosine = torch.cosine_similarity(dif.flatten(1),delta.flatten(1)) if delta is not None else zero
            stats = torch.stack([norm,change,frac,(h>0).float().mean((1,2,3)),
                r.flatten(1).norm(dim=1) if r is not None else zero,cosine,norm/h0.clamp_min(1e-12)],1)
            frames.append(torch.cat([stats,logits,logits.softmax(1)],1))
            delta,prev_h = dif,h
        chunks.append(torch.stack(frames).cpu().numpy())
    data = np.concatenate(chunks,axis=1)
    assert np.isfinite(data).all()
    return data


def dynamics(z,y):
    """Every iteration including steps omitted from the policy sweep."""
    actions = z[:,:,7:10].argmax(2)
    correct = actions==y["act"]
    for i,a in enumerate(actions):
        h = z[i]
        prev_i = max(0,i-1)
        base = correct[prev_i]
        yield dict(iteration=i,n=len(a),norm=float(h[:,0].mean()),step=float(h[:,1].mean()),
                   relative=float(h[:,2].mean()),activation=float(h[:,3].mean()),residual=float(h[:,4].mean()),
                   cosine=float(h[:,5].mean()) if i>=2 else None,opposed=float((h[:,5]<0).mean()) if i>=2 else None,
                   small=float((h[:,2]<.01).mean()) if i else None,amplified=float((h[:,6]>10).mean()),
                   growth=float(h[:,6].mean()),peak_growth=float(h[:,6].max()),accuracy=float(correct[i].mean()),
                   changed=float((a!=actions[prev_i]).mean()),different_from_four=float((a!=actions[4]).mean()),
                   fixed=int((correct[i]&~base).sum()),broken=int((~correct[i]&base).sum()),
                   better_than_four=int((correct[i]&~correct[4]).sum()),worse_than_four=int((~correct[i]&correct[4]).sum()),
                   **{k:float(h[:,j].mean()) for j,k in enumerate(("z0","z1","z2","p0","p1","p2"),7)})


def dev_sweep(p):
    # These out-of-distribution settings are never used on the fixed or new seeds.
    summary = []
    p.stage("evaluation",detail="開発専用・反復回数の診断",evaluated=0,total_evaluations=2500)
    for name,seed in TRIALS:
        net = model(name,8)
        for i in DEV_COUNTS if name.startswith("K1") else range(5):
            net.iterations = i
            tag = f"{name} 開発 M0 {i}回"
            guarded(p)
            if i==4:
                result = next(r for r in rows("development") if r["name"]==name and r["block"]==8)
                score,life = result["score"],result["steps"]
            else:
                dest = ROOT/"sweep"/f"{name}-{i}.json"
                if not dest.exists():
                    save(dest,roll(Policy(net),bc.DEV,"M0",p,tag,measure=False))
                episodes = read(dest)["rows"]
                assert [x["seed"] for x in episodes]==list(bc.DEV)
                score,life = (mean(r[k] for r in episodes) for k in ("food_eaten","steps"))
            summary.append(dict(name=name,seed=seed,iteration=i,formal=i==4,score=score,life=life))
            p.update(trial=name,detail=tag,evaluated=len(summary)*50,score=score)
    table("iteration_dev",summary)


def diagnostic(p,pool):
    p.stage("evaluation",detail="未使用B2盤面・全方向の遠方対照",evaluated=0,total_evaluations=30)
    sources,pairs = datasets(p,pool)
    points = sources["D2"][0].decode(torch.arange(256,device="cuda"))[0]
    (ROOT/"trace").mkdir(exist_ok=True)
    performance,controls_out,changes,sensitivity,maps = [],[],[],[],[]
    for j,method in enumerate(METHODS):
        for letter in LABELS:
            name = method+"-"+letter
            for stage,block in enumerate((5,8),1):
                guarded(p)
                key = dict(name=name,stage=stage)
                net = model(name,block)
                tag = f"{name} 第{stage}段階 連結性・特徴量"
                p.update(trial=name,detail=tag)
                limit = 16 if method=="K1" and stage==2 else 4
                counts = (None,) if method=="K0" else COUNTS if limit==16 else range(5)
                for source,(data,y,parts) in sources.items():
                    pred = bc.predict(net,data).argmax(1)
                    if method!="K0":
                        z = trace(net,data,limit)
                        assert np.array_equal(pred,z[4,:,7:10].argmax(1))
                        changes.extend(dict(**key,source=source,**row) for row in dynamics(z,y))
                        if source=="D2":
                            np.save(ROOT/"trace"/f"{name}-{stage}.npy",z)
                    for i in counts:
                        formal = i in (None,4)
                        actions = pred if formal else z[i,:,7:10].argmax(1)
                        groups = parts if formal else [q for q in parts if q[0]=="total"]
                        performance.extend(dict(**key,iteration=i,formal=formal,source=source,**r)
                                           for r in old.performance(y,actions,groups))
                for task,(data,y) in pairs.items():
                    if method!="K0":
                        z = trace(net,data,limit)
                    for i in counts:
                        pred = bc.predict(net,data).argmax(1) if i is None else z[i,:,7:10].argmax(1)
                        result = control_result(y,pred)
                        if task=="original" and method=="K0":
                            orig = next(r for r in prior("controls") if r["name"]=="N0-"+letter and r["stage"]==stage)
                            assert all(orig[k]==result[k] for k in ("both","switch","collision"))
                        controls_out.append(dict(**key,iteration=i,formal=i in (None,4),set=task,**result))
                for values,heat in jacobian(net,points,method):
                    sensitivity.append(dict(**key,**values))
                    maps.append(dict(**key,output=values["output"],values=heat.tolist()))
                p.update(evaluated=len(maps)//2)
    for k,result in [("diagnostic",performance),("controls",controls_out),("sensitivity",sensitivity),
                     ("gradients",maps),("dynamics",changes)]:
        table(k,result)
    dev_sweep(p)
