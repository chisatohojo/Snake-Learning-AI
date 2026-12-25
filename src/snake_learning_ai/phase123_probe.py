"""Held-out diagnostics. None of these observations enter either training stage."""
from functools import partial

import numpy as np
import torch

from .phase113 import play
from .phase113_search import spaces,spatial,INF,BITS
from .phase906_space import static
from .phase121_label import FIELDS,masks,replay
from .phase123_data import inputs,PROBE,assemble
from .phase123_run import (ROOT,TRIALS,model,bc,old,train,table,guarded,save,read,BANDS)


def matched():
    """Wall-to-wall snake. Only the last ten rows change, including the side of the tail."""
    for x in range(5,15):
        wall = tuple(x+20*i for i in range(20))
        for width in range(3,min(x,19-x)+1):
            for rise in range(1,10):
                for food in (61,118,162):
                    for side in (-1,1):
                        across = tuple(380+x+t*side for t in range(1,width+1))
                        up = tuple(across[-1]-20*t for t in range(1,rise+1))
                        b = wall+across+up
                        legal,tails = masks(b,0,food,spaces(b))
                        assert legal==6 and tails==(2 if side<0 else 4)
                        yield b,0,food,0,1 if side<0 else 2


def pack(records):
    rows = np.zeros(len(records),dtype=FIELDS)
    coords = []
    for r,(body,face,food,hunger,act) in zip(rows,records,strict=True):
        assert food not in body
        r["length"],r["face"],r["food"],r["hunger"],r["act"] = len(body),face,food,hunger,act
        r["legal"],r["tails"] = masks(body,face,food,spaces(body))
        coords.extend(reversed(body))
    return rows,np.asarray(coords,dtype=np.uint16)


def unseen(records):
    """Disjoint seeds alone do not rule out identical early-game observations."""
    positions = {t[:4] for t in records}
    extra,coords = assemble()
    positions.difference_update(inputs(extra,coords))
    del extra,coords
    original,offsets = bc.dataset(bc.TRAIN)
    keys = np.fromiter((hash(s[:3]) for s in positions),dtype=np.int64)
    for j in np.flatnonzero(np.isin(original["key"],keys,kind="sort")):
        row = original[j]
        start = offsets[np.searchsorted(offsets,j,side="right")-1]
        length = int(row["length"])
        b = tuple((original["head"][max(start,j-length+1):j+1][::-1].tolist()+[209,208])[:length])
        positions.discard((b,int(row["face"]),int(row["food"]),int(row["hunger"])))
    return [t for t in records if t[:4] in positions]


def describe(b,d,f,h):
    space = static(b,d,f)
    dx = abs(b[0]%20-b[-1]%20)
    dy = abs(b[0]//20-b[-1]//20)
    turns = sum(u+w!=2*v for u,v,w in zip(b,b[1:],b[2:]))
    dist = spatial(b[0],b[-1],spaces(b)|BITS[b[-1]],b[-1])[0]
    assert (dist!=INF)==space["tail"]
    return dx+dy,turns/(len(b)-2),space["components"],int(space["food"]),dist


def groups(rows,body,source):
    all_rows = np.ones(len(rows),bool)
    keep = rows["tails"]!=0
    actionable = keep & (rows["tails"]!=rows["legal"])
    yield "total","all",all_rows
    yield "total","mixed_safe",actionable
    if source=="D2":
        bit = 1<<rows["student"]
        loss = keep & ((bit & rows["legal"])!=0) & ((bit & rows["tails"])==0)
        assert loss.sum()==514
        yield "total","avoidable_loss",loss
        yield "total","loss_window",rows["group"]==0
    measures = np.array([describe(*state) for state in inputs(rows,body)]).T
    for key,values,bins in (("length",rows["length"],BANDS),("manhattan",measures[0],(0,5,10,15,20)),
                            ("turn_density",measures[1],(0,.1,.2,.3,.4,.5)),
                            ("components",measures[2],(1,2,3,4,5)),("food_path",measures[3],(0,1)),
                            ("tail_distance",measures[4],(0,5,10,20,30,50,INF))):
        for a,b in zip(bins,(*bins[1:],float("inf"))):
            mask = (values>=a)&(values<b)
            if mask.any():
                yield key,str(a),mask


def performance(rows,pred,parts):
    same = pred==rows["act"]
    possible = rows["tails"]!=0
    preserved = ((1<<pred)&rows["tails"])!=0
    teacher = ((1<<rows["act"])&rows["tails"])!=0
    for axis,band,mask in parts:
        n = int(mask.sum())
        opp = int((mask & possible).sum())
        kept = int((mask & preserved).sum())
        yield dict(axis=axis,band=band,n=n,agree=int((mask & same).sum()),possible=opp,kept=kept,
                   accuracy=float(same[mask].mean()),retention=kept/opp if opp else None,
                   teacher_kept=int((mask & teacher).sum()),other_kept=int((mask & preserved & ~same).sum()))


def gradients(net,x):
    """Effective fields of the action margin and of the central Conv4 feature vector."""
    x = x.detach().clone().requires_grad_(True)
    h = net[:7](x)
    y = net[7:](h)
    best = y.topk(2,dim=1).values
    centers = x[:,0].flatten(1).argmax(1).cpu().numpy()
    yy,xx = np.indices((20,20))
    distance = np.maximum(abs(xx-centers[:,None,None]%20),abs(yy-centers[:,None,None]//20))
    for key,target in [("margin",best[:,0]-best[:,1]),("conv4",h[:,:,2,2].square().sum(1))]:
        grad = torch.autograd.grad(target.sum(),x,retain_graph=key=="margin")[0]
        magnitude = grad.abs().sum(1).cpu().numpy()
        assert np.isfinite(magnitude).all()
        total = magnitude.sum((1,2),keepdims=True)
        share = magnitude/np.maximum(total,1e-30)
        result = dict(output=key,n=len(x),zero=int((total==0).sum()),mean_l1=float(total.mean()))
        for region,mask in [("near",distance<=4),("far",distance>=10)]:
            result[region] = float(share[mask].sum()/len(x))
            result[region+"_cell"] = float(share[mask].mean())
        yield result,share.mean(0)


def diagnostic(p,pool):
    p.stage("evaluation",detail="独立診断・B2未使用環境と対照盤面",evaluated=0,total_evaluations=30)
    labels,body = train.extra(["diagnostic-"+l for l in "ABC"],old.ROOT)
    probe = ROOT/"probe.json"
    if not probe.exists():
        save(probe,list(pool.map(partial(play,"B2"),PROBE)))
    pool.shutdown()
    games = read(probe)
    assert [g["seed"] for g in games]==list(PROBE)
    guarded(p,1024)
    candidates = [(b,d,f,h,a) for g in games for i,b,d,f,h,free,a in replay(g) if i%20==0]
    heldout = unseen(candidates)
    fresh = pack(heldout)
    table("unseen",[dict(episodes=len(games),sampled=len(candidates),retained=len(heldout),
                         train_matches=len(candidates)-len(heldout))])
    sources = {}
    for source,(y,t) in (("D2",(labels,body)),("B2",fresh)):
        sources[source] = (train.append_boards(None,y,t),y,list(groups(y,t,source)))
    controlled,c = pack(list(matched()))
    boards = train.append_boards(None,controlled,c)
    points = sources["D2"][0].decode(torch.arange(256,device="cuda"))[0]
    rows,pairs,sensitivity,maps = [],[],[],[]
    for name,seed in TRIALS:
        for block in (5,8):
            guarded(p)
            key = dict(name=name,stage=1 if block==5 else 2)
            p.update(detail=f"{name} 独立診断・勾配 第{key['stage']}段階")
            net = model(name,block)
            for source,(data,y,parts) in sources.items():
                pred = bc.predict(net,data).argmax(1)
                rows.extend(dict(**key,source=source,**r) for r in performance(y,pred,parts))
            actions = bc.predict(net,boards).argmax(1).reshape(-1,2)
            correct = actions==controlled["act"].reshape(-1,2)
            pairs.append(dict(**key,pairs=len(actions),switch=int(np.count_nonzero(actions[:,0]!=actions[:,1])),
                              both=int(correct.all(1).sum()),one=int((correct.sum(1)==1).sum()),
                              neither=int((~correct.any(1)).sum()),keep=float(correct.mean()),
                              collision=int((actions==0).sum())))
            for values,heat in gradients(net,points):
                sensitivity.append(dict(**key,**values))
                maps.append(dict(**key,output=values["output"],values=heat.tolist()))
            p.update(evaluated=len(pairs))
    for k,result in [("diagnostic",rows),("controls",pairs),("sensitivity",sensitivity),("gradients",maps)]:
        table(k,result)
