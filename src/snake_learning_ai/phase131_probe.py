"""Shared X0 holdouts, action-conditional auxiliary validation and policy changes."""
import numpy as np
from .phase131_data import ROOT,MAPS,SEEDS,ALL,table
from .phase131 import guarded

SOURCES=("K2","D2","B2","L1","U2")
PANEL=MAPS.parent/"heldout"


def probe(p):
    import torch
    from .phase121_train import append_boards
    from .phase131_eval import model
    p.stage("evaluation",detail="独立診断盤面の3行動予測",evaluated=0,total_evaluations=125)
    done=0
    for source in SOURCES:
        with np.load(PANEL/(source+".npz")) as f:
            y,b,mask=f["y"],f["b"],f["mask"]
        data=append_boards(None,y,b)
        for l in SEEDS:
            for method in ALL:
                name=method+"-"+l
                guarded(p)
                dest=ROOT/"predictions"/f"{source}-{name}.npy"
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    net=model(name)
                    with torch.inference_mode():
                        records=[]
                        for ix in np.array_split(np.flatnonzero(mask),int(mask.sum())//256+1):
                            x,_=data.decode(torch.as_tensor(ix,device="cuda"))
                            z=net(x) if method=="X0" else torch.cat(net.heads(x),dim=1)
                            records.append(z.cpu().numpy())
                    a=np.vstack(records)
                    assert np.isfinite(a).all()
                    tmp=dest.with_suffix(".tmp.npy")
                    np.save(tmp,a)
                    tmp.replace(dest)
                    del net
                done+=1
                p.update(detail=f"{source} {name}",evaluated=done)


def ratio(a,b):
    return float(a/b) if b else None


def binary(y,prob):
    """Tie-aware ROC and noninterpolated area under the precision-recall steps."""
    n=len(y)
    tp,fp,fn,tn=[int(v.sum()) for v in (y&(prob>=.5),~y&(prob>=.5),y&(prob<.5),~y&(prob<.5))]
    positives=tp+fn
    order=np.argsort(-prob)
    t=np.flatnonzero(np.r_[np.diff(prob[order])!=0,True])
    hit=np.cumsum(y[order])[t]
    miss=t+1-hit
    roc=ap=None
    if 0<positives<n:
        roc=float(np.dot(np.diff(np.r_[0,miss]),hit+np.r_[0,hit[:-1]])/(2*positives*(n-positives)))
        ap=float(np.dot(np.diff(np.r_[0,hit]),hit/(t+1))/positives)
    return dict(n=n,tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,positives),
        f1=ratio(2*tp,2*tp+fn+fp),roc=roc,pr=ap,brier=float(np.mean((prob-y)**2)))


def scores(p):
    p.stage("aggregation",detail="独立検証・校正と行動訂正",evaluated=0,total_evaluations=25)
    valid=[]
    for k in SOURCES:
        with np.load(PANEL/(k+".npz")) as f:
            y=f["y"][f["mask"]]
            valid.append(np.column_stack([y["act"],y["length"],y["legal"],y["tails"],f["meta"][f["mask"],0]]))
    act,n,safe,path,wall=np.vstack(valid).astype("i4").T
    agg=[]
    change=[]
    cal=[]
    def predict(key):
        return np.vstack([np.load(ROOT/"predictions"/f"{s}-{key}.npy") for s in SOURCES])
    for j,l in enumerate(SEEDS):
        zero=predict("Y0-"+l)[:,:3].argmax(1)
        x0=predict("X0-"+l).argmax(1)
        for k,method in enumerate(ALL):
            name=method+"-"+l
            p.update(detail=name+" 混同行列・行動訂正",evaluated=j*5+k+1)
            z=predict(name)
            a=z[:,:3].argmax(1)
            masks={"all":n>0,"wall":wall>0,"inside":wall==0,"under50":n<50,"70s":(n>=70)&(n<80),
                   "safe_mix":(safe>0)&(safe<7),"escape_mix":(path>0)&(path!=safe)}
            for s,arr in zip(SOURCES,valid):
                i=SOURCES.index(s)
                begin=sum(len(v) for v in valid[:i])
                masks[s]=(np.arange(len(n))>=begin)&(np.arange(len(n))<begin+len(arr))
            for target,labels in (("teacher",act),("safe",safe),("escape",path)):
                def right(b):
                    return b==act if target=="teacher" else labels&(1<<b)!=0
                ok=right(a)
                for base,b in (("X0",x0),("Y0",zero)):
                    old=right(b)
                    for part,sel in masks.items():
                        change.append(dict(name=name,base=base,part=part,target=target,n=int(sel.sum()),
                            correct=int((ok&sel).sum()),fixed=int((ok&~old&sel).sum()),
                            worse=int((~ok&old&sel).sum()),switched=int(((a!=b)&sel).sum())))
                if target=="teacher" or k==0:
                    continue
                off=3 if target=="safe" else 6
                for action in range(3):
                    guard=(safe&(1<<action))!=0 if off==6 else n>0
                    for part in ("all",target+"_mix"):
                        sel=masks[part]&guard
                        truth=labels[sel]&(1<<action)!=0
                        prob=1/(1+np.exp(-z[sel,off+action].astype("f8")))
                        tag=dict(name=name,target=target,part=part,action=action)
                        agg.append(dict(**tag,**binary(truth,prob)))
                        bins=np.minimum(9,(10*prob).astype(int))
                        for t in range(10):
                            v=bins==t
                            cal.append(dict(**tag,bin=t,n=int(v.sum()),positive=int(truth[v].sum()),
                                       prediction=float(prob[v].mean()) if v.any() else None))
            guarded(p)
    table("auxiliary",agg)
    table("corrections",change)
    table("calibration",cal)
