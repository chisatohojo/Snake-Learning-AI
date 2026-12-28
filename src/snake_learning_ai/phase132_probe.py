"""Threshold, ordering, and decision quality on common boards. No intervention."""
from collections import Counter
import numpy as np
from .phase131_probe import binary,ratio
from .phase132_panel import PANEL,PRIOR
from .phase132_data import ROOT,OLD,SEEDS,ALL,BANDS,table
from .phase132 import guarded


def arrays(source):
    return np.load(ROOT/"new.npz" if source=="new" else PANEL/(source+".npz"))


def probe(p):
    import torch
    from .phase121_train import append_boards
    from .phase132_eval import model
    p.stage("evaluation",detail="補助予測の収集",evaluated=0,total_evaluations=180)
    done=0
    for source in (*PRIOR,"new"):
        with arrays(source) as f:
            y,b,mask=f["y"],f["b"],f["mask"]
        data=append_boards(None,y,b,device="cpu")
        for l in SEEDS:
            for method in ALL:
                name=method+"-"+l
                guarded(p)
                dest=ROOT/"predictions"/f"{source}-{name}.npy"
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    net=model(name,device="cpu")
                    with torch.inference_mode():
                        records=[]
                        for ix in np.array_split(np.flatnonzero(mask),int(mask.sum())//256+1):
                            x,_=data.decode(torch.as_tensor(ix))
                            z=net(x) if method=="X0" else torch.cat(net.heads(x),dim=1)
                            records.append(z.numpy())
                    a=np.vstack(records)
                    assert np.isfinite(a).all()
                    tmp=dest.with_suffix(".tmp.npy")
                    np.save(tmp,a)
                    tmp.replace(dest)
                    del net
                done+=1
                p.update(detail=f"{source} {name}",evaluated=done)


def classify(y,prob):
    d=binary(y,prob)
    spec=ratio(d["tn"],d["tn"]+d["fp"])
    ba=(d["recall"]+spec)/2 if spec is not None and d["recall"] is not None else None
    return dict(**d,specificity=spec,balanced=ba)


def labels(legal,paths):
    b=1<<np.arange(3)
    return (legal[:,None]&b)!=0,(paths[:,None]&b)!=0


def ranking(scores,good,bad):
    pairs=good[:,:,None]&bad[:,None,:]
    diff=scores[:,:,None]-scores[:,None,:]
    n=pairs.sum((1,2))
    points=((diff>0)+.5*(diff==0))*pairs
    return points.sum((1,2))/np.maximum(n,1),n


def metadata(sources):
    valid=[]
    for k in sources:
        with arrays(k) as f:
            y=f["y"][f["mask"]]
            valid.append(np.column_stack([y["act"],y["length"],y["legal"],y["tails"],f["meta"][f["mask"],0]]))
    act,n,safe,path,wall=np.vstack(valid).astype("i4").T
    groups={"all":n>0,"wall":wall>0,"inside":wall==0,"safe_mix":(safe>0)&(safe<7),
            "escape_mix":(path>0)&(path!=safe),"lr":(safe==6)&(path>0)&(path!=safe),
            "straight_loss":(safe&1!=0)&(path>0)&(path&1==0)}
    for i,k in enumerate(BANDS):
        groups[f"len{k}"]=(n>=k)&(n<(BANDS[i+1] if i+1<len(BANDS) else 401))
    offset=0
    for k,v in zip(sources,valid):
        groups[k]=(np.arange(len(n))>=offset)&(np.arange(len(n))<offset+len(v))
        offset+=len(v)
    return act,safe,path,groups


def prediction(folder,sources,name):
    return np.vstack([np.load(folder/"predictions"/f"{s}-{name}.npy",mmap_mode="r") for s in sources])


def score_one(name,z,ref,meta,sample):
    act,safe,path,groups=meta
    valid,good=labels(safe,path)
    bad=valid&~good
    a=z[:,:3].argmax(1)
    ref=ref[:,:3].argmax(1)
    u=np.arange(len(a))
    keeper=good[u,a]
    correct=valid[u,a]
    old=good[u,ref]
    mixed=groups["escape_mix"]
    main,_=ranking(z[:,:3],good,bad)
    aux=z.shape[1]>3
    if aux:
        order,n=ranking(z[:,6:],good,bad)
        top=good[u,np.where(valid,z[:,6:],-np.inf).argmax(1)]
    for part,sel in groups.items():
        if not sel.any():
            continue
        g=sel&mixed
        tag=dict(name=name,sample=sample,part=part)
        def count(v):
            return int((sel&v).sum())
        row=dict(n=int(sel.sum()),safe=count(correct),keep=count(keeper),match=count(a==act),
                 reference_safe=count(valid[u,act]),reference_loss=count(bad[u,act]),
                 mixed=int(g.sum()),mixed_keep=count(keeper&g),fixed=count(keeper&~old),
                 worse=count(~keeper&old),safe_fixed=count(correct&~valid[u,ref]),
                 safe_worse=count(~correct&valid[u,ref]),mistake=count(bad[u,a]),
                 teacher_fixed=count((a==act)&(ref!=act)),teacher_worse=count((a!=act)&(ref==act)),
                 mixed_fixed=count(keeper&~old&g),mixed_worse=count(~keeper&old&g),
                 action_rank=ratio(float(main[g].sum()),int(g.sum())))
        if aux:
            row.update(aux_top=count(top&g),rank=ratio(float(order[g].sum()),int(g.sum())),
                       pair_count=int(n[g].sum()),pair_rank=ratio(float((order[g]*n[g]).sum()),int(n[g].sum())),
                       aux_only=count(g&top&~keeper),action_only=count(g&~top&keeper))
        yield "decisions",dict(**tag,**row)
        if not aux or part not in ("all","wall","inside","safe_mix","escape_mix","lr") and not part.startswith("len"):
            continue
        for task in ("safety","keep","loss"):
            if (task=="safety" and part in ("escape_mix","lr")) or (task!="safety" and part=="safe_mix"):
                continue
            for k in range(3):
                ix=sel if task=="safety" else sel&valid[:,k]
                if not ix.any():
                    continue
                truth=(valid if task=="safety" else good if task=="keep" else bad)[ix,k]
                logits=z[ix,(3 if task=="safety" else 6)+k].astype("f8")
                prob=1/(1+np.exp(logits if task=="loss" else -logits))
                key=dict(**tag,target=task,action=k)
                yield "auxiliary",dict(**key,**classify(truth,prob))
                bins=np.minimum(9,(10*prob).astype(int))
                for t in np.unique(bins):
                    mask=bins==t
                    yield "calibration",dict(**key,bin=int(t),n=int(mask.sum()),
                         positive=int(truth[mask].sum()),prediction=float(prob[mask].mean()))


def evaluate_panel(p,prior=False):
    from collections import defaultdict
    data=defaultdict(list)
    progress=0
    for sample,sources in [("old",PRIOR)]+([] if prior else [("new",("new",))]):
        meta=metadata(sources)
        for l in SEEDS:
            folder=OLD if prior else ROOT
            ref=prediction(folder,sources,("Y3-" if prior else "Z0-")+l)
            for m in (("Y3",) if prior else ALL):
                guarded(p)
                name=m+"-"+l
                z=prediction(folder,sources,name)
                for key,row in score_one(name,z,ref,meta,sample):
                    data[key].append(row)
                progress+=1
                p.update(detail=f"{sample} {name} 判断・行動順位・校正",evaluated=progress)
    for k,g in data.items():
        table(("prior_" if prior else "")+k,g)


def scores(p):
    p.stage("aggregation",detail="予測と実行判断の関係",evaluated=0,total_evaluations=60)
    evaluate_panel(p)
