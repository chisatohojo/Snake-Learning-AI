"""Read-only intervention and spatial sensitivity diagnostics."""
from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
from .phase1210_probe import decision_change,control_result,train,bc
from .phase130_tasks import ROOT,SEEDS,BANDS,MARKS,table,guarded,read
from .phase130_panel import REAL,PAIRS,PANEL
from .phase130_model import inspect
from .phase130_eval import run_games,model
from .phase130_analysis import reference
from .phase113 import save


def disabled(net,index):
    assert index in (4,5) and net.iterations==6
    clone=deepcopy(net)
    with torch.no_grad():
        clone.blocks[index].weight.zero_()
        clone.blocks[index].bias.zero_()
    return clone


def slices(y,meta):
    wall,split,tail,food,head,end,d=meta.T
    yield "all","all",np.ones(len(y),bool)
    for tag,ind in (("wall",wall),("partition",split),("tail",tail),("food",food)):
        for value in (0,1):
            yield tag,str(value),ind==value
    for l,h in zip(BANDS,(*BANDS[1:],401)):
        yield "length",str(l),(l<=y["length"])&(y["length"]<h)
    for l,h in zip((0,5,10,15,20),(5,10,15,20,40)):
        yield "distance",str(l),(l<=d)&(d<h)
    yield "choice","mixed",(y["tails"]>0)&(y["tails"]!=y["legal"])
    yield "choice","possible",y["tails"]>0


def decisions(y,x,z,mask):
    base=decision_change(y,x,z,mask)
    a,b=x.argmax(1),z.argmax(1)
    ka=(y["tails"]&(1<<a))!=0
    kb=(y["tails"]&(1<<b))!=0
    def count(m):
        return int(np.count_nonzero(m&mask))
    return dict(**base,both_keep=count(ka&kb),both_fail=count(~ka&~kb),
        save_path=count(~ka&kb),lose_path=count(ka&~kb),old_correct=count(a==y["act"]),
        possible=count(y["tails"]>0),old_safe=count((y["legal"]&(1<<a))!=0))


def maps(net,data,ix):
    x,y=data.decode(torch.as_tensor(ix,dtype=torch.long,device="cuda"))
    # Backpropagation for visualization only, on an isolated fp32 CPU copy.
    with torch.no_grad():
        expected=torch.cat([net(z).cpu() for z in x.split(64)])
    x,y=x.cpu(),y.cpu()
    net=deepcopy(net).cpu()
    x.requires_grad_()
    actual,blocks=inspect(net,x,y)
    torch.testing.assert_close(actual,expected,atol=.001,rtol=.0001)
    net.zero_grad(set_to_none=True)
    x.grad=None
    h=net.features(x)
    final=net.back[:2](h)
    logits=net.back[2:](final)
    logits.max(1).values.sum().backward()
    with torch.no_grad():
        spatial=x.grad[:,[0,1,2,7]].abs().sum(1)
        spatial/=spatial.sum((1,2),keepdim=True).clamp_min(1e-15)
        v=final.square().mean(1).sqrt()
        pos=x[:,0].flatten(1).argmax(1)
        r=torch.arange(400,device=x.device)
        dist=torch.maximum((pos[:,None]//20-r//20).abs(),(pos[:,None]%20-r%20).abs())
        remote=(spatial.flatten(1)*(dist>4)).sum(1)
        assert torch.isfinite(spatial).all() and torch.isfinite(v).all()
        block=net.blocks
        return blocks,dict(n=len(x),remote=remote.mean().item(),grad=spatial.mean(0).tolist(),
                  feature=v.mean(0).tolist(),remote_each=remote.tolist(),
                  sample_grad=spatial[0].tolist(),sample_feature=v[0].tolist(),
                  last_gap=(block[-1].weight-block[-2].weight).norm().item())


def probe(p):
    p.stage("evaluation",detail="独立診断・追加層無効化",total_evaluations=40,evaluated=0)
    start=perf_counter()
    report,controls,ablation,dev,blocks,images=[],[],[],[],[],[]
    stamp=0
    for source in ("U2",*REAL[:-1],*PAIRS):
        with np.load(PANEL/(source+".npz")) as f:
            y,b,mask,meta=[f[k] for k in ("y","b","mask","meta")]
        data=train.append_boards(None,y,b)
        panels=list(slices(y,meta))
        ix=np.flatnonzero(mask)[:256]
        for l in SEEDS:
            guarded(p)
            tag=dict(source=source,letter=l)
            cache=ROOT/"probe"/f"{source}-{l}.json"
            artifacts=(report,controls,ablation,dev,blocks,images)
            if cache.exists():
                for dst,src in zip(artifacts,read(cache),strict=True):
                    dst.extend(src)
                stamp+=1
                p.update(evaluated=stamp)
                continue
            cursor=list(map(len,artifacts))
            pred=[]
            for m in ("X0","X1"):
                name=m+"-"+l
                p.update(trial=name,detail=f"{name} {source} 特徴量・退路診断")
                net=model(name,17)
                pred.append(bc.predict(net,data,256))
                if source in PAIRS:
                    assert mask.all()
                    ok=control_result(y,pred[-1].argmax(1))
                    assert ((1<<y["act"])==y["tails"]).all()
                    tails=meta[:,5].reshape(-1,2)
                    diff=tails[:,0]!=tails[:,1]
                    a=pred[-1].argmax(1).reshape(-1,2)
                    controls.append(dict(**tag,method=m,**ok,tail_diff=int(diff.sum()),
                                    switched_tail=int((diff&(a[:,0]!=a[:,1])).sum())))
                if source=="U2":
                    for i in MARKS:
                        network=model(name,i) if i!=17 else net
                        stats,img=maps(network,data,ix)
                        blocks.extend(dict(name=name,block_id=i,**r) for r in stats)
                        indiv=np.array(img.pop("remote_each"))
                        wall=meta[ix,0]>0
                        for side,keep in (("wall",wall),("inside",~wall)):
                            img[side]=float(indiv[keep].mean()) if keep.any() else None
                        images.append(dict(name=name,block=i,**img))
                        del network
                del net
            if source in REAL:
                for axis,level,ind in panels:
                    use=ind&mask
                    if use.any():
                        report.append(dict(**tag,axis=axis,level=level,**decisions(y,*pred,use)))
                base=model("X1-"+l,17)
                for skip in (4,5):
                    alt=disabled(base,skip)
                    ablation.append(dict(**tag,skip=skip+1,**decisions(y,pred[1],bc.predict(alt,data,256),mask)))
                    if source=="U2":
                        torch.cuda.empty_cache()
                        title=f"X1-{l} 第{skip+1}段無効 開発50局"
                        file=ROOT/"ablation"/f"{l}-{skip}.json"
                        if not file.exists():
                            save(file,run_games(alt,bc.DEV,"M0",p,title))
                        games=read(file)["rows"]
                        baseline=read(ROOT/("X1-"+l)/"dev-17.json")["record"]["score"]
                        dev.append(dict(letter=l,skip=skip+1,score=sum(t["food_eaten"] for t in games)/50,
                                   baseline=baseline,episodes=len(games)))
                    del alt
                del base
            torch.cuda.empty_cache()
            save(cache,[t[n:] for t,n in zip(artifacts,cursor)])
            stamp+=1
            speed=stamp/(perf_counter()-start)
            p.update(evaluated=stamp,speed=speed,remaining_s=(40-stamp)/speed)
        del data
    comparisons=[]
    for source in PAIRS:
        def score(m,l):
            return next(t["both_rate"] for t in controls if (t["source"],t["method"],t["letter"])==(source,m,l))
        comparisons.append(dict(source=source,**reference([score("X1",l)-score("X0",l) for l in SEEDS])))
    for k,v in dict(corrections=report,controls=controls,control_effects=comparisons,
                    ablation=ablation,dev_ablation=dev,blocks=blocks).items():
        table(k,v)
    save(ROOT/"maps-summary.json",images)
    table("remote",[{k:v for k,v in x.items() if not isinstance(v,list)} for x in images])
