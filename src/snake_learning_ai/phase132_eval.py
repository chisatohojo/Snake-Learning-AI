"""Within-seed intervention analysis, then head-blind policy evaluation."""
from statistics import mean
from time import perf_counter
import gc
import numpy as np
from .phase130_eval import Track, Policy
from .phase131_train import Multi, Depth, original, load as previous, bc
from .phase132_train import load
from .phase132_data import ROOT, NEW, SEEDS, MAPS, ALL, save, read, sha, table, OLD
from .phase132 import guarded


def model(name,strip=False,device="cuda"):
    letter=name[-1]
    if name.startswith("X0"):
        net=Depth(SEEDS[letter],"X0")
        net.load_state_dict(original(name,17)["model"])
    else:
        net=Multi(SEEDS[letter])
        old=name[:2] in ("Y0","Z0")
        key=name.replace("Z0","Y3")
        net.load_state_dict((previous if old else load)(key)["model"])
        assert bc.weights_id(net)==read((OLD if old else ROOT)/key/"exact.json")["weights"]
        if strip:
            del net.safe,net.escape
    return net.eval().to(device)


def planes(games,host):
    """Build exactly the same fp32 inputs directly from current ordered bodies."""
    from .phase120_eval import encode
    for i,g in enumerate(games):
        encode(host[i],g.body,g.g.direction,g.food,g.g.steps_without_food)


class Staged:
    """Bound memory to one batch shape and leave only inference on CUDA."""
    def __init__(self,net):
        self.net=net
        self.buffers=None

    def __call__(self,games):
        import torch
        size=next(n for n in (4,16,32,64,100) if len(games)<=n)
        with torch.inference_mode():
            if self.buffers is None or self.buffers[0].shape[0]!=size:
                self.buffers=None
                torch.cuda.empty_cache()
                x=torch.zeros((size,9,20,20),device="cuda")
                host=torch.empty_like(x,device="cpu",pin_memory=True)
                for _ in range(3):
                    self.net(x)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    out=self.net(x)
                self.buffers=x,host,graph,out
            x,host,graph,out=self.buffers
            array=host.numpy().reshape(size,9,400)
            array[len(games):].fill(0)
            planes(games,array)
            x.copy_(host,non_blocking=True)
            graph.replay()
            return out[:len(games)].cpu().numpy()


def play(p,net,seeds,mode,tag,cursor=None,staged=False):
    import pickle
    from hashlib import sha256
    policy=Staged(net) if staged else Policy(net)
    # Only our own local, stripped-model replay can resume from this file.
    # The original evaluation's actions are never supplied to the model.
    if cursor and cursor.exists():
        with cursor.open("rb") as f:
            digest=f.read(32)
            assert sha256(f.read()).digest()==digest
            f.seek(32)
            previous_tag,games,tick,steps,elapsed=pickle.load(f)
        assert previous_tag==tag and [g.seed for g in games]==list(seeds)
        assert sum(len(g.actions) for g in games)==steps
    else:
        games=[Track(s) for s in seeds]
        tick=steps=elapsed=0
    active=[g for g in games if not g.g.end_reason]
    start=tick
    t=perf_counter()
    while active:
        if not tick%500:
            guarded(p)
            seconds=elapsed+perf_counter()-t
            if cursor and tick>start and tick%2000==0:
                tmp=cursor.with_suffix(".tmp")
                data=pickle.dumps((tag,games,tick,steps,seconds),protocol=5)
                tmp.write_bytes(sha256(data).digest()+data)
                tmp.replace(cursor)
                del data
            p.update(detail=f"{tag} {tick}手 残{len(active)}局",speed=steps/max(.001,seconds))
        out=policy(active)
        assert np.isfinite(out).all()
        for g,z in zip(active,out,strict=True):
            g.advance(mode,z)
        steps+=len(active)
        tick+=1
        active=[g for g in active if not g.g.end_reason]
    return dict(rows=[g.result() for g in games],steps=steps,seconds=elapsed+perf_counter()-t)


def jobs():
    for l in SEEDS:
        for m in ALL:
            for split,mode in (("newA","M0"),("newB","M0"),("fixed","M0"),("fixed","M1"),("fixed","M2")):
                yield m+"-"+l,split,mode


def path(n,s,m):
    return ROOT/"games"/f"{n}-{s}-{m}.json"


def execute(p,reload):
    title="再読込・補助ヘッド削除照合" if reload else "正式評価"
    p.stage("evaluation",detail=title,evaluated=0,total_evaluations=15000)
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
                cursor=record.with_suffix(".local") if reload and m=="M2" else None
                if cursor:
                    cursor.parent.mkdir(exist_ok=True)
                result=play(p,net,seeds,m,tag,cursor,staged=reload)
                del net
                gc.collect()
                if reload:
                    assert result["rows"]==read(dest)["rows"]
                else:
                    save(dest,result)
            else:
                result=read(dest)
            g=result["rows"]
            if n[:2] in ("X0","Y0","Z0") and s=="fixed":
                old=read(OLD/"games"/(n.replace("Z0","Y3")+f"-fixed-{m}.json"))["rows"]
                assert g==old
            assert [x["seed"] for x in g]==list(seeds)
            log=dict(name=n,split=s,mode=m,score=mean(x["food_eaten"] for x in g),
                     steps=result["steps"],seconds=result["seconds"],hash=sha(dest))
            if reload:
                save(record,log)
                if cursor:
                    cursor.unlink(missing_ok=True)
        logs.append(log)
        times[m]=log["seconds"]
        print(tag,log["score"],flush=True)
        p.update(evaluated=(j+1)*100,score=log["score"])
    table("recheck" if reload else "timing",logs)


def evaluate(p):
    execute(p,False)


def recheck(p):
    execute(p,True)


def staging(p):
    """Independent check for the CPU input path using archived fixed rollouts."""
    from .phase120_eval import LEVELS
    p.stage("test",detail="CPU盤面変換・全バッチサイズ照合")
    board=np.empty((100,9,400),dtype="f4")
    for name in ("Z3-B","X0-C"):
        policy=Staged(model(name,strip=True))
        games=[Track(s) for s in bc.FIXED]
        original=read(path(name,"fixed","M2"))["rows"]
        for t in range(250):
            if t%10==0:
                guarded(p)
            planes(games,board)
            for g,a in zip(games,board,strict=True):
                assert a[0,g.body[0]]==1 and a[1].sum()==len(g.body)-1
                assert a[2,g.food]==1 and a[3+g.g.direction].all()
                assert (a[7,list(g.body)]==LEVELS[len(g.body):0:-1]).all()
                assert (a[8]==LEVELS[g.g.steps_without_food]).all()
            for i,z in enumerate(policy(games)):
                games[i].advance("M2",z)
                assert games[i].actions[-1]==original[i]["actions"][t]
        for size in (64,32,16,4):
            assert np.isfinite(policy(games[:size])).all()
        del policy
    print("50000 reloaded decisions OK",flush=True)
