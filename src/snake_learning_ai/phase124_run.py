"""Phase 12.4: frozen data, paired spatial propagation architectures."""
from functools import partial
import csv
import gc
from time import perf_counter
from statistics import mean

import numpy as np
import torch

from .phase124_inventory import ROOT,PUBLIC,NEW,PROBE
from .phase124_model import network,check_initial,geometry,PARAMS,COUNTS,DEV_COUNTS
from . import phase123_run as prev
from .phase123_run import (completed,plan,corpus,train,bc,Policy,roll,guarded,read,save,ev,
                           digest,sha,replace_result,write_table,PER_TRIAL,BATCH,LABELS)
from .phase123_data import source

METHODS = tuple(PARAMS)
TRIALS = [(m+"-"+l,seed) for l,seed in LABELS.items() for m in METHODS[1:]]
PILOT = 124901


def table(key,rows):
    PUBLIC.mkdir(exist_ok=True,parents=True)
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def prior(key):
    return read(prev.PUBLIC/(key+".json"))


def design():
    return read(PUBLIC/"design.json")


def rows(key):
    return read(PUBLIC/(key+".json"))


def model(name,block):
    if name[:2]=="K0":
        return prev.model("N"+name[1:],block)
    state = bc.load(ROOT/name/f"stage-{block}.pt")
    assert state["name"]==name and state["block"]==block and state["design"]==design()
    m = network(name[:2],LABELS[name[-1]])
    m.load_state_dict(state["model"])
    assert bc.weights_id(m)==state["history"][-1]["finish"]
    return m.eval().cuda()


def association(records):
    """Exploratory pooled Pearson r, plus method-adjusted and within-method values."""
    out = []
    methods = sorted({r["name"][:2] for r in records})
    for key in ["pooled","within",*methods]:
        data = [r for r in records if key in ("pooled","within") or r["name"][:2]==key]
        for item in ("both_rate","switch_rate","conditional"):
            v = np.array([[r[item],r["score"]] for r in data],float)
            if key=="within":
                for method in methods:
                    mask = [r["name"][:2]==method for r in data]
                    v[mask] -= v[mask].mean(0)
            out.append(dict(group=key,n=len(v),metric=item,r=float(np.corrcoef(v.T)[0,1])
                            if np.isfinite(v).all() and v.std(0).min()>0 else None))
    return out


def pair_record(x,r):
    return dict(name=x["name"],score=r["score"],maximum=r["maximum"],switch=x["switch"],
                both=x["both"],pairs=x["pairs"],both_rate=x["both"]/x["pairs"],
                switch_rate=x["switch"]/x["pairs"],conditional=x["both"]/x["switch"] if x["switch"] else None)


def audit(p):
    p.stage("aggregation",detail="遠方対照・K0モデル・抽出列・ラベルの照合",total_evaluations=40,evaluated=0)
    v = {x["name"]:x for x in prior("trials") if (x["stage"],x["mode"],x["split"])==(2,"M0","fixed")}
    with (prev.PUBLIC/"controls.csv").open(encoding="utf8") as f:
        data = [pair_record(dict(name=x["name"],**{k:int(x[k]) for k in ("switch","both","pairs")}),
                            v[x["name"]]) for x in csv.DictReader(f) if x["stage"]=="2"]
    assert len(data)==15 and all(x["pairs"]==1350 for x in data)
    for m in ("N0","N1","N2"):
        s,b = (sum(x[k] for x in data if x["name"].startswith(m)) for k in ("switch","both"))
        print(m,s,b,round(100*b/s,3),flush=True)
    table("prior",data)
    table("prior_corr",association(data))
    table("geometry",[geometry(m) for m in METHODS])
    assert prev.design()==read(prev.ROOT/"design.json")
    assert sha(prev.PUBLIC/"sources.json")==prev.design()["sources_sha"]
    for x in prior("sources"):
        _,l,r=x["key"].split("-")
        assert sha(source(l,int(r))/"labels.npz")==x["sha256"]
    learning = prior("learning")
    records = []
    start = perf_counter()
    signatures = {}
    for l,seed in LABELS.items():
        for block in range(1,9):
            guarded(p)
            row, = [x for x in learning if x["name"]=="N0-"+l and x["block"]==block]
            m = model("K0-"+l,block)
            draws = digest(plan(seed,block,547176))
            assert draws==row["draws"] and bc.weights_id(m)==row["finish"]
            assert row["initial"]==bc.weights_id(network("K0",seed))
            records.append(dict(letter=l,block=block,draws=draws,k0=row["finish"],initial=row["initial"]))
            rate = len(records)/(perf_counter()-start)
            p.update(evaluated=len(records),speed=rate,remaining_s=(40-len(records))/rate)
            del m
        for block,modes in [(5,("M0",)),(8,ev.MODES)]:
            for mode in modes:
                game = prev.path(block,"fixed","N0-"+l,mode)
                games = read(game)["rows"]
                assert [r["seed"] for r in games]==list(bc.FIXED)
                for r in games:
                    train.simulate(r)
                trial, = [a for a in prior("trials") if a["name"]=="N0-"+l and
                          (a["stage"],a["split"],a["mode"])==(1 if block==5 else 2,"fixed",mode)]
                assert mean(r["food_eaten"] for r in games)==trial["score"]
                signatures[game.name] = sha(game)
    table("draws",records)
    save(ROOT/"k0_games.json",signatures,lock=True)


def block_difference(net):
    # Distinct storages and a nonzero change between every pair after learning.
    if len(net.blocks)==1:
        return None
    distances = [float((a.weight.detach()-b.weight.detach()).norm())
                 for i,a in enumerate(net.blocks) for b in net.blocks[:i]]
    assert min(distances)>0 and len(distances)==6
    return min(distances)


def pilot(p):
    p.stage("pilot",detail="独立seed・勾配と復元・RTX 3050",total_evaluations=3,evaluated=0)
    data,n = corpus(p)
    idx = torch.from_numpy(plan(PILOT,6,n)[:576*BATCH].reshape(-1,BATCH)).cuda()
    x = data.decode(idx[0][:32])[0]
    checks = []
    for s in [PILOT,*LABELS.values()]:
        guarded(p)
        checks.append(dict(seed=s,**check_initial(s,x)))
    table("initial",checks)
    results = []
    for method in METHODS:
        guarded(p)
        build = partial(network,method)
        net = build(PILOT).cuda()
        with torch.inference_mode():
            if method!="K0":
                h = net.front(x)
                changes = []
                for i in range(4):
                    h1,r = net.step(h,i)
                    changes.append(float((h1-h).norm()/h.norm()))
                    h = h1
            outs = net(x)
            single = torch.cat([net(v[None]) for v in x])
            torch.testing.assert_close(outs,single,atol=2e-6,rtol=1e-4)
            assert outs.shape==(32,3) and torch.equal(outs.argmax(1),single.argmax(1))
            latency = [bc.timed(lambda _: net(x[:j]),256,True)*1e6 for j in (1,32)]
        rec = dict(method=method,us_single=latency[0],us_batch32=latency[1],
                   single_error=float((outs-single).abs().max()),samples_s=None,ms_update=None,
                   change=None,restored=None,grad=None,min_distance=None)
        if method!="K0":
            t = bc.Learner(data,PILOT,BATCH,"bf16",factory=build)
            for ids in idx[:64]:
                t.run(ids)
            cp = ROOT/"pilot"/(method+".pt")
            bc.save_pt(cp,t.snapshot())
            dt = bc.timed(lambda i:t.run(idx[i+64]),512,True)
            assert torch.isfinite(t.stats).all() and t.stats[1]>0
            other = bc.Learner(data,PILOT,BATCH,"bf16",bc.load(cp),factory=build)
            for ids in idx[64:]:
                other.run(ids)
            bc.match(t.snapshot(),other.snapshot())
            rec.update(samples_s=BATCH/dt,ms_update=dt*1000,change=changes,restored=True,
                       grad=float(t.stats[1]/576),min_distance=block_difference(t.model))
            del t,other
            gc.collect()
        rec.update(bc.resources("cuda"))
        results.append(rec)
        table("pilot",results)
        p.update(evaluated=len(results))
        print(rec,flush=True)
    p.wait("パイロット完了","見積もり報告後に10試行を実行")


def freeze():
    scan = read(ROOT/"seed_check.json")
    import re
    # Numeric fragments in replay probabilities and training step counters.
    for filename,context in scan["hits"]:
        for match in re.finditer(r'(?<!\d)28[12]24\d\d(?!\d)',context):
            prefix = context[:match.start()]
            assert (filename.endswith(".html") and re.search(r'\d\.$',prefix)
                    or filename.endswith(".json") and prefix.endswith('"transition": ')), (filename,context)
    assert len(set(NEW)|set(PROBE))==110
    assert not (set(NEW)|set(PROBE)).intersection([*prev.NEW,*prev.PROBE,*bc.TRAIN,*bc.VALID,*bc.DEV,*bc.FIXED])
    spec = dict(base="98c4a77bba7b6efea51f3317b01a30c6bf7512e7",environment=prev.design()["environment"],
                phase123=sha(prev.PUBLIC/"design.json"),corpus=prev.design()["corpus"],seeds=LABELS,
                batch=256,optimizer="Adam",lr=.0003,clip=10,loss="cross_entropy",precision="bf16 CUDA, fp32 inference",
                steps=4,coefficient=.25,geometry=rows("geometry"),shared="K1",independent="K2",
                trial_samples=PER_TRIAL,updates=134268,epochs=5,rounds=3,round_updates=4096,
                draws=sha(PUBLIC/"draws.json"),mix="240+16 offline matched to N0",pilot_seed=PILOT,
                dev=list(bc.DEV),fixed=list(bc.FIXED),new=list(NEW),probe=list(PROBE),
                scans=scan["files"],modes=prev.design()["modes"],counts=list(COUNTS),dev_counts=list(DEV_COUNTS),
                primary="Stage 2 fixed M0 K1-K0 and K1-K2, secondary K2-K0, all 5^5 paired resamples",
                diagnostics="12.3 D2, B2 every 20 steps excluding training matches, original and extended paired controls",
                convergence="0..16 shared, 0..4 independent. Relative L2 step below .01; opposing steps cosine below 0; norm amplification >10x")
    for folder in (ROOT,PUBLIC):
        save(folder/"design.json",spec,lock=True)
    return spec


def restore(data,name,state):
    d = design()
    impl = name[:2]
    if state:
        assert state["design"]==d and state["name"]==name and state["impl"]==impl
    learner = bc.Learner(data,LABELS[name[-1]],BATCH,"bf16",state,
                          factory=partial(network,impl))
    if state:
        bc.match(learner.snapshot(),{k:state[k] for k in train.STATE})
        assert all(int(v["step"])==state["updates"] for v in learner.opt.state.values())
        assert learner.initial==state["initial"]
    return learner


def study(p):
    d = freeze()
    assert completed(8)==(PER_TRIAL,134268)
    p.stage("training",total_transitions=PER_TRIAL*10,total_trials=10,unit="標本",detail="固定教師データを復元")
    data,n = corpus(p)
    histories,draws = [],{}
    ref = {(x["letter"],x["block"]):x["draws"] for x in rows("draws")}
    for k,(name,seed) in enumerate(TRIALS):
        guarded(p)
        folder = ROOT/name
        part = folder/"resume.pt"
        finals = sorted(folder.glob("stage-*.pt"))
        latest = finals[-1] if finals else None
        if part.exists() and (latest is None or latest.stat().st_mtime_ns<part.stat().st_mtime_ns):
            latest = part
        state = bc.load(latest) if latest else None
        t = restore(data,name,state)
        start = len(state["history"]) if state else 0
        history = state["history"] if state else []
        elapsed = state["elapsed"] if state else 0.
        pos = state["pos"] if state else 0
        sums = np.array(state["sums"]) if state else np.zeros(3)
        p.training(name,seed,completed_steps=k*PER_TRIAL,steps=completed(start)[0]+pos,
                   budget=PER_TRIAL,updates=completed(start)[1]+pos//BATCH,method=name[:2],done_trials=k,
                   detail=f"{name} 復元" if state else f"{name} 新規初期化")
        for block in range(start+1,9):
            title = f"{name} "+(f"epoch {block}/5" if block<=5 else f"追加R{block-5}/3")
            ids = plan(seed,block,n)
            key = digest(ids)
            assert key==ref[name[-1],block]
            if pos:
                assert state["draws"]==key and pos%BATCH==0 and state["block"]==block
            batches = (len(ids)+BATCH-1)//BATCH
            base,old_updates = completed(block-1)
            batch_ids = torch.from_numpy(ids).cuda()
            t.stats.zero_()
            clock = perf_counter()
            for i in range(pos,len(ids),BATCH):
                t.run(batch_ids[i:i+BATCH])
                end = min(i+BATCH,len(ids))
                updates = i//BATCH+1
                if updates%256 and end<len(ids):
                    continue
                sums += t.stats.cpu().numpy()
                t.stats.zero_()
                assert np.isfinite(sums).all()
                elapsed += perf_counter()-clock
                steps = base+end
                speed = steps/elapsed
                loss = float(sums[0]/end)
                p.tick(steps,old_updates+updates)
                msg = f"{title}  {updates}/{batches}  loss {loss:.5f}"
                p.update(detail=msg,epoch=block,batch=updates,loss=loss,speed=speed,
                         remaining_s=((10-k)*PER_TRIAL-steps)/speed)
                guarded(p)
                if end==len(ids) or updates%(4096 if block<=5 else 1024)==0:
                    final = end==len(ids)
                    dest = folder/f"stage-{block}.pt" if final else part
                    p.stage("saving",detail=msg+" 保存・検証")
                    if final:
                        history.append(dict(name=name,seed=seed,block=block,steps=steps,updates=old_updates+updates,
                            loss=loss,accuracy=float(sums[2]/end),grad=float(sums[1]/updates),initial=t.initial,
                            min_distance=block_difference(t.model),finish=bc.weights_id(t.model),draws=key,elapsed=elapsed,speed=speed,**bc.resources("cuda")))
                    bc.save_pt(dest,dict(**t.snapshot(),name=name,design=d,history=history,block=block,
                        impl=name[:2],draws=key,pos=0 if final else end,initial=t.initial,
                        elapsed=elapsed,updates=old_updates+updates,sums=[0.,0.,0.] if final else sums.tolist()))
                    p.stage("training",detail=msg,checkpoint=str(dest),remaining_s=((10-k)*PER_TRIAL-steps)/speed)
                clock = perf_counter()
            print(title,round(elapsed,1),round(speed),round(loss,6),flush=True)
            sums = np.zeros(3)
            pos = 0
        del t
        gc.collect()
        assert len(history)==8 and history[-1]["updates"]==134268
        for h in history:
            identity = h["draws"]
            assert identity==ref[name[-1],h["block"]]
            assert draws.setdefault((seed,h["block"]),identity)==identity
        histories.extend(history)
        table("learning",histories)
        p.update(done_trials=k+1)
    assert len(histories)==80 and len(draws)==40
    p.stage("trained",transitions=10*PER_TRIAL,trial_steps=PER_TRIAL,done_trials=10,
            detail="10試行完了・復元検証と評価へ")


def verify(p):
    p.stage("test",detail="全試行 最終1,024更新の照合",evaluated=0,total_evaluations=10)
    data,n = corpus(p)
    results = []
    for name,seed in TRIALS:
        guarded(p)
        p.update(detail=name+" Adam・抽出列・乱数の再計算")
        prior = bc.load(ROOT/name/"resume.pt")
        end = bc.load(ROOT/name/"stage-8.pt")
        t = restore(data,name,prior)
        ids = plan(seed,8,n)
        assert prior["pos"]==3072*BATCH and prior["draws"]==digest(ids)==end["draws"]
        for batch in torch.from_numpy(ids[prior["pos"]:]).cuda().split(BATCH):
            t.run(batch)
        bc.match(t.snapshot(),{k:end[k] for k in train.STATE})
        assert int(t.opt.state_dict()["state"][0]["step"])==134268
        results.append(dict(name=name,replayed=1024,exact=True,digest=bc.weights_id(t.model)))
        p.update(evaluated=len(results))
        del t
    table("verified",results)




def jobs():
    for block,split,modes in [(5,"fixed",("M0",)),(8,"fixed",ev.MODES),(8,"new",("M0",))]:
        for m in (METHODS if split=="new" else METHODS[1:]):
            for l in LABELS:
                for mode in modes:
                    yield block,split,m+"-"+l,mode


def path(block,split,name,mode):
    if name.startswith("K0") and split=="fixed":
        return prev.path(block,split,"N"+name[1:],mode)
    return ROOT/"games"/f"{block}-{split}-{name}-{mode}.json"


def evaluate(p):
    execute(p,False)


def recheck(p):
    execute(p,True)


def execute(p,reload):
    assert read(ROOT/"design.json")==design()
    label = "全件再照合" if reload else "正式評価"
    p.stage("evaluation",detail=label,total_evaluations=5500,evaluated=0)
    logs = []
    work = list(jobs())
    assert len(work)==55
    cost = dict(M0=5,M1=6,M2=170)
    for i,(block,split,name,mode) in enumerate(work):
        guarded(p)
        tag = f"{label} 第{1 if block==5 else 2}段階 {split} {name} {mode}"
        p.update(trial=name,seed=LABELS[name[-1]],method=name[:2],detail=tag,
                 remaining_s=sum(cost[t[-1]] for t in work[i:]))
        target = path(block,split,name,mode)
        assert ROOT in target.parents
        seeds = bc.FIXED if split=="fixed" else NEW
        if reload or not target.exists():
            agent = Policy(model(name,block))
            result = roll(agent,seeds,mode,p,tag)
            del agent
            gc.collect()
            if reload:
                assert result["rows"]==read(target)["rows"],tag
            else:
                save(target,result)
        else:
            result = read(target)
        assert [x["seed"] for x in result["rows"]]==list(seeds)
        score = mean(x["food_eaten"] for x in result["rows"])
        cost[mode] = result["seconds"]
        logs.append(dict(block=block,split=split,name=name,mode=mode,score=score,episodes=100,
                    steps=result["steps"],seconds=result["seconds"],forward=result["forward"]))
        p.update(evaluated=len(logs)*100,score=score)
        print(block,split,name,mode,score,round(result["seconds"],2),flush=True)
    table("recheck" if reload else "timing",logs)


def development(p):
    logs = [dict(x,name="K"+x["name"][1:]) for x in prior("development") if x["name"].startswith("N0")]
    p.stage("evaluation",detail="開発50局 × 8時点 × 10試行",total_evaluations=4000,evaluated=0)
    for name,seed in TRIALS:
        for block in range(1,9):
            guarded(p)
            tag = f"開発 {name} {block}/8"
            file = path(block,"dev",name,"M0")
            if not file.exists():
                save(file,roll(Policy(model(name,block)),bc.DEV,"M0",p,tag,measure=False))
            episodes = read(file)["rows"]
            assert [x["seed"] for x in episodes]==list(bc.DEV)
            score = mean(x["food_eaten"] for x in episodes)
            logs.append(dict(name=name,seed=seed,block=block,updates=completed(block)[1],score=score,
                             steps=mean(x["steps"] for x in episodes)))
            p.update(trial=name,detail=tag,score=score,evaluated=50*(len(logs)-40))
    table("development",logs)
