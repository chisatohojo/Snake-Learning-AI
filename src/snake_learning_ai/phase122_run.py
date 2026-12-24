"""Paired continuation from a frozen D2 checkpoint."""
from pathlib import Path
from statistics import mean
from time import perf_counter
import gc
import hashlib

import numpy as np
import torch

from . import phase121_run as prev, phase121_train as train, phase121_eval as prior
from .phase121_run import (bc, ev, Progress, save, read, LABELS, guarded, roll, Policy,
                           SAMPLES, BATCH, UPDATES, MODES, compact, replace_result)
from .phase122_events import precheck, focused, FOCUS, OFFSETS
from .phase121_label import annotate

ROOT = Path("outputs/phase12_2")
PUBLIC = Path("docs/phase12_2-results")
METHODS = ("D3","D4")
NEW = range(2612300,2612400)


def table(name,rows):
    PUBLIC.mkdir(parents=True,exist_ok=True)
    keys = dict.fromkeys(k for row in rows for k in row)
    rows = [keys | r for r in rows]
    prev.write_table(ROOT/name,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext),PUBLIC/(name+ext))


def audit(p,pool):
    p.stage("aggregation",detail="D2 M0 元軌跡と退路喪失、B2再計画",evaluated=0,total_evaluations=600)
    episodes,events,visits,stats = [],[],[],[]
    assert read(prev.PUBLIC/"design.json")==train.spec()
    for split in ("fixed","new"):
        for l in LABELS:
            rows = read(prior.path(split,"D2-"+l,"M0"))["rows"]
            assert [r["seed"] for r in rows]==list(bc.FIXED if split=="fixed" else prev.NEW)
            guarded(p)
            for row,(ee,vv) in zip(rows,pool.map(precheck,rows,chunksize=4),strict=True):
                train.simulate(row)
                last = row["steps"]-ee[-1]["step"] if ee and row["trapped"] else None
                key = dict(split=split,trial=l,seed=row["seed"],target=int(row["trapped"] and row["length"]>=40))
                episodes.append(dict(**key,length=row["length"],steps=row["steps"],losses=len(ee),
                                     first_gap=row["until_collision"],last_gap=last))
                events.extend(dict(**key,**e) for e in ee)
                visits.extend(dict(**key,band=k,**v) for k,v in vv.items())
            p.update(evaluated=len(episodes))
        cohort = [e for e in episodes if e["split"]==split and e["target"]]
        stats.append(dict(split=split,n=len(cohort),multiple=sum(e["losses"]>=2 for e in cohort),
                          over50=sum((e["first_gap"] or 0)>50 for e in cohort)))
        print(stats[-1],flush=True)
    table("prior_games",episodes)
    table("prior_events",events)
    table("prior_bands",visits)
    table("prior_check",stats)


def partition():
    source = PUBLIC/"partition.json"
    d = read(source if source.exists() else ROOT/"partition.json")
    old = train.partition()
    keys = ("training","pilot","diagnostic")
    union = sum((d[k]+old[k] for k in keys),[])
    assert len(union)==len(set(union))==19328 and all(0<=v<1000000 for v in union)
    assert not set(union).intersection([*bc.TRAIN,*bc.VALID,*range(830000,830004)])
    assert list(NEW)==d["new"] and not set(NEW).intersection([*bc.FIXED,*bc.DEV,*bc.NEW,*prev.NEW])
    return d


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec():
    return dict(base="130dd83d5290b1cf51765c510369084d2a748bce",parent=train.spec(),
                partition_sha256=sha(PUBLIC/"partition.json" if (PUBLIC/"partition.json").exists()
                                     else ROOT/"partition.json"),rounds=[4,5,6],methods=list(METHODS),
                source="D2 round 3 model/Adam/CPU+GPU RNG. Include valid R1-R3 labels for matching seed",
                requested="9 sequential blocks of 1024 by A4,A5,A6,...,C6, paired environments, separate M0",
                training="PCG64 [121, seed, round], 4096 x (240 common + 16 capped cumulative), bf16",
                trials=6,updates=73728,samples=18874368,workers=4,checkpoint_interval=1024,
                sampling="D3 unchanged. D4 replace last <=4 ordinary slots, repeated first then first, round robin",
                eligible="pre-length >=40, maintained path, legal selected loss, path-retaining alternative",
                lags=list(OFFSETS),identity="body, direction, food, hunger within episode",
                teacher="B2 historical replan, valid witnessed nonfallback only, keep agreements",
                main="R6 M0 fixed D4-D3. D3-D2 and D4-D2 secondary. 27 paired resamples of seed means",
                independent=[NEW.start,NEW.stop-1],diagnostic="128 new D2 M0 episodes per seed, plus held out I0",
                exposure="pooled step weights over shared length bands within split and mode")


def checkpoint(name,r):
    if r<=3:
        return prev.checkpoint("D2-"+name[-1],r)
    return ROOT/name/f"round-{r}.pt"


def model(name,r):
    if r<=3:
        return prev.model("D2-"+name[-1],r)
    saved = bc.load(checkpoint(name,r))
    assert (saved["name"],saved["round"],saved["design"])==(name,r,spec())
    net = bc.network(LABELS[name[-1]])
    net.load_state_dict(saved["model"])
    assert bc.weights_id(net)==saved["record"]["finish"]
    return net.eval().cuda()


def restored(data,name,r,state,pos):
    start = r if pos else r-1
    expected = ("D2-"+name[-1],train.spec()) if start==3 else (name,spec())
    assert (state["name"],state["design"])==expected
    assert (state["round"],state["batch"])==(start,pos or UPDATES)
    t = bc.Learner(data,LABELS[name[-1]],BATCH,"bf16",state)
    bc.match(t.snapshot(),{k:state[k] for k in train.STATE})
    assert all(int(v["step"])==121980+(r-1)*UPDATES+pos for v in t.opt.state.values())
    return t

def history(name,r):
    l = name[-1]
    first = [f"D2-{l}-{j}" for j in range(1,4)]
    rest = [f"{name}-{j}" for j in range(4,r+1)]
    return first,rest


def mix(data,lengths,name,r,*,pilot=False):
    first,rest = history(name,r)
    if pilot:
        rest = ["pilot-D4"]
    previous = train.extra(first)
    current = train.extra(rest,ROOT)
    labels,body = [np.concatenate(pair) for pair in zip(previous,current)]
    assert len(labels)==len(np.unique(np.column_stack([labels["seed"],labels["step"]]),axis=0))
    seed = 122901 if pilot else LABELS[name[-1]]
    draws,sampling = train.draws(lengths,labels,seed,r)
    idx = draws["D2"]
    chosen = labels[idx[:,240:]-len(lengths)]
    assert sampling["maximum"]<=8 and not sampling["replaced"]
    assert np.array_equal(idx[:,:240],draws["D0"][:,:240])
    sampling.update(focus_draws=int((chosen["group"]==FOCUS).sum()),
                    old_draws=int((idx[:,240:]-len(lengths)<len(previous[0])).sum()),
                    pool=len(labels),old=len(previous[0]),focus_pool=int((labels["group"]==FOCUS).sum()))
    return train.append_boards(data,labels,body),idx,sampling


def collect(p,pool,name,net,seeds,stage="aggregation"):
    use_focus = "D4" in name or name.startswith("diagnostic")
    stat = train.collect(p,pool,name,net,seeds,stage,root=ROOT,labeler=focused if use_focus else annotate)
    path = ROOT/"collections"/name
    with np.load(path/"labels.npz") as f:
        rows = f["rows"]
    assert len(rows)==len(np.unique(np.column_stack([rows["seed"],rows["step"]]),axis=0))
    assert np.unique(rows["seed"],return_counts=True)[1].max()<=32
    for group,mask in (("all",np.ones(len(rows),bool)),("focus",rows["group"]==FOCUS)):
        keep = rows[mask & (rows["outcome"]==0)]
        stat[group+"_queries"] = int(mask.sum())
        stat[group+"_accepted"] = len(keep)
        stat[group+"_different"] = int((keep["agree"]==0).sum())
        stat[group+"_preserved"] = int(((keep["tails"] & (1<<keep["act"]))!=0).sum())
        stat[group+"_games"] = len(np.unique(keep["seed"]))
    return stat


def pilot(p,pool):
    p.stage("pilot",detail="D2復元、独立64局の自己生成と重点抽出")
    guarded(p,1800)
    d = partition()
    rows,limits = bc.dataset(bc.TRAIN)
    data = bc.Boards(rows,limits,"cuda")
    results = []
    net = model("D2-A",3)
    for m in METHODS:
        out = collect(p,pool,"pilot-"+m,net,d["pilot"],"pilot")
        results.append(out)
    def pilot_rows(m):
        return read(ROOT/"collections"/("pilot-"+m)/"roll.json")["rows"]
    assert pilot_rows("D3")==pilot_rows("D4")
    assert results[1]["focus_accepted"]>0
    for m in METHODS:
        with np.load(ROOT/"collections"/("pilot-"+m)/"labels.npz") as f:
            rec = f["rows"]
        for row in pilot_rows(m):
            train.simulate(row)
            labels = {x["step"]:x for x in rec[rec["seed"]==row["seed"]]}
            seen = set()
            for i,b,direction,food,h,_,act in ev.states(row):
                if not h:
                    seen.clear()
                if i+1 in labels:
                    route,kind = ev.replanning(b,direction,food,h,seen)
                    x = labels[i+1]
                    assert route[0]==x["act"] and train.KINDS[x["kind"]]==kind
                seen.add(b)
    p.stage("pilot",detail="分岐時Adam・抽出列・中断再開照合")
    mixed,idx,stats = mix(data,rows["length"],"D4-A",4,pilot=True)
    for l in LABELS:
        state = bc.load(checkpoint("D2-"+l,3))
        for m in METHODS:
            t = restored(mixed,m+"-"+l,4,state,0)
            assert bc.weights_id(t.model)==state["record"]["finish"]
            del t
    t = restored(mixed,"D4-A",4,bc.load(checkpoint("D2-A",3)),0)
    ids = torch.from_numpy(idx[:512]).cuda()
    for x in ids[:256]:
        t.run(x)
    cp = ROOT/"pilot.pt"
    bc.save_pt(cp,dict(**t.snapshot(),round=4,name="D4-A",design=spec(),batch=256))
    seconds = bc.timed(lambda i:t.run(ids[i+256]),256,True)
    other = restored(mixed,"D4-A",4,bc.load(cp),256)
    for x in ids[256:]:
        other.run(x)
    bc.match(t.snapshot(),other.snapshot())
    assert torch.isfinite(t.stats).all()
    assert stats["focus_draws"]>0
    stats["drawn_episodes"] = stats.pop("episodes")
    results[1].update(stats,update_ms=seconds*1000,**bc.resources("cuda"))
    table("pilot",results)
    print(results,flush=True)
    p.wait("パイロット完了","設定確定後に正式実行")


def train_round(p,name,r,mixed,idx,offset):
    final = checkpoint(name,r)
    if final.exists():
        state = bc.load(final)
        assert state["design"]==spec() and state["indices"]==hashlib.sha256(idx.tobytes()).hexdigest()
        return state["record"]
    guarded(p,1024)
    partial = final.with_name(f"resume-{r}.pt")
    state = bc.load(partial if partial.exists() else checkpoint(name,r-1))
    pos = state["batch"] if partial.exists() else 0
    p.training(name,LABELS[name[-1]],completed_steps=offset*3*SAMPLES,steps=(r-4)*SAMPLES+pos*BATCH,
               budget=3*SAMPLES,updates=(r-4)*UPDATES+pos,method=name[:2],unit="標本",
               detail=f"{name} R{r} 復元",done_trials=offset,epoch=r,batch=pos)
    t = restored(mixed,name,r,state,pos)
    return train.update_batches(p,name,r,idx,final,t,state,pos,spec(),r-4,18,6)


def study(p,pool):
    guarded(p,1800)
    assert read(PUBLIC/"pilot.json")[1]["focus_draws"]>0
    d = partition()
    save(ROOT/"partition.json",d,lock=True)
    save(PUBLIC/"partition.json",d,lock=True)
    for path in (ROOT,PUBLIC):
        save(path/"design.json",spec(),lock=True)
    p.stage("aggregation",detail="実験条件・環境固定、元教師データ復元",total_transitions=18*SAMPLES,
            total_trials=6,unit="標本")
    rows,offsets = bc.dataset(bc.TRAIN)
    data = bc.Boards(rows,offsets,"cuda")
    valid,starts = bc.dataset(bc.VALID)
    validation = bc.Boards(valid,starts,"cuda")
    log,collection,samples,development,accuracy = [],[],[],[],[]
    for j,(l,seed) in enumerate(LABELS.items()):
        for k,m in enumerate(METHODS):
            name = m+"-"+l
            for r in (4,5,6):
                p.update(trial=name,method=m,seed=seed,epoch=r,trial_steps=(r-4)*SAMPLES,trial_total=3*SAMPLES)
                base = 1024*(3*j+r-4)
                key = f"{name}-{r}"
                collection.append(collect(p,pool,key,model(name,r-1),d["training"][base:base+1024]))
                guarded(p)
                mixed,idx,sampling = mix(data,rows["length"],name,r)
                samples.append(dict(name=name,round=r,**sampling))
                record = train_round(p,name,r,mixed,idx,2*j+k)
                del idx,mixed
                p.stage("evaluation",detail=f"{name} R{r} 教師検証",evaluated=0,total_evaluations=82,
                        done_trials=2*j+k+int(r==6))
                guarded(p)
                net = model(name,r)
                scores = bc.predict(net,validation)
                assert np.isfinite(scores).all()
                agree,_ = ev.agreement(name,r,valid,starts,scores.argmax(1))
                accuracy.extend(agree)
                p.update(evaluated=32,validation=agree[0]["accuracy"])
                dest = ROOT/"dev"/f"{name}-{r}.json"
                if not dest.exists():
                    save(dest,roll(Policy(net),bc.DEV,"M0",p,f"{name} R{r} 開発",measure=False))
                episodes = read(dest)["rows"]
                assert [x["seed"] for x in episodes]==list(bc.DEV)
                development.extend(dict(name=name,round=r,**compact(x)) for x in episodes)
                avg = mean(x["food_eaten"] for x in episodes)
                p.update(evaluated=82,score=avg)
                log.append(dict(**record,teacher=agree[0]["accuracy"],macro=agree[0]["macro_f1"],dev=avg))
                print(name,r,"focus",sampling["focus_draws"],"dev",avg,"s",round(record["seconds"],1),flush=True)
                for file,values in (("learning",log),("collection",collection),("draws",samples),
                                    ("development",development),("teacher",accuracy)):
                    table(file,values)
                del net
                gc.collect()
        assert log[-6]["start"]==log[-3]["start"]
    assert sum(t["updates"] for t in log)==73728
    p.stage("trained",done_trials=6,transitions=18*SAMPLES,trial_steps=3*SAMPLES,
            detail="6試行完了・復元照合と自律評価へ")

def verify(p,pool):
    p.stage("test",detail="全ラウンドの最終1,024更新を照合",evaluated=0,total_evaluations=18)
    guarded(p,1800)
    rows,offsets = bc.dataset(bc.TRAIN)
    original = bc.Boards(rows,offsets,"cuda")
    records = []
    for l in LABELS:
        for m in METHODS:
            name = m+"-"+l
            for r in (4,5,6):
                p.update(detail=f"{name} R{r} 抽出列・重み・Adam・乱数")
                guarded(p)
                data,idx,_ = mix(original,rows["length"],name,r)
                previous = bc.load(ROOT/name/f"resume-{r}.pt")
                target = bc.load(checkpoint(name,r))
                assert target["indices"]==previous["indices"]==hashlib.sha256(idx.tobytes()).hexdigest()
                t = restored(data,name,r,previous,3072)
                for batch in torch.from_numpy(idx[3072:]).cuda():
                    t.run(batch)
                bc.match(t.snapshot(),{k:target[k] for k in train.STATE})
                assert int(t.opt.state_dict()["state"][0]["step"])==121980+r*UPDATES
                records.append(dict(name=name,round=r,start=target["start"],end=bc.weights_id(t.model),
                                    draw_sha256=target["indices"],replayed=1024,exact=True))
                del t,data
                p.update(evaluated=len(records))
    table("verified",records)


def path(split,name,mode):
    if split=="fixed" and name.startswith("D2"):
        return prior.path(split,name,mode)
    return ROOT/"autonomous"/f"{split}-{name}-{mode}.json"


def jobs():
    for split in ("fixed","new"):
        for l in LABELS:
            for m in (METHODS if split=="fixed" else ("D2",*METHODS)):
                for mode in (MODES if split=="fixed" else ["M0"]):
                    yield split,m+"-"+l,mode


def execute(p,reload):
    assert read(ROOT/"design.json")==spec()
    tag = "モデル再読込・全件照合" if reload else "自律評価"
    p.stage("evaluation",detail=tag,total_evaluations=2700,evaluated=0)
    logs = []
    estimates = {k:mean(x["seconds"] for x in read(prev.PUBLIC/"timing.json") if x["mode"]==k)
                 for k in MODES}
    for split,name,mode in jobs():
        dest = path(split,name,mode)
        desc = f"{tag} {split} {name} {mode}"
        guarded(p)
        p.update(trial=name,method=name[:2],seed=LABELS[name[-1]],detail=desc,
                 remaining_s=sum(estimates[k] for _,_,k in list(jobs())[len(logs):]))
        seeds = bc.FIXED if split=="fixed" else NEW
        if reload or not dest.exists():
            agent = Policy(model(name,3 if name.startswith("D2") else 6))
            result = roll(agent,seeds,mode,p,desc)
            del agent
            gc.collect()
            if reload:
                assert result["rows"]==read(dest)["rows"],desc
            else:
                save(dest,result)
        else:
            result = read(dest)
        assert [x["seed"] for x in result["rows"]]==list(seeds)
        score = mean(r["food_eaten"] for r in result["rows"])
        estimates[mode] = result["seconds"]
        logs.append(dict(split=split,name=name,mode=mode,n=100,score=score,steps=result["steps"],
                         seconds=result["seconds"],forward_s=result["forward"],
                         forward_us=result["forward"]*1e6/result["steps"]))
        p.update(evaluated=len(logs)*100,score=score)
        print(desc,score,round(result["seconds"],1),flush=True)
    table("recheck" if reload else "timing",logs)


def evaluate(p,pool):
    execute(p,False)


def recheck(p,pool):
    execute(p,True)
