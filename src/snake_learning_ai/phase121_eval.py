"""Locked final comparisons. Every rollout starts from the initial game."""
import gc
import hashlib
from itertools import product
from statistics import mean, median, stdev

import numpy as np
import torch

from .phase121_run import (bc,ev,ROOT,PUBLIC,LOW,NEW,MODES,LABELS,METHODS,UPDATES,SAMPLES,
                           read,save,guarded,roll,Policy,checkpoint,model,table,compact)
from .phase121_train import (extra,append_boards,combined,spec,restored,STATE,partition)

ALL = ("I0",*METHODS)
THRESHOLDS = (10,20,30,40,50,60,70,80,90,100,150,200,250,300,350,390,397,400)


def verify(p):
    p.stage("test",detail="3,072更新の保存点から全分岐を再計算",evaluated=0,total_evaluations=27)
    guarded(p,1800)
    rows,offsets = bc.dataset(bc.TRAIN)
    original = bc.Boards(rows,offsets,"cuda")
    records = []
    for l,seed in LABELS.items():
        keys = []
        for r in (1,2,3):
            keys.append(f"D2-{l}-{r}")
            mixed,indices,_ = combined(keys,original,rows,seed,r)
            for m in METHODS:
                name = m+"-"+l
                p.update(detail=f"{name} R{r} 復元・抽出・最終1024更新再計算")
                guarded(p)
                previous = bc.load(ROOT/name/f"resume-{r}.pt")
                target = bc.load(checkpoint(name,r))
                ids = indices[m]
                assert target["indices"]==previous["indices"]==hashlib.sha256(ids.tobytes()).hexdigest()
                t = restored(mixed if m=="D2" else original,name,r,previous,3072)
                for batch in torch.from_numpy(ids[3072:]).cuda():
                    t.run(batch)
                bc.match(t.snapshot(),{k:target[k] for k in STATE})
                assert int(t.opt.state_dict()["state"][0]["step"])==121980+r*UPDATES
                records.append(dict(name=name,round=r,start=target["start"],end=bc.weights_id(t.model),
                                    draw_sha256=target["indices"],replayed=1024,exact=True))
                del t
                p.update(evaluated=len(records))
            del mixed
    table("verified",records)


def diagnostic(p):
    p.stage("evaluation",detail="共通I0訪問盤面・独立診断",evaluated=0,total_evaluations=30)
    labels,coords = extra(["diagnostic-"+l for l in LABELS])
    boards = append_boards(None,labels,coords)
    assert set(labels["seed"]).issubset(partition()["diagnostic"])
    metrics = []
    count = 0
    for m in ALL:
        for l in LABELS:
            name = m+"-"+l
            for r in ([0] if m=="I0" else (1,2,3)):
                guarded(p)
                scores = bc.predict(model(name,r),boards)
                pred = scores.argmax(1)
                good = pred==labels["act"]
                for label,mask in [("all",np.ones(len(pred),bool)),("changed",labels["agree"]==0),
                                   ("same",labels["agree"]==1),
                                   *[(k,labels["group"]==i) for i,k in enumerate(
                                       ("loss","collision","early","multiple","ordinary","fill"))]]:
                    mat = np.bincount(3*labels["act"][mask]+pred[mask],minlength=9).reshape(3,3)
                    metrics.append(dict(name=name,round=r,group=label,n=int(mask.sum()),
                        accuracy=float(good[mask].mean()) if mask.any() else None,
                        **{f"true{i}_pred{j}":int(mat[i,j]) for i in range(3) for j in range(3)}))
                count += 1
                p.update(evaluated=count,score=float(good.mean()))
    table("diagnostic",metrics)


def path(split,name,mode):
    if split=="fixed" and name.startswith("I0"):
        return ROOT/"audit"/f"{name}-{mode}.json"
    return ROOT/"autonomous"/f"{split}-{name}-{mode}.json"


def jobs():
    for split in ("fixed","new"):
        for l in LABELS:
            for m in (METHODS if split=="fixed" else ALL):
                for mode in (MODES if split=="fixed" else ["M0"]):
                    yield split,m+"-"+l,mode


def execute(p,reload):
    assert read(ROOT/"design.json")==spec()
    tag = "モデル再読込・全件照合" if reload else "自律評価"
    p.stage("evaluation",detail=tag,total_evaluations=3900,evaluated=0)
    logs = []
    pilot = read(PUBLIC/"pilot.json")[0]
    # Large differences in episode length make a count-only ETA misleading.
    estimates = {k:pilot[k+"_s"]*100/16 for k in MODES}
    for split,name,mode in jobs():
        dest = path(split,name,mode)
        desc = f"{tag} {split} {name} {mode}"
        guarded(p)
        p.update(trial=name,method=name[:2],seed=LABELS[name[-1]],detail=desc,
                 remaining_s=sum(estimates[k] for _,_,k in list(jobs())[len(logs):]))
        if reload or not dest.exists():
            net = model(name,0 if name.startswith("I0") else 3)
            agent = Policy(net)
            result = roll(agent,bc.FIXED if split=="fixed" else NEW,mode,p,desc)
            del agent,net
            gc.collect()
            if reload:
                assert result["rows"]==read(dest)["rows"],desc
            else:
                save(dest,result)
        else:
            result = read(dest)
        assert [x["seed"] for x in result["rows"]]==list(bc.FIXED if split=="fixed" else NEW)
        score = mean(r["food_eaten"] for r in result["rows"])
        estimates[mode] = result["seconds"]
        logs.append(dict(split=split,name=name,mode=mode,n=100,score=score,steps=result["steps"],
                         seconds=result["seconds"],forward_s=result["forward"],
                         forward_us=result["forward"]*1e6/result["steps"]))
        p.update(evaluated=len(logs)*100,score=score)
        print(desc,score,round(result["seconds"],1),flush=True)
    table("recheck" if reload else "timing",logs)


def evaluate(p):
    execute(p,False)


def recheck(p):
    execute(p,True)


def avg(xs):
    xs = list(xs)
    return mean(xs) if xs else None


def summary(group):
    pts = [x["food_eaten"] for x in group]
    n = len(group)
    by_seed = [mean(x["food_eaten"] for x in group if x["name"]==name)
               for name in sorted({x["name"] for x in group})]
    def total(k):
        return sum(x[k] for x in group)
    steps = total("steps")
    loss_count = sum(len(x["losses"]) for x in group)
    return dict(n=n,score=mean(pts),median=median(pts),maximum=max(pts),minimum=min(pts),
        seed_sd=stdev(by_seed) if len(by_seed)>1 else None,steps=steps,life=total("survival_steps")/n,
        clear=total("won"),clear_rate=total("won")/n,starved=sum(x["end_reason"]=="no_food_limit" for x in group),
        timeout=sum(x["end_reason"]=="no_food_limit" for x in group)/n,
        avoidable=total("avoidable"),trapped=total("trapped"),
        loss_count=loss_count,loss_per_1k=1000*loss_count/steps,loss_rate=sum(bool(x["losses"]) for x in group)/n,
        after_loss=avg(x["survival_steps"]-x["loss_step"] for x in group if x["loss_step"]),
        loss_to_collision=avg(x["until_collision"] for x in group if x["until_collision"] is not None),
        first_loss=avg(x["loss_step"] for x in group if x["loss_step"]),
        first_diff=avg(x["diff_step"] for x in group if x["diff_step"]),
        diff_games=sum(bool(x["diff_step"]) for x in group),
        gap=avg(x["logit_gap"] for x in group if x["logit_gap"] is not None),
        interventions=total("interventions"),rate=total("interventions")/steps,
        immediate=total("immediate"),retreat=total("retreat"),
        first_intervention=avg(x["intervene_step"] for x in group if x["intervene_step"]),
        assisted_games=sum(bool(x["intervene_step"]) for x in group),
        **{f"reach_{i}":sum(pt+3>=i for pt in pts)/n for i in THRESHOLDS})


def paired(trials):
    by_key = {(x["split"],x["mode"],x["name"]):x for x in trials}
    contrasts,summary_rows = [],[]
    for split,mode in [("fixed",m) for m in MODES]+[("new","M0")]:
        for a,b in [("D2","D0"),("D2","D1"),("D1","D0"),("D2","I0"),("D0","I0")]:
            delta = []
            for l,s in LABELS.items():
                x,y = [by_key[split,mode,m+"-"+l] for m in (a,b)]
                delta.append(x["score"]-y["score"])
                contrasts.append(dict(split=split,mode=mode,comparison=a+"-"+b,seed=s,
                    left=x["score"],right=y["score"],difference=delta[-1],life=x["life"]-y["life"],
                    avoidable=x["avoidable"]-y["avoidable"],loss=x["loss_per_1k"]-y["loss_per_1k"],
                    intervention_rate=x["rate"]-y["rate"]))
            lo,hi = np.percentile([mean(v) for v in product(delta,repeat=3)],[2.5,97.5])
            summary_rows.append(dict(split=split,mode=mode,comparison=a+"-"+b,mean=mean(delta),
                                     sd=stdev(delta),positive=sum(x>0 for x in delta),lower=float(lo),upper=float(hi)))
    table("paired",contrasts)
    table("intervals",summary_rows)


def analyze(p):
    p.stage("aggregation",detail="学習seed対応比較・体長別直接標準化")
    all_rows,trials,results,visits = [],[],[],[]
    for split,mode in [("fixed",m) for m in MODES]+[("new","M0")]:
        for m in ALL:
            items = []
            for l,seed in LABELS.items():
                guarded(p)
                name = m+"-"+l
                rows = read(path(split,name,mode))["rows"]
                for row in rows:
                    row.update(name=name,train_seed=seed,split=split,mode=mode)
                    all_rows.append(dict(**compact(row),loss_count=len(row["losses"])))
                trials.append(dict(split=split,mode=mode,name=name,seed=seed,**summary(rows)))
                items.extend(rows)
                bands = np.sum([x["bands"] for x in rows],axis=0)
                for low,(n,im,rt,lost) in zip(LOW,bands):
                    visits.append(dict(split=split,mode=mode,method=m,seed=seed,low=low,n=int(n),
                        share=float(n/sum(bands[:,0])),immediate=int(im),retreat=int(rt),losses=int(lost)))
            results.append(dict(split=split,mode=mode,method=m,**summary(items)))
    table("episodes",all_rows)
    table("trials",trials)
    table("results",results)
    table("visits",visits)
    paired(trials)
    rows,_ = bc.dataset(bc.TRAIN)
    teach = np.bincount(np.digitize(rows["length"],LOW)-1,minlength=len(LOW))
    dist = []
    for j,k in enumerate(LOW):
        record = dict(low=k,teacher=int(teach[j]),share=float(teach[j]/len(rows)))
        for m in ALL:
            for mode in ("M0","M2"):
                v = [x for x in visits if x["method"]==m and x["split"]=="fixed" and x["mode"]==mode]
                record[m+mode] = sum(x["n"] for x in v if x["low"]==k)/sum(x["n"] for x in v)
        dist.append(record)
    table("distribution",dist)
    adjust(visits)

def adjust(visits):
    """Direct standardization with one fixed occupancy profile for all length bands."""
    rows = [x for x in visits if x["mode"]=="M2"]
    counts = {k:sum(x["n"] for x in rows if x["low"]==k) for k in LOW}
    shared = [k for k in LOW if all(v["n"] for v in rows if v["low"]==k)]
    total = sum(counts[k] for k in shared)
    table("weights",[dict(low=k,n=counts[k],standard=counts[k]/total if k in shared else 0.)
                     for k in LOW])
    adjusted = []
    for m in ALL:
        for s in bc.SEEDS:
            bins = [v for v in rows if v["method"]==m and v["seed"]==s and v["low"] in shared]
            def std(key):
                return sum(counts[v["low"]]*v[key]/v["n"] for v in bins)/total
            adjusted.append(dict(method=m,seed=s,immediate=std("immediate"),retreat=std("retreat"),
                                 adjusted=std("immediate")+std("retreat"),coverage=total/sum(counts.values())))
    table("adjusted",adjusted)


def inference(p):
    """Synchronized per-forward timing on frozen inputs, separate from game speed."""
    p.stage("evaluation",detail="CPU・GPU FP32推論比較",evaluated=0,total_evaluations=12)
    held,coords = extra(["diagnostic-"+l for l in LABELS])
    boards = append_boards(None,held,coords)
    inp,_ = boards.decode(torch.arange(64,device="cuda"))
    metrics = []
    for m in ALL:
        for l in LABELS:
            name = m+"-"+l
            guarded(p)
            net = model(name,0 if m=="I0" else 3)
            with torch.inference_mode():
                for device in ("cuda","cpu"):
                    net.to(device)
                    for n in (1,64):
                        x = inp[:n].contiguous().to(device)
                        for _ in range(10):
                            net(x)
                        dt = bc.timed(lambda i:net(x),200 if n==1 else 40,device=="cuda")
                        metrics.append(dict(name=name,device=device,batch=n,us=dt*1e6/n))
            p.update(evaluated=len(metrics)//4)
    table("inference",metrics)


def media(p):
    from .phase121_media import publish
    publish(p)

def check_labels(p):
    """Independent recovery of witnessed inputs, histories and B2 choices by 12.0."""
    from .phase121_label import KINDS
    p.stage("test",detail="追加教師履歴・12.0探索・圧縮照合",evaluated=0,total_evaluations=12)
    checked = []
    for group in read(PUBLIC/"collection.json"):
        key = group["key"]
        work = ROOT/"collections"/key
        rollouts = read(work/"roll.json")["rows"]
        with np.load(work/"labels.npz") as file:
            records,coords = file["rows"],file["body"]
        take = 0
        pos = 0
        ref = 0
        for j,row in enumerate(rollouts):
            if j%64==0:
                guarded(p)
                p.update(detail=f"再計画を12.0と照合 {key} {j}/{len(rollouts)}")
            seen = set()
            for i,b,d,f,h,_,a in ev.states(row):
                if not h:
                    seen.clear()
                if take<len(records) and (row["seed"],i+1)==(records[take]["seed"],records[take]["step"]):
                    record = records[take]
                    assert tuple(coords[pos:pos+len(b)][::-1].tolist())==b
                    assert (len(b),d,f,h,a,len(seen),b in seen)==tuple(record[k] for k in
                           ("length","face","food","hunger","student","history","repeat"))
                    if not j%32 or record["kind"]!=0:
                        route,kind = ev.replanning(b,d,f,h,seen)
                        assert kind==KINDS[record["kind"]] and route[0]==record["act"]
                        ref += 1
                    pos += len(b)
                    take += 1
                seen.add(b)
        assert take==len(records) and pos==len(coords)
        checked.append(dict(key=key,rows=take,queried_by_reference=ref,exact=True,
                            sha256=hashlib.sha256((work/"labels.npz").read_bytes()).hexdigest()))
        p.update(evaluated=len(checked))
    table("labels_verified",checked)

def breakdown(p):
    """Exploratory direct standardization and distance from the training trajectories."""
    p.stage("aggregation",detail="体長分布をそろえた退路喪失頻度・教師分布との差")
    visits = read(PUBLIC/"visits.json")
    dist = read(PUBLIC/"distribution.json")
    profiles,details = [],[]
    for split,mode in [("fixed","M0"),("new","M0"),("fixed","M2")]:
        group = [v for v in visits if (v["split"],v["mode"])==(split,mode)]
        shared = [low for low in LOW if all(v["n"] for v in group if v["low"]==low)]
        total = sum(v["n"] for v in group if v["low"] in shared)
        for method in ALL:
            part = [v for v in group if v["method"]==method]
            steps = sum(v["n"] for v in part)
            gap = adjusted = 0.
            for t in dist:
                low = t["low"]
                sub = [v for v in part if v["low"]==low]
                n = sum(v["n"] for v in sub)
                diff = n/steps - t["share"]
                gap += abs(diff)/2
                common = sum(v["n"] for v in group if v["low"]==low)/total if low in shared else 0.
                loss = sum(v["losses"] for v in sub)
                if common:
                    adjusted += common*mean(v["losses"]/v["n"] for v in sub)
                details.append(dict(split=split,mode=mode,method=method,low=low,steps=n,
                                    share=n/steps,teacher=t["share"],difference=diff,
                                    losses=loss,per_1k=1000*loss/n if n else None,weight=common))
            profiles.append(dict(split=split,mode=mode,method=method,tv=gap,
                                 adjusted_loss=1000*adjusted,steps=steps,
                                 overlap_steps=sum(v["n"] for v in part if v["low"] in shared)))
    table("profiles",profiles)
    table("loss_by_length",details)
    table("alignment",alignment())


def alignment():
    trial = read(PUBLIC/"trials.json")
    diag = read(PUBLIC/"diagnostic.json")
    teacher = read(PUBLIC/"teacher.json")+read(bc.PUBLIC/"agreement.json")
    records = []
    for m in ALL:
        for l,seed in LABELS.items():
            name = m+"-"+l
            a, = [x for x in teacher if x["name"]==name and x["group"]=="all"
                  and x["epoch"]==(5 if m=="I0" else 3)]
            b, = [x for x in diag if x["name"]==name and x["round"] in (0,3) and x["group"]=="all"]
            scores = {v["split"]:v["score"] for v in trial if v["name"]==name and v["mode"]=="M0"}
            records.append(dict(name=name,seed=seed,teacher=a["accuracy"],macro=a["macro_f1"],
                                diagnostic=b["accuracy"],**scores))
    return records
