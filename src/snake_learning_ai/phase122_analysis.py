"""Separate paired training trials from exposure and conditional event denominators."""
from collections import Counter, defaultdict
from itertools import product
from statistics import mean, stdev

import numpy as np

from .phase122_events import analyze_game, BANDS, FOCUS
from .phase122_run import (ROOT,PUBLIC,bc,ev,prev,train,prior,guarded,table,read,save,collect,
                           LABELS,MODES,METHODS,model,path,partition,compact,sha)

ALL = ("D2",*METHODS)
CONDITIONS = [("fixed",m) for m in MODES]+[("new","M0")]
PAIRS = (("D4","D3"),("D3","D2"),("D4","D2"))


def ratio(n,d):
    return n/d if d else None


def measures(v):
    return dict(per1k=1000*v["loss"]/v["steps"],first1k=1000*(v["loss"]-v["repeat"])/v["steps"],
                repeat1k=1000*v["repeat"]/v["steps"],opportunity_loss=ratio(v["preventable"],v["opportunities"]),
                maintained_loss=ratio(v["preventable"],v["maintainable"]),
                recovery_rate=ratio(v["recovered"],v["loss"]),reloss_rate=ratio(v["relost"],v["recovered"]),
                meal_loss=ratio(v["ate_loss"],v["meals"]),path_fraction=v["held"]/v["steps"],
                trap1k=1000*v["trapped"]/v["steps"],avoid1k=1000*v["avoidable"]/v["steps"],
                **{f"collision{w}":ratio(v[f"hit{w}"],v[f"observed{w}"]) for w in (10,30,50)})


def analyze(p,pool):
    p.stage("aggregation",detail="退路の再構成・体長帯別の機会と追跡",evaluated=0,total_evaluations=3600)
    episodes,events,visits,trials,results,interventions = [],[],[],[],[],[]
    for split,mode in CONDITIONS:
        for m in ALL:
            tag = dict(split=split,mode=mode,method=m)
            group = []
            overall = Counter()
            for l in LABELS:
                name = m+"-"+l
                rows = read(path(split,name,mode))["rows"]
                cached = ROOT/"analysis"/f"{split}-{mode}-{name}.json"
                p.update(detail=f"{split} {mode} {name} 退路と反復の照合")
                guarded(p)
                if not cached.exists():
                    info = []
                    for record in pool.map(analyze_game,rows):
                        info.append(record)
                        p.update(evaluated=len(episodes)+len(info))
                        if not len(info)%10:
                            guarded(p)
                    save(cached,info)
                trial = Counter()
                for row,(ee,vv,period) in zip(rows,read(cached),strict=True):
                    key = dict(**tag,name=name,seed=row["seed"])
                    row.update(name=name,loop=int(period is not None),period=period)
                    episodes.append(dict(**tag,**compact(row),loss_count=len(ee),
                        first_gap=row["until_collision"],last_gap=ee[-1]["hit_in"] if ee else None,
                        recovery_count=sum(x["recovery"] is not None for x in ee)))
                    events.extend(dict(**key,**e) for e in ee)
                    for band,v in vv.items():
                        trial.update(v)
                        visits.append(dict(**key,band=int(band),**v))
                    for band,(n,imm,tail,loss) in zip(prev.LOW,row["bands"],strict=True):
                        if n:
                            interventions.append(dict(**key,band=band,steps=n,immediate=imm,retreat=tail,
                                                      total=imm+tail))
                assert trial["steps"]==sum(x["steps"] for x in rows)
                assert trial["loss"]==sum(len(x["losses"]) for x in rows)
                trials.append(dict(**tag,name=name,**summary(rows,trial)))
                overall.update(trial)
                group.extend(rows)
                p.update(evaluated=len(episodes))
                print(split,mode,name,trial["steps"],trial["loss"],flush=True)
            results.append(dict(**tag,**summary(group,overall)))
    for name,data in (("episodes",episodes),("losses",events),("trials",trials),("results",results)):
        table(name,data)
    bands,adjusted = standardize(visits)
    table("bands",bands)
    table("standardized",adjusted)
    raw,std = standardize(interventions,True)
    table("interventions",raw)
    table("assistance",std)
    paired(trials)
    save(ROOT/"by_episode.json",visits)


def summary(rows,v):
    s = prior.summary(rows)
    return dict(**s,under30=sum(r["food_eaten"]<30 for r in rows),
                steps_per_food=prior.avg(r["steps"]/r["food_eaten"] for r in rows if r["food_eaten"]),
                loops=sum(r["loop"] for r in rows),loop_rate=mean(r["loop"] for r in rows),
                first=v["loss"]-v["repeat"],repeat=v["repeat"],recovered=v["recovered"],
                relost=v["relost"],opportunities=v["opportunities"],preventable=v["preventable"],
                **measures(v))


def standardize(rows,assist=False,*,methods=ALL,conditions=CONDITIONS):
    """Direct standardization on common support, conditional rates weighted by exposure at risk."""
    aggregate = defaultdict(Counter)
    for row in rows:
        v = aggregate[row["split"],row["mode"],row["method"],row["band"]]
        v.update({k:x for k,x in row.items() if k not in ("split","mode","method","name","seed","band")})
    bands,adjusted = [],[]
    for split,mode in conditions:
        values = {}
        for (s,k,m,b),v in sorted(aggregate.items()):
            if s!=split or k!=mode:
                continue
            rates = ({j+"1k":1000*v[j]/v["steps"] for j in ("total","immediate","retreat")}
                     if assist else measures(v))
            # A missing event counter is a zero count. Only a rate with no
            # denominator is undefined.
            if not assist:
                for field in ("loss","repeat","preventable","ate_loss","recovered","relost",
                              "observed10","observed30","observed50","hit10","hit30","hit50"):
                    v.setdefault(field,0)
            bands.append(dict(split=s,mode=k,method=m,band=b,**v,**rates))
            values[m,b] = v,rates
        for metric in rates:
            exposure = {"recovery_rate":"loss","reloss_rate":"recovered","meal_loss":"meals",
                        "maintained_loss":"maintainable","opportunity_loss":"opportunities",
                        **{f"collision{w}":f"observed{w}" for w in (10,30,50)}}.get(metric,"steps")
            for low in (3,40):
                support = [b for b in sorted({j for _,j in values}) if b>=low and
                           all((m,b) in values and values[m,b][1][metric] is not None for m in methods)]
                weight = {b:sum(values[m,b][0][exposure] for m in methods) for b in support}
                for m in methods:
                    adjusted.append(dict(split=split,mode=mode,method=m,minimum=low,metric=metric,
                        adjusted=ratio(sum(weight[b]*values[m,b][1][metric] for b in support),sum(weight.values())),
                        support=" ".join(map(str,support)),exposure=exposure,pooled=sum(weight.values())))
    return bands,adjusted


def interval(ds):
    assert len(ds)==3
    lo,hi = np.percentile([mean(v) for v in product(ds,repeat=3)],[2.5,97.5])
    return dict(mean=mean(ds),sd=stdev(ds),positive=sum(x>0 for x in ds),lower=float(lo),upper=float(hi))


def paired(trials):
    by_key = {(x["split"],x["mode"],x["name"]):x for x in trials}
    rows,intervals = [],[]
    for split,mode in CONDITIONS:
        for a,b in PAIRS:
            key = dict(split=split,mode=mode,comparison=a+"-"+b)
            differences = []
            for l,s in LABELS.items():
                x,y = [by_key[split,mode,m+"-"+l] for m in (a,b)]
                d = {k:x[k]-y[k] for k in ("score","life","avoidable","trapped","repeat1k","per1k",
                                             "rate","reach_50","reach_60","under30","clear")}
                rows.append(dict(**key,seed=s,left=x["score"],right=y["score"],**d))
                differences.append(d)
            for k in d:
                intervals.append(dict(**key,metric=k,**interval([v[k] for v in differences])))
    table("paired",rows)
    table("intervals",intervals)

def classification(y,pred):
    c = np.bincount(3*y+pred,minlength=9).reshape(3,3)
    out = dict(n=len(y),accuracy=ratio(int(c.trace()),len(y)))
    for i,k in enumerate(("forward","left","right")):
        a = int(c[i,i])
        rows = int(c[i].sum())
        cols = int(c[:,i].sum())
        out[k+"_precision"] = ratio(a,cols)
        out[k+"_recall"] = ratio(a,rows)
        out[k+"_f1"] = ratio(2*a,rows+cols)
    return out


def diagnostic(p,pool):
    p.stage("evaluation",detail="独立D2盤面の収集・診断専用",evaluated=0,total_evaluations=384)
    d = partition()
    keys = []
    for i,l in enumerate(LABELS):
        key = "diagnostic-"+l
        collect(p,pool,key,model("D2-"+l,3),d["diagnostic"][128*i:128*i+128],"evaluation")
        keys.append(key)
    teacher,starts = bc.dataset(bc.VALID)
    train_rows,offsets = bc.dataset(bc.TRAIN)
    groups = {"teacher":(teacher,bc.Boards(teacher,starts,"cuda")),
              "train":(train_rows,bc.Boards(train_rows,offsets,"cuda"))}
    for source,root in (("I0",prev.ROOT),("D2",ROOT)):
        labels,b = train.extra(keys,root)
        assert set(labels["seed"])<=set((train.partition() if source=="I0" else d)["diagnostic"])
        groups[source] = labels,train.append_boards(None,labels,b)
    metrics,prefix = [],[]
    p.stage("evaluation",detail="再計画盤面・元教師軌跡での模倣性能",evaluated=0,total_evaluations=21)
    count = 0
    for l in LABELS:
        for m in ALL:
            name = m+"-"+l
            for r in ([3] if m=="D2" else [4,5,6]):
                guarded(p,1024)
                net = model(name,r)
                for src,(labels,boards) in groups.items():
                    if src=="train" and r not in (3,6):
                        continue
                    p.update(detail=f"{name} R{r} {src} {len(labels):,}件")
                    scores = bc.predict(net,boards)
                    assert np.isfinite(scores).all()
                    pred = scores.argmax(1)
                    masks = {"all":np.ones(len(labels),bool)}
                    if src in ("teacher","train"):
                        masks["different"] = labels["diff"]!=0
                        if src=="teacher":
                            _,first = ev.agreement(name,r,labels,starts,pred)
                            prefix.extend(first)
                    else:
                        masks["disagree"] = labels["agree"]==0
                        masks["first_loss"] = labels["group"]==0
                        masks["focus"] = labels["group"]==FOCUS
                        masks["loss_related"] = masks["first_loss"]|masks["focus"]
                        masks["avoidable_loss"] = ((labels["tails"]!=0)&
                            ((labels["tails"] & (1<<labels["student"]))==0)&
                            ((labels["legal"] & (1<<labels["student"]))!=0))
                    for lo,hi in zip(BANDS,(*BANDS[1:],401)):
                        masks[str(lo)] = (labels["length"]>=lo)&(labels["length"]<hi)
                    for k,mask in masks.items():
                        metrics.append(dict(name=name,round=r,source=src,group=k,
                                            **classification(labels["act"][mask],pred[mask])))
                    guarded(p)
                count += 1
                p.update(evaluated=count)
    table("diagnostic",metrics)
    table("first",prefix)


def check_labels(p,pool):
    p.stage("test",detail="既存B2と新旧の抽出・圧縮照合",evaluated=0,total_evaluations=27)
    checked = []
    for l in LABELS:
        for r in range(1,7):
            for m in (["D2"] if r<4 else METHODS):
                key = f"{m}-{l}-{r}"
                root = prev.ROOT if r<4 else ROOT
                work = root/"collections"/key
                rollouts = read(work/"roll.json")["rows"]
                assert [x["seed"] for x in rollouts]==read(work/"seeds.json")
                if m=="D4":
                    control = ROOT/"collections"/f"D3-{l}-{r}"
                    assert read(control/"seeds.json")==read(work/"seeds.json")
                    if r==4:
                        assert read(control/"roll.json")["rows"]==rollouts
                with np.load(work/"labels.npz") as file:
                    records,coords = file["rows"],file["body"]
                take = pos = ref = 0
                for j,row in enumerate(rollouts):
                    if not j%64:
                        guarded(p)
                        p.update(detail=f"再計画と復元 {key} {j}/{len(rollouts)}")
                    seen = set()
                    for i,b,d,f,h,_,a in ev.states(row):
                        if not h:
                            seen.clear()
                        if take<len(records) and (row["seed"],i+1)==(records[take]["seed"],records[take]["step"]):
                            record = records[take]
                            assert tuple(coords[pos:pos+len(b)][::-1].tolist())==b
                            assert (len(b),d,f,h,a,len(seen),b in seen)==tuple(record[k] for k in
                                ("length","face","food","hunger","student","history","repeat"))
                            if not j%32 or record["kind"]!=0 or record["group"]==FOCUS:
                                route,kind = ev.replanning(b,d,f,h,seen)
                                assert kind==train.KINDS[record["kind"]] and route[0]==record["act"]
                                ref += 1
                            pos += len(b)
                            take += 1
                        seen.add(b)
                assert take==len(records) and pos==len(coords)
                digest = sha(work/"labels.npz")
                if r<4:
                    assert digest==next(x["sha256"] for x in read(prev.PUBLIC/"labels_verified.json") if x["key"]==key)
                checked.append(dict(key=key,rows=take,queried_by_reference=ref,exact=True,sha256=digest))
                p.update(evaluated=len(checked),total_evaluations=27)
    table("labels_verified",checked)

def exposure(p,pool):
    """Tabulate query vs actual exposure without altering any draw or model."""
    p.stage("aggregation",detail="退路イベントと実際の投入数を区分",evaluated=0,total_evaluations=18)
    items = []
    for stat in read(PUBLIC/"collection.json"):
        name = stat["key"]
        folder = ROOT/"collections"/name
        with np.load(folder/"labels.npz") as f:
            records = f["rows"]
        for label,select in [("all",np.ones(len(records),bool)),("focus",records["group"]==FOCUS),
                             ("event", (records["group"]==FOCUS)&(records["tails"]!=0)&
                              ((records["tails"] & (1<<records["student"]))==0))]:
            selected = records[select]
            accepted = selected[selected["outcome"]==0]
            items.append(dict(name=name[:4],round=int(name[-1]),group=label,n=len(selected),accepted=len(accepted),
                games=len(np.unique(accepted["seed"])),disagree=int((accepted["agree"]==0).sum()),
                keep=int(((accepted["tails"] & (1<<accepted["act"]))!=0).sum()),
                keep_all=int(((selected["tails"] & (1<<selected["act"]))!=0).sum()),
                repeated=stat.get("missing_again",0) if label=="focus" else None,
                direct=stat.get("missing_direct",0) if label=="focus" else None))
        p.update(evaluated=len(items)//3)
    table("exposure",items)
    priors = read(PUBLIC/"prior_bands.json")
    bands = []
    for s in ("fixed","new"):
        for b in BANDS:
            vv = Counter()
            for row in priors:
                if row["split"]==s and row["target"] and row["band"]==b:
                    vv.update({k:x for k,x in row.items() if k not in ("split","trial","target","seed","band") and x})
            if vv:
                bands.append(dict(split=s,band=b,steps=vv["steps"],losses=vv["loss"],
                                  opportunities=vv["opportunities"],repeat=vv["repeat"],
                                  recovered=vv["recovered"],relost=vv["relost"],**measures(vv)))
    table("prior_rates",bands)

def breakdown(p,pool):
    p.stage("aggregation",detail="体長40以上と全体の分母を確認")
    bands,adjusted = standardize(read(ROOT/"by_episode.json"))
    assert adjusted==read(PUBLIC/"standardized.json")
    table("bands",bands)
    rows = []
    for split,mode in CONDITIONS:
        for m in ALL:
            for low in (3,40):
                v = Counter()
                for r in bands:
                    if r["split"]==split and r["mode"]==mode and r["method"]==m and r["band"]>=low:
                        v.update({k:x for k,x in r.items() if type(x)==int and k!="band"})
                rows.append(dict(split=split,mode=mode,method=m,minimum=low,**v,**measures(v)))
    table("exposure_rates",rows)
