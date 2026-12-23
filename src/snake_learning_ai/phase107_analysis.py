"""Use paired trial means as sampling units. Spatial signals are never policy inputs."""
from collections import defaultdict
import csv
from statistics import mean

import numpy as np

from . import phase102, phase103, phase106
from .comparison import write_table
from .game import SnakeGame
from .phase103 import guard, load_protocol, read, replace_result
from .phase103_report import moving
from .phase106 import SEEDS, MODES
from .phase106_analysis import episode, summarize, ratio
from .phase107 import ROOT, PUBLIC, PLAN, NAMES, START, STOP, STEPS
from .phase107_eval import METHODS, AGES, location, records
from .phase906_space import timed

LETTERS="ABCDE"
BANDS=(3,*range(10,101,10))


def table(key,rows):
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def prior_csv():
    with (phase102.PUBLIC/"fixed.csv").open(encoding="utf8") as stream:
        prior={(r["policy"],int(r["seed"])):r for r in csv.DictReader(stream) if r["group"] in METHODS}
    assert len(prior)==1000
    clean={}
    for method,expected in zip(METHODS,[(39.410,12,40.324,80),(39.288,25,41.280,56)]):
        group=[r for (name,_),r in prior.items() if name.startswith(method)]
        assert len(group)==500
        clean[method]={(r["train_seed"],r["seed"]):int(r["food_eaten"]) for r in group if r["loop"]=="False"}
        x=clean[method].values()
        assert (mean(int(r["food_eaten"]) for r in group),500-len(x),round(mean(x),3),sum(v<30 for v in x))==expected
    common=clean["AS1"].keys() & clean["AS2"].keys()
    assert len(common)==463 and round(mean(clean["AS2"][k]-clean["AS1"][k] for k in common),3)==1.145
    return prior


def loss_windows(t,end):
    """Time zero is the first pre-action state that no longer has the tail path."""
    lost=np.r_[False,t["tail"][:-1] & ~t["tail"][1:]]
    remaining=len(t)-np.arange(len(t))
    counts=[lost]
    for h in (10,50):
        known=lost & ((remaining>=h) | (end!="no_food_limit"))
        counts.extend([known,known & (remaining<=h) & end.endswith("_collision")])
    return counts


def measure(t,end,accum):
    n=t["length"]
    for j,col in enumerate(loss_windows(t,end)[1:]):
        accum[j]+=np.bincount(n,weights=col,minlength=401)
    legal=~t["terminal"]
    under=np.maximum(0.,-1.-t["u"][legal])
    food=(t["reward"]==1).any(axis=1)
    skipped=food & (t["reward"][np.arange(len(t)),t["action"]]!=1)
    unique=t["origin"]<0
    safe=t["reward"]!=-1
    return dict(safe=int(safe.sum()),q_below=int(((t["q"] < -1)&safe).sum()),
                shortfall=float(under.sum(dtype=np.float64)),maximum_gap=float(under.max(initial=0)),
                chances=int(food.sum()),passes=int(skipped.sum()),
                unique_chances=int((food & unique).sum()),unique_passes=int((skipped & unique).sum()))


def dynamic_samples(t,seed,accum,config):
    game=SnakeGame(config,np.random.default_rng(seed))
    for i,a in enumerate(t["action"]):
        if i%10==0:
            body=tuple(y*20+x for x,y in game.snake)
            assert len(body)==t["length"][i]
            reach=timed(body,game.direction,int(game.board.argmax()))
            accum[:,len(body)]+=(1,reach["reach10"],reach["reach50"],reach["tail10"],reach["tail50"])
        game.advance(int(a))
    assert game.end_reason is not None


def sensitivity(t,order,accum):
    # Decision immediately before the observed intact -> lost transition.
    before=np.r_[t["tail"][:-1]&~t["tail"][1:],False]
    length=t["length"]
    for j in range(2):
        alt=order[:,j]
        changed=alt["action"]!=t["action"]
        for k,col in enumerate((np.ones(len(t)),(~t["terminal"]).sum(axis=1),alt["abs_u"],
                                alt["abs_q"],changed,before,changed & before)):
            accum[j,k]+=np.bincount(length,weights=col,minlength=401)


def bands():
    yield "all",slice(None)
    for k in BANDS:
        yield str(k),slice(k,10 if k==3 else k+10 if k<100 else None)
    for k in (30,40,50,60,70):
        yield str(k)+"+",slice(k,None)


def spatial_rows(exposure,order,dynamic,norms,ages=AGES):
    space,diagnostic,release=[],[],[]
    for m in ages:
        for letter in ["all",*LETTERS]:
            selected=LETTERS if letter=="all" else [letter]
            for mode in MODES:
                by_method={method:sum(exposure[m,method+"-"+s,mode] for s in selected) for method in METHODS}
                common=np.minimum(*(x[0] for x in by_method.values()))
                for method,x in by_method.items():
                    for label,sl in bands():
                        for adjusted in (False,True):
                            block=x[:,sl]
                            if adjusted:
                                block=block/np.maximum(1,block[0])*common[sl]
                            n,loss,tail,split,area,food,hit,n10,h10,n50,h50=map(float,block.sum(axis=1))
                            space.append(dict(method=method,m=m,mode=mode,letter=letter,band=label,
                                matched=adjusted,n=int(n),lost=loss,hits=hit,loss_1k=ratio(loss*1000,n),
                                collision_1k=ratio(hit*1000,n),tail=ratio(tail,n),split=ratio(split,n),
                                free=ratio(area,n),n10=n10,h10=h10,collision10=ratio(h10,n10),
                                n50=n50,h50=h50,collision50=ratio(h50,n50),steps_food=ratio(n,food)))
            for label,sl in bands():
                for method in METHODS:
                    a=sum(dynamic[m,method+"-"+s][:,sl] for s in selected)
                    n,r10,r50,t10,t50=map(int,a.sum(axis=1))
                    release.append(dict(method=method,m=m,letter=letter,band=label,samples=n,
                        reach10=ratio(r10,n),reach50=ratio(r50,n),tail10=ratio(t10,n),tail50=ratio(t50,n)))
                for j,variant in enumerate(("zero","reverse")):
                    a=sum(order[m,"AS2-"+s][j,:,sl] for s in selected)
                    n,valid,u,q,changed,lost,flips=map(float,a.sum(axis=1))
                    diagnostic.append(dict(m=m,letter=letter,variant=variant,band=label,n=int(n),
                        valid=int(valid),u_mae=ratio(u,valid),q_mae=ratio(q,3*n),changed=int(changed),
                        agreement=ratio(n-changed,n),change_rate=ratio(changed,n),before_loss=int(lost),
                        changed_before_loss=int(flips),before_rate=ratio(flips,lost),
                        norm=mean(norms[m,"AS2-"+s] for s in selected)))
    return space,diagnostic,release


def collect(p,*,ages=AGES,output=table,folder=location,reader=records):
    prior=prior_csv()
    data,events,cycles={},[],[]
    exposure=defaultdict(lambda:np.zeros((11,401)))
    order=defaultdict(lambda:np.zeros((2,7,401)))
    dynamic=defaultdict(lambda:np.zeros((5,401)))
    norms={}
    config=load_protocol().config
    old={(x["m"],x["trial"],x["mode"],x["seed"]):x for x in read(phase106.PUBLIC/"fixed.json") if x["m"] in ages}
    assert len(old)==2000*len(ages)
    for m in ages:
        for method in METHODS:
            for letter in LETTERS:
                trial=method+"-"+letter
                path=folder(m,trial)
                if method=="AS2":
                    norms[m,trial]=read(path/"evaluated.json")["order_norm"]
                for i,seed in enumerate(SEEDS):
                    if i%10==0:
                        guard(p,768)
                        p.update(trial=trial,seed=NAMES["AS2-"+letter],detail=f"空間・循環・順序感度 {trial} {m}M {i}/100")
                    group=reader(m,trial,seed)
                    for mode,(t,info) in group.items():
                        meta=dict(m=m,trial=trial,train_seed=NAMES["AS2-"+letter],seed=seed,mode=mode,method=method)
                        x=exposure[m,trial,mode]
                        row=episode(meta,t,info,x[:7],events,cycles)
                        if method=="AS1":
                            ref=old[m,trial,mode,seed]
                            assert all(v==ref[k] for k,v in row.items() if k!="method")
                        row.update(measure(t,info["end_reason"],x[7:]))
                        data[method,m,mode,letter,seed]=row
                        if mode=="F0":
                            if m==1:
                                r=prior[trial,seed]
                                assert all(str(row[k])==r[k] for k in ("food_eaten","steps","length","end_reason","train_seed"))
                                assert bool(row["cycles"])==(r["loop"]=="True")
                            dynamic_samples(t,seed,dynamic[m,trial],config)
                            if method=="AS2":
                                with np.load(path/f"{seed}.npz",allow_pickle=False) as z:
                                    sensitivity(t,z["order"],order[m,trial])
    assert len(data)==4000*len(ages)
    output("fixed",list(data.values()))
    output("cycles",cycles)
    output("interventions",[r for r in events if r["floor_changed"] or r["escape"]])
    metrics=spatial_rows(exposure,order,dynamic,norms,ages)
    for key,rows in zip(("space","order","release"),metrics):
        output(key,rows)
    return data,cycles,metrics


def summary(data,cycles,*,ages=AGES,output=table):
    rows=[]
    for m in ages:
        for method in METHODS:
            for mode in MODES:
                for letter in ["all",*LETTERS]:
                    trials=[method+"-"+s for s in (LETTERS if letter=="all" else letter)]
                    sample=[r for r in data.values() if r["m"]==m and r["trial"] in trials and r["mode"]==mode]
                    escaped=[c for c in cycles if c["m"]==m and c["trial"] in trials and c["mode"]==mode and c["escaped"]]
                    plain=[r["food_eaten"] for r in sample if not r["cycles"]]
                    out=summarize(sample)
                    sums={k:sum(r[k] for r in sample) for k in ("safe","q_below","chances","passes","unique_passes","unique_chances")}
                    rows.append(dict(method=method,m=m,mode=mode,letter=letter,**out,**sums,
                        no_loop_n=len(plain),no_loop_score=mean(plain) if plain else None,
                        no_loop_lt30=sum(x<30 for x in plain),no_loop_lt30_rate=ratio(sum(x<30 for x in plain),len(plain)),
                        gain_after_escape=mean(r["gain"] for r in escaped) if escaped else None,
                        again=sum(c["another"] for c in escaped),
                        u_low_rate=ratio(out["low"],out["candidates"]),q_low_rate=ratio(sums["q_below"],sums["safe"]),
                        max_gap=max(r["maximum_gap"] for r in sample),
                        mean_gap=ratio(sum(r["shortfall"] for r in sample),out["low"]),
                        skip_rate=ratio(sums["passes"],sums["chances"]),
                        unique_skip_rate=ratio(sums["unique_passes"],sums["unique_chances"])))
    output("summary",rows)
    output("reference",[x for x in read(phase106.PUBLIC/"summary.json") if x["m"]>max(ages) and x["trial"]=="all"])
    return rows


def loop_class(left,right):
    return ("neither","AS1_only","AS2_only","both")[int(bool(left))+2*int(bool(right))]


def paired(data):
    from .phase103_report import bootstrap
    categories=[]
    pairs=[]
    intervals=[]
    sensitivity_rows=[]
    for m in AGES:
        for letter in ["all",*LETTERS]:
            matched=[(data["AS1",m,"F0",s,i],data["AS2",m,"F0",s,i])
                     for s in (LETTERS if letter=="all" else letter) for i in SEEDS]
            total=0
            for label in ("neither","AS1_only","AS2_only","both"):
                diff=[b["food_eaten"]-a["food_eaten"] for a,b in matched
                      if loop_class(a["cycles"],b["cycles"])==label]
                total+=len(diff)
                categories.append(dict(m=m,letter=letter,category=label,n=len(diff),
                    delta=mean(diff) if diff else None,contribution=sum(diff)/len(matched)))
            assert total==len(matched)
    table("loop_pairs",categories)

    def compare(title,terms):
        deltas=[]
        for s in LETTERS:
            effects=[sum(weight*data[method,m,mode,s,i]["food_eaten"] for weight,method,m,mode in terms)
                     for i in SEEDS]
            pairs.append(dict(contrast=title,letter=s,seed=NAMES["AS2-"+s],delta=mean(effects),
                              up=sum(x>0 for x in effects),down=sum(x<0 for x in effects),same=effects.count(0)))
            deltas.append(mean(effects))
        lo,hi=bootstrap(deltas,PLAN["bootstrap"])
        intervals.append(dict(contrast=title,delta=mean(deltas),lo=lo,hi=hi,positive=sum(v>0 for v in deltas)))
        for j,s in enumerate(LETTERS):
            sensitivity_rows.append(dict(contrast=title,omitted=s,delta=mean(deltas[:j]+deltas[j+1:])))
    for mode in MODES:
        for method in METHODS:
            compare(f"{method} {mode} 2M-1M",[(1,method,2,mode),(-1,method,1,mode)])
        for m in AGES:
            compare(f"AS2-AS1 {m}M {mode}",[(1,"AS2",m,mode),(-1,"AS1",m,mode)])
            if mode=="F0":
                continue
            for method in METHODS:
                compare(f"{method} {m}M {mode}-F0",[(1,method,m,mode),(-1,method,m,"F0")])
            compare(f"AS2-AS1 {m}M {mode}-F0",[(1,"AS2",m,mode),(-1,"AS2",m,"F0"),
                                               (-1,"AS1",m,mode),(1,"AS1",m,"F0")])
    table("pairs",pairs)
    table("intervals",intervals)
    table("leave_one_out",sensitivity_rows)


def learning():
    dev=read(phase103.PUBLIC/"development.json")
    probes=read(phase103.PUBLIC/"stability.json")
    dev.extend(d for d in read(phase102.PUBLIC/"development.json") if d["group"]=="AS2")
    probes.extend(r for r in read(phase102.PUBLIC/"stability.json") if r["name"].startswith("AS2-"))
    logs=read(phase103.PUBLIC/"training.json")
    runtimes=[]
    for name in NAMES:
        folder=ROOT/name
        assert read(folder/"verified.json")["exact"]
        for step in STEPS:
            sample=read(folder/f"dev-{step}.json")["rows"]
            assert [x["seed"] for x in sample]==list(load_protocol().seeds("development"))
            dev.append(dict(group="AS2",name=name,step=step,n=len(sample),
                            score=mean(r["food_eaten"] for r in sample),
                            survival=mean(r["survival_steps"] for r in sample)))
            probes.append(read(folder/f"probe-{step}.json"))
        for step in range(START+10000,STOP+1,10000):
            row=read(folder/f"log-{step}.json")
            logs.append(dict(row,terminal_fraction=1-row["valid"]/(64*row["attempts"])))
    assert len(dev)==len(probes)==200 and len(logs)==1000
    for method in METHODS:
        for letter in LETTERS:
            trial=method+"-"+letter
            folder=(phase103.ROOT if method=="AS1" else ROOT)/trial
            rows=[r for r in logs if r["name"]==trial]
            train=sum(r["seconds"] for r in rows)
            models=sorted((folder/"models").glob("*.pt"))
            checkpoints=sorted((folder/"checkpoints").glob("*.pt"))
            assert len(models)==10 and len(checkpoints)==2
            runtimes.append(dict(method=method,trial=trial,train=train,speed=1000000/train,
                dev=sum(read(folder/f"dev-{s}.json")["seconds"] for s in STEPS),
                save=sum(r["save_s"] or 0 for r in rows),rss=max(r["rss_mib"] for r in rows),
                vram=max(r["vram_used_mib"] for r in rows),min_commit=min(r["min_commit_mib"] for r in rows),
                models_bytes=sum(p.stat().st_size for p in models),checkpoints_bytes=sum(p.stat().st_size for p in checkpoints),
                loss=mean(r["loss"] for r in rows),grad=mean(r["grad"] for r in rows),
                updates=rows[-1]["updates"],skipped=sum(r["skipped"] for r in rows)))
    curves,thresholds=[],[]
    for method in METHODS:
        group=[]
        for step in range(100000,STOP+1,100000):
            trials=[d for d in dev if d["step"]==step and d["group"]==method]
            assert len(trials)==5
            group.append(dict(method=method,step=step,score=mean(d["score"] for d in trials),
                              survival=mean(d["survival"] for d in trials)))
        moving(group,3)
        curves.extend(group)
        for level in PLAN["thresholds"]:
            first={k:next((r["step"] for r in group if r[k]!=None and r[k]>=level),None)
                   for k in ("score","moving")}
            thresholds.append(dict(method=method,threshold=level,**first))
    for key,items in (("development",dev),("curve",curves),("thresholds",thresholds),("training",logs),
                      ("stability",probes),("runtime",runtimes)):
        table(key,items)
    return curves,runtimes


def analyze(p):
    p.stage("aggregation",detail="同一予算比較・順序面の分布外診断")
    assert read(ROOT/"fixed-verified.json")==dict(checked=4000,reference=500)
    data,cycles,metrics=collect(p)
    guard(p,768)
    stats=summary(data,cycles)
    paired(data)
    curves,times=learning()
    from .phase107_plots import plots
    plots(curves,times,stats,*metrics)
