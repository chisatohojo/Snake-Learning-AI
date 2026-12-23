"""Food intervals and policy diagnostics. Never treat steps as independent trials."""
from collections import defaultdict
from statistics import mean,median,stdev

import numpy as np

from .phase106_analysis import ratio
from .phase111 import (ROOT,PUBLIC,PLAN,INF,MODES,METRICS,NAMES,EXTRA,SEEDS,
                       load,file,guard,read,table,replace_result)

HUNGER = [50,100,200,300,400]
BANDS = PLAN["lengths"]
FLAGS = ("blocked","incompatible","no_shorter","declined","declined_d1","adjacent",
         "repeat","intervention","skip","progress","progress_d1","joint","tail","fragmented",
         "adjacent_taken","adjacent_refused","can_advance","can_advance_d1","has_path",
         "late","changed","tie","fallback","unreachable","diff_rule","tie_diff","fallback_diff",
         "escape","food","same_as_straight","safe_without_path","first_switch")


def band(length):
    return str(max(x for x in BANDS if x<=length))


def flags(t,rule=False):
    i = np.arange(len(t))
    idx = i,t["action"]
    route = t["paths"]
    possible = route & (t["d2"]!=INF)
    exists = t["bfs"]!=INF
    closer = t["d2"]<t["bfs"][:,None]
    near = t["d1"]<t["man"][:,None]
    safe_move = (route & closer).any(1)
    safe_near = (route & near).any(1)
    obtained = t["reward"][idx]==1
    adjacent = t["man"]==1
    diff = t["g4"]!=t["action"]
    z = np.zeros(len(t),dtype=bool)
    return dict(blocked=~exists, incompatible=exists & ~possible.any(1),
        no_shorter=exists & ~safe_move, declined=safe_move & ~closer[idx],
        declined_d1=safe_near & ~near[idx], adjacent=adjacent,repeat=t["origin"]>=0,
        intervention=z if rule else t["g0"]!=t["f3"],
        skip=z if rule else (t["reward"][i,t["f3"]]==1)&~obtained,
        progress=closer[idx], progress_d1=near[idx], joint=possible.any(1), tail=t["tail"],
        fragmented=t["split"],adjacent_taken=adjacent & obtained,adjacent_refused=adjacent & ~obtained,
        can_advance=safe_move,can_advance_d1=safe_near,has_path=exists,late=t["hunger"]>=100,
        changed=z if rule else t["action"]!=t["g0"],tie=t["tie"],fallback=t["fallback"],
        unreachable=t["why"]==5,diff_rule=diff,tie_diff=t["tie"] & diff,
        fallback_diff=t["fallback"] & diff, escape=t["why"]==2,food=obtained,
        same_as_straight=t["action"]==0, safe_without_path=~route.any(1),
        first_switch=t["hunger"]==100)


def diagnostics(p):
    p.stage("aggregation",detail="G0 無餌終了20万手と成功区間の照合")
    counts = np.zeros((2,401,1+len(FLAGS)),np.int64)
    episodes = []
    exclusive = ["adjacent","blocked","no_shorter","declined","progress"]
    categories = np.zeros((2,len(exclusive)),np.int64)
    for j,name in enumerate(NAMES):
        for k,seed in enumerate(SEEDS):
            if k%10==0:
                guard(p,768)
                p.update(detail=f"無餌400手と成功区間 {j*100+k}/500")
            t,end = load(file("fixed",name,"G0",seed))
            assert end["end_reason"]=="no_food_limit" and np.array_equal(t["hunger"][-400:],np.arange(400))
            assert len(t)==400 or t["reward"][-401,t["action"][-401]]==1
            f = flags(t)
            assert tuple(f)==FLAGS
            episodes.append(dict(trial=name,seed=seed,score=end["food_eaten"],
                                 **{key:int(mask[-400:].sum()) for key,mask in f.items()}))
            group = np.select([f["adjacent"],f["blocked"],f["no_shorter"],f["declined"]],
                              [0,1,2,3],default=4)
            for z,sl in enumerate([slice(-400,None),slice(None,-400)]):
                n=t["length"][sl]
                categories[z]+=np.bincount(group[sl],minlength=len(exclusive))
                counts[z,:,0]+=np.bincount(n,minlength=401)
                for col,mask in enumerate(f.values(),1):
                    counts[z,:,col]+=np.bincount(n[mask[sl]],minlength=401)
    table("last400",episodes)
    common = counts[:,:,0].min(0)
    stats = []
    for col,flag in enumerate(FLAGS,1):
        for z,label in enumerate(["timeout","success"]):
            den = counts[z,:,0]
            num = counts[z,:,col]
            stats.append(dict(group=label,indicator=flag,n=int(den.sum()),count=int(num.sum()),
                rate=float(num.sum()/den.sum()),matched_n=int(common.sum()),
                matched_rate=float(np.average(num/np.maximum(den,1),weights=common)),
                episodes=sum(x[flag]>0 for x in episodes) if not z else None))
    table("diagnosis",stats)
    table("exclusive",[dict(group=label,category=key,n=int(categories[z].sum()),
                            count=int(categories[z,k]),rate=float(categories[z,k]/categories[z].sum()))
                      for z,label in enumerate(["timeout","success"]) for k,key in enumerate(exclusive)])

def segments(t):
    # A segment starts after the previous draw and includes its eating move or terminal step.
    starts = np.flatnonzero(t["hunger"]==0)
    stops = np.r_[starts[1:],len(t)]
    last = stops-1
    success = t["reward"][last,t["action"][last]]==1
    return starts,stops,success


def outcome(t,end,split,trial,mode):
    f = flags(t,mode=="G4")
    loss = t["tail"][:-1] & ~t["tail"][1:]
    back = ~t["tail"][:-1] & t["tail"][1:]
    starts,stops,success = segments(t)
    times = stops-starts
    assert success.sum()==end["food_eaten"] and len(times)==int(success.sum())+int(not end["won"])
    assert np.all(times<=400)
    late = times>100
    return dict(split=split,trial=trial,mode=mode,**end,losses=int(loss.sum()),recoveries=int(back.sum()),
                loop=bool(f["repeat"].any()),segments=len(starts),late_n=int(late.sum()),
                late_success=int((late & success).sum()),late_wait=int((times[late & success]-100).sum()),
                **{k:int(f[k].sum()) for k in ("tail","changed","tie","fallback","unreachable",
                    "diff_rule","tie_diff","fallback_diff","intervention","escape","skip","joint","progress")})


def summarize(group):
    scores=[r["food_eaten"] for r in group]
    averages=[mean(r["food_eaten"] for r in group if r["trial"]==trial)
              for trial in sorted({r["trial"] for r in group})]
    n = len(scores)
    def total(key):
        return sum(x[key] for x in group)
    steps = total("steps")
    per_food = [x["steps"]/x["food_eaten"] for x in group if x["food_eaten"]]
    row = dict(n=n,score=mean(scores),median=median(scores),maximum=max(scores),minimum=min(scores),
        sd=stdev(averages) if len(averages)>1 else None,survival=total("survival_steps")/n,
        steps=steps,steps_per_food=mean(per_food) if per_food else None,positive=len(per_food),
        occupancy=total("occupancy")/n,peak_occupancy=max(x["occupancy"] for x in group),
        losses=total("losses"),loss_rate=total("losses")/steps,recovered=total("recoveries"),
        recovery_rate=ratio(total("recoveries"),total("losses")),
        episodes_with_loss=sum(x["losses"]>0 for x in group),late_n=total("late_n"),
        late_success=total("late_success"),after100=ratio(total("late_wait"),total("late_success")),
        late_rate=ratio(total("late_success"),total("late_n")))
    for k in ("tail","changed","tie","fallback","unreachable","diff_rule","tie_diff",
              "fallback_diff","intervention","escape","skip","joint","progress"):
        row[k]=total(k)
        row[k+"_rate"]=row[k]/steps
    for k in ("board_filled","wall_collision","self_collision","no_food_limit","loop"):
        row[k]=total(k) if k=="loop" else sum(r["end_reason"]==k for r in group)
        row[k+"_rate"]=row[k]/n
    for score in METRICS:
        row[f"ge{score}"]=sum(x>=score for x in scores)
        row[f"ge{score}_rate"]=row[f"ge{score}"]/n
    return row


def paired(rows):
    diffs,stats=[],[]
    for split,cons in [("fixed",[PLAN["primary"],*PLAN["secondary"]]),
                       ("validation",["G2-G0"])]:
        scores={(x["mode"],x["trial"],x["seed"]):x["food_eaten"] for x in rows if x["split"]==split}
        seeds=SEEDS if split=="fixed" else EXTRA
        for contrast in cons:
            left,right=contrast.split("-")
            if right=="G4":
                units={s:[mean(scores[left,name,s] for name in NAMES)-scores[right,"rule",s]] for s in seeds}
            else:
                units={name:[scores[left,name,s]-scores[right,name,s] for s in seeds] for name in NAMES}
            delta=[mean(d) for d in units.values()]
            meta=dict(split=split,contrast=contrast,unit="environment" if right=="G4" else "training")
            for key,values in units.items():
                diffs.append(dict(**meta,key=key,delta=mean(values),up=sum(v>0 for v in values),
                                  down=sum(v<0 for v in values),equal=values.count(0)))
            boot=PLAN["bootstrap"]
            rng=np.random.default_rng(boot["seed"])
            draws=rng.choice(delta,(boot["draws"],len(delta))).mean(1)
            lo,hi=np.percentile(draws,boot["percentiles"])
            stats.append(dict(**meta,n=len(delta),delta=mean(delta),sd=stdev(delta),
                              positive=sum(d>0 for d in delta),lower=float(lo),upper=float(hi)))
    table("paired",diffs)
    table("intervals",stats)

class Exposure:
    """Add per-step events by exact length and retain successful/censored intervals separately."""
    def __init__(self):
        self.stats=defaultdict(lambda:np.zeros(401))
        self.spans=[]
        self.q_hist=np.zeros(202,dtype=np.int64)

    def add(self,t,seed,rule):
        f=flags(t,rule)
        n=t["length"]
        starts,stops,success=segments(t)
        interval=stops-starts
        for i,(lo,hi) in enumerate(zip(starts,stops)):
            self.spans.append((int(n[lo]),int(interval[i]),bool(success[i]),int(seed),int(lo)))
        d=t["bfs"]
        self.stats["steps"]+=np.bincount(n,minlength=401)
        for k,w in f.items():
            self.stats[k]+=np.bincount(n[w],minlength=401)
        for k,w in dict(area=t["free"],man=t["man"],distance=np.where(d==INF,0,d),
                        safe_tail=t["paths"].sum(1),tail_closer=(t["paths"]&(t["d2"]<d[:,None])).sum(1),
                        finite_choices=(t["paths"]&(t["d2"]<INF)).sum(1),
                        straight_fallback=(t["fallback"] & (t["action"]==0)),
                        left_fallback=(t["fallback"] & (t["action"]==1))).items():
            self.stats[k]+=np.bincount(n,weights=w,minlength=401)
        if not rule:
            for key in ("bounded_q","u"):
                value=t[key][np.arange(len(t)),t["action"]].astype(float)
                self.stats[key]+=np.bincount(n,weights=value,minlength=401)
                self.stats[key+"_sq"]+=np.bincount(n,weights=value*value,minlength=401)
                if key=="bounded_q":
                    self.q_hist+=np.bincount(np.clip(np.floor(value[n>=100]*10).astype(int)+1,0,201),minlength=202)

    def add_group(self,other):
        for key,x in other.stats.items():
            self.stats[key]+=x
        self.spans.extend(other.spans)
        self.q_hist+=other.q_hist

    def summarize(self,lo,hi,label,alignment=None):
        n=self.stats["steps"]
        weights=np.zeros(401)
        weights[lo:hi]=1
        if alignment is not None:
            weights*=alignment/np.maximum(n,1)
        data={k:float((v*weights).sum()) for k,v in self.stats.items()}
        steps=data["steps"]
        def avg(key,den="steps"):
            return ratio(data[key],data[den])
        row=dict(band=label,steps=round(steps),area=avg("area"),man=avg("man"),
                 distance=avg("distance","has_path"),safe_tail=avg("safe_tail"),
                 tail_closer=avg("tail_closer"),finite_choices=avg("finite_choices"),
                 tie_disagreement=avg("tie_diff","tie"),fallback_disagreement=avg("fallback_diff","fallback"),
                 fallback_straight=avg("straight_fallback","fallback"),fallback_left=avg("left_fallback","fallback"))
        for key in FLAGS:
            row[key]=avg(key)
        for key in ("bounded_q","u"):
            value=avg(key) if key in data else None
            row[key]=value
            row[key+"_sd"]=max(0,avg(key+"_sq")-value**2)**.5 if value is not None else None
        if alignment is not None:
            return row
        spans=[(x,y) for k,x,y,_,_ in self.spans if lo<=k<hi]
        duration=[x for x,y in spans if y]
        row.update(intervals=len(spans),successes=len(duration),censored=len(spans)-len(duration),
                   mean=mean(duration) if duration else None,median=median(duration) if duration else None,
                   p95=float(np.percentile(duration,95)) if duration else None)
        for threshold in HUNGER:
            # The food action itself is not a non-eating step.
            count=sum(t-int(ate)>=threshold for t,ate in spans)
            row["h"+str(threshold)]=count
            row["h"+str(threshold)+"_rate"]=ratio(count,len(spans))
        return row


def first_switch(groups,trial,split):
    by_seed=defaultdict(dict)
    for mode,group in groups.items():
        for n,duration,ate,seed,step in group.spans:
            if duration>100 and mode not in by_seed[seed]:
                by_seed[seed][mode]=(n,duration,ate,step)
    out=[]
    for seed,units in by_seed.items():
        for mode in ("G1","G2") if split=="fixed" else ("G2",):
            a,b=units["G0"],units[mode]
            assert (a[0],a[3])==(b[0],b[3])
            out.append(dict(trial=trial,split=split,mode=mode,seed=seed,length=a[0],step=a[3]+100,
                            base_ate=a[2],ate=b[2],base_observed=a[1]-100,observed=b[1]-100,
                            paired_delay=b[1]-a[1] if a[2] and b[2] else None))
    return out

def analyze(p):
    assert read(ROOT/"verified.json")["replayed"]==2600
    diagnostics(p)
    p.stage("aggregation",detail="固定比較と新規環境を分離して集計")
    stats=[]
    exposure=[]
    hist=[]
    rows=[]
    switches=[]
    divergence=[]
    matched=[]
    bands=[(3,401,"all"),(100,401,"100+"),*( (n,m,str(n)) for n,m in zip(BANDS,BANDS[1:]+[401]) )]
    for split,modes,seeds in (("fixed",MODES,SEEDS),("validation",("G0","G2"),EXTRA)):
        sets=defaultdict(dict)
        start=len(rows)
        for mode in modes:
            group=[]
            for trial in (["rule"] if mode=="G4" else NAMES):
                g=sets[trial][mode]=Exposure()
                local=[]
                for i,seed in enumerate(seeds):
                    if not i%10:
                        guard(p,768)
                        p.update(detail=f"{split} {trial} {mode} 餌取得区間 {len(rows)}/3100")
                    t,end=load(file(split,trial,mode,seed))
                    if mode=="G3":
                        # Use G4 on the exact same board until the first differing turn.
                        other,ref=load(file("fixed","rule","G4",seed))
                        n=min(len(t),len(other))
                        delta=np.flatnonzero(t["action"][:n]!=other["action"][:n])
                        j=int(delta[0]) if delta.size else n
                        assert np.array_equal(t["g4"][:j+1],other["action"][:j+1])
                        if j<n:
                            assert t[j]["tie"] or t[j]["fallback"]
                            assert all(np.array_equal(t[k][:j+1],other[k][:j+1])
                                       for k in ("food","dir","length","origin","hunger","paths","d2"))
                        else:
                            assert end==ref
                        divergence.append(dict(trial=trial,seed=seed,shared_steps=j,
                            cause="same" if j==n else "tie" if t[j]["tie"] else "fallback",
                            length=int(t[j]["length"]) if j<n else None,
                            g3=end["food_eaten"],g4=ref["food_eaten"],delta=end["food_eaten"]-ref["food_eaten"]))
                    g.add(t,seed,mode=="G4")
                    r=outcome(t,end,split,trial,mode)
                    rows.append(r)
                    local.append(r)
                group.extend(local)
                if mode!="G4":
                    stats.append(dict(split=split,trial=trial,mode=mode,**summarize(local)))
            stats.append(dict(split=split,trial="all",mode=mode,**summarize(group)))
        table(split,rows[start:])
        for trial in NAMES:
            switches+=first_switch(sets[trial],trial,split)
        for mode in modes:
            overall=Exposure()
            others=Exposure()
            for trial in (["rule"] if mode=="G4" else NAMES):
                g=sets[trial][mode]
                overall.add_group(g)
                if trial!="AS1-D":
                    others.add_group(g)
                if trial!="rule":
                    for lo,hi,label in bands:
                        exposure.append(dict(split=split,trial=trial,mode=mode,**g.summarize(lo,hi,label)))
                    for j,v in enumerate(g.q_hist):
                        hist.append(dict(split=split,trial=trial,mode=mode,bin=j,count=int(v)))
            for lo,hi,label in bands:
                exposure.append(dict(split=split,trial="all",mode=mode,**overall.summarize(lo,hi,label)))
            if mode!="G4":
                d=sets["AS1-D"][mode]
                common=np.minimum(d.stats["steps"],others.stats["steps"])
                for trial,g in (("D",d),("ABCE",others)):
                    for lo,hi,label in bands:
                        matched.append(dict(split=split,trial=trial,mode=mode,**g.summarize(lo,hi,label,common)))
    table("lengths",exposure)
    table("d_matched",matched)
    table("q_hist",hist)
    table("first_switch",switches)
    table("divergence",divergence)
    table("summary",stats)
    paired(rows)
    audit_details(p)
    from .phase111_plots import plots
    plots()

def audit_details(p):
    """Portable local per-step supplement to the structured NPZs, plus all G4 collisions."""
    import csv
    import gzip
    p.stage("aggregation",detail="最後の20万手とG4衝突の明細を照合")
    tmp=ROOT/"last400.tmp"
    with gzip.open(tmp,"wt",encoding="utf8",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["trial","seed","step","length","manhattan","bfs","connected","preserving",
                    "closer_bfs","closer_manhattan","action","area","hunger","route_change",
                    "refused_food","repeat",*(f"{k}_{a}" for k in ("u","q","bounded_u","bounded_q") for a in range(3))])
        count=0
        for trial in NAMES:
            for seed in SEEDS:
                guard(p,768)
                t,_=load(file("fixed",trial,"G0",seed))
                start=len(t)-400
                x=t[start:]
                f=flags(x)
                paths=x["paths"]
                b=(paths & (x["d2"]<x["bfs"][:,None])).sum(1)
                m=(paths & (x["d1"]<x["man"][:,None])).sum(1)
                for i,row in enumerate(x):
                    w.writerow([trial,seed,start+i,row["length"],row["man"],
                        row["bfs"] if row["bfs"]!=INF else "",f["has_path"][i],paths[i].sum(),
                        b[i],m[i],row["action"],row["free"],row["hunger"],f["intervention"][i],
                        f["skip"][i],f["repeat"][i],*(v for k in ("u","q","bounded_u","bounded_q") for v in row[k])])
                    count+=1
                p.update(detail=f"G0 無餌終了の明細 {count:,}/200,000 手")
        assert count==200000
    replace_result(tmp,ROOT/"last400.csv.gz")
    failures=[]
    for r in read(PUBLIC/"fixed.json"):
        if r["mode"]!="G4" or not r["end_reason"].endswith("_collision"):
            continue
        t,_=load(file("fixed","rule","G4",r["seed"]))
        step=t[-2]
        action=step["action"]
        failures.append(dict(seed=r["seed"],score=r["food_eaten"],reason=r["end_reason"],
            pre_length=int(step["length"]),hunger=int(step["hunger"]),
            repeat_food=bool(step["why"]==2),preserving_options=int(step["paths"].sum()),
            chosen_preserves=bool(step["paths"][action]),forced=bool((t[-1]["reward"]<0).all())))
    if failures:
        table("rule_collisions",failures)
