"""Seed-paired estimates, event-level diagnostics and checks against Phase 10.5."""
from collections import defaultdict
import csv
import json
from statistics import mean, median, stdev, pstdev

import numpy as np

from .comparison import write_table
from .phase106 import (BUDGETS, MODES, NAMES, OLD, PLAN, PUBLIC, ROOT, SEEDS,
                       guard, location, read, replace_result)


def ratio(n,d):
    return n/d if d else None


def table(key,rows):
    if not rows:
        raise ValueError(key)
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def records(m,name,seed):
    with np.load(location(m,name)/f"{seed}.npz",allow_pickle=False) as data:
        return {f:(data[f],json.loads(end)) for f,end in zip(MODES,data["ends"],strict=True)}


def audit_source():
    def csvfile(key):
        with (OLD/(key+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    prior, cycles = csvfile("fixed"), csvfile("cycles")
    checks = []
    index = {}
    for m in BUDGETS:
        group = f"AS1-{m}M"
        rows = [r for r in prior if r["group"]==group]
        assert len(rows)==500
        def keys(data,field):
            return {(r[field],r["seed"]) for r in data}
        loops = [r for r in rows if r["loop"]=="True"]
        logs = [r for r in cycles if r["group"]==group]
        assert len(loops)==len(logs)==[12,19,14,19][m-1]
        assert keys(logs,"trial")==keys(loops,"policy")
        scores = [int(r["food_eaten"]) for r in rows]
        out = dict(m=m,loops=len(loops),opportunities=sum(int(r["opportunities"])>0 for r in logs),
                   avoidable=sum(int(r["avoidable"]) for r in rows),
                   lt30=sum(s<30 for s in scores),
                   lt30_no_loop=sum(int(r["food_eaten"])<30 for r in rows if r["loop"]=="False"),
                   capped=mean(min(s,50) for s in scores), excess=mean(max(s-50,0) for s in scores))
        out.update({f"ge{n}":sum(s>=n for s in scores) for n in PLAN["score_ge"]})
        checks.append(out)
        for r in rows:
            index[m,r["policy"],int(r["seed"])] = r
    assert [r["avoidable"] for r in checks]==[27,36,69,63]
    assert checks[-1]["opportunities"]==17
    for row,want in zip(checks[2:],[(38,24,42.720,3.012,195,68,12,0),(57,38,41.724,3.972,201,94,24,2)]):
        assert tuple(row[k] for k in ("lt30","lt30_no_loop","capped","excess","ge50","ge60","ge70","ge80"))==want
    choices = [r for r in csvfile("choices") if r["r"]!="-1"]
    assert len(choices)==216 and all(float(r["q"]) < -1 for r in choices)
    return checks,index


def ties(q,bq,rewards):
    safe = [a for a in range(3) if rewards[a]!=-1]
    order = sorted(safe,key=lambda a:-q[a])
    new = sorted(safe,key=lambda a:-bq[a])
    tied = any(q[a]!=q[b] and bq[a]==bq[b] for i,a in enumerate(safe) for b in safe[:i])
    winner = max(range(3),key=lambda a:(bq[a],q[a]))
    return int(tied),int(order!=new),int(winner!=bq.argmax())


def episode(meta,t,end,exposure,events,cycles):
    f = meta["mode"]
    clamp, rescue = f in ("F1","F3"), f in ("F2","F3")
    middle = t["bounded"] if clamp else t["raw"]
    lower = t["raw"]!=middle
    escape = middle!=t["action"]
    repeat = t["origin"]>=0
    r = t["reward"]
    a = t["action"]
    length = t["length"]
    ate = r[np.arange(len(t)),a]==1
    assert not escape.any() or (rescue and np.all(ate[escape] & repeat[escape]))
    assert int(ate.sum())==end["food_eaten"]
    below = (t["u"]<-1)&~t["terminal"]
    hit = below.any(axis=1)
    collision = end["end_reason"].endswith("_collision")
    forced = bool((r[-1]==-1).all())
    avoidable = collision and not forced
    assert not (clamp and avoidable)
    if avoidable:
        assert (t["q"][-1][r[-1]!=-1]<-1).all()
    lost = np.r_[False,t["tail"][:-1]&~t["tail"][1:]]
    for j,x in enumerate((np.ones(len(t)),lost,t["tail"],t["split"],t["free"],ate)):
        exposure[j] += np.bincount(length,weights=x,minlength=401)
    exposure[6,length[-1]] += collision
    created = rank = tie_diff = 0
    for i in np.flatnonzero(hit|escape).tolist():
        tie, change, diff = ties(t["q"][i],t["bounded_q"][i],r[i])
        created += tie
        rank += change
        tie_diff += diff
        events.append(dict(**meta,i=i,length=int(length[i]),low=int(below[i].sum()),
            raw=int(t["raw"][i]),after_floor=int(middle[i]),action=int(a[i]),
            floor_changed=bool(lower[i]),escape=bool(escape[i]),tie=tie,rank=change,secondary_diff=diff,
            avoided=bool(lower[i] and r[i,t["raw"][i]]==-1),
            consecutive=bool(i and lower[i] and lower[i-1]),forced_end=forced,
            survival=end["survival_steps"]-i,gain=end["length"]-int(length[i]),
            collision_delay=len(t)-1-i if collision else None,
            **{field+str(j):float(t[field][i,j]) for field in ("u","q","bounded_u","bounded_q","reward") for j in range(3)}))
    # Each food interval has one deterministic cycle from its first repeated state.
    indices = np.flatnonzero(repeat)
    segments = np.split(indices,np.flatnonzero(np.diff(length[indices]))+1) if indices.size else []
    for j,seq in enumerate(segments):
        i,last = int(seq[0]),int(seq[-1])
        start = int(t["origin"][i])
        intervened = bool(escape[last])
        stop = last if intervened else None
        cycles.append(dict(**meta,start=start,revisit=i,period=i-start,length=int(length[i]),
            available=bool((r[start:last+1]==1).any()),intervention=stop,escaped=intervened,
            immediate_food=bool(intervened and ate[last]),
            gain=end["length"]-int(length[i]) if intervened else None,
            survival=end["survival_steps"]-last if intervened else None,
            another=j+1<len(segments),later_interventions=int(escape[last+1:].sum()),
            collision_after=intervened and collision,reason=end["end_reason"]))
    assert int(escape.sum())==sum(bool(escape[s[-1]]) for s in segments)
    score = end["food_eaten"]
    return dict(**meta,**{k:v for k,v in end.items() if k!="seed"},forced=forced,avoidable=avoidable,
        safe_at_collision=int((r[-1]!=-1).sum()) if collision else 0,
        capped=min(score,50),excess=max(0,score-50),low=int(below.sum()),
        candidates=int((~t["terminal"]).sum()),hit_states=int(hit.sum()),
        clipped=int(below.sum()) if clamp else 0,floor_changes=int(lower.sum()),
        ties=created if clamp else 0,rank_changes=rank if clamp else 0,secondary_diff=tie_diff if clamp else 0,
        consecutive=int((lower[1:]&lower[:-1]).sum()),cycles=len(segments),
        first_repeat=int(indices[0]) if indices.size else None,
        escapes=int(escape.sum()),unresolved=bool(segments and not escape[indices[-1]]),
        action_changes=int((a!=t["raw"]).sum()))


def summarize(rows):
    n=len(rows)
    scores=[x["food_eaten"] for x in rows]
    trial=[mean(x["food_eaten"] for x in rows if x["trial"]==name) for name in sorted({r["trial"] for r in rows})]
    d=dict(n=n,score=mean(scores),median=median(scores),maximum=max(scores),minimum=min(scores),
           sample_sd=stdev(trial) if len(trial)>1 else None,sd=pstdev(trial) if len(trial)>1 else None,
           survival=mean(x["survival_steps"] for x in rows),occupancy=mean(x["occupancy"] for x in rows),
           capped=mean(x["capped"] for x in rows),excess=mean(x["excess"] for x in rows))
    food=[x["steps"]/x["food_eaten"] for x in rows if x["food_eaten"]]
    d.update(food_n=len(food),steps_per_food=mean(food) if food else None)
    for k in ("avoidable","forced","low","candidates","hit_states","clipped","floor_changes","consecutive",
              "ties","rank_changes","secondary_diff","cycles","escapes","unresolved","action_changes"):
        d[k]=sum(x[k] for x in rows)
    d.update(floor_episodes=sum(x["floor_changes"]>0 for x in rows),repeat_episodes=sum(x["cycles"]>0 for x in rows),
             escape_episodes=sum(x["escapes"]>0 for x in rows),escape_rate=ratio(d["escapes"],d["cycles"]),
             reinterventions=d["escapes"]-sum(x["escapes"]>0 for x in rows),
             zero=scores.count(0),early_forced=sum(x["forced"] and x["food_eaten"]<30 for x in rows),
             early_avoidable=sum(x["avoidable"] and x["food_eaten"]<30 for x in rows),
             early_timeout=sum(x["end_reason"]=="no_food_limit" and x["food_eaten"]<30 for x in rows))
    for k in ("wall_collision","self_collision","no_food_limit","board_filled"):
        d[k]=sum(x["end_reason"]==k for x in rows)
    assert d["wall_collision"]+d["self_collision"]==d["forced"]+d["avoidable"]==n-d["no_food_limit"]-d["board_filled"]
    for k in PLAN["score_lt"]:
        d[f"lt{k}"]=sum(s<k for s in scores)
    for k in PLAN["score_ge"]:
        d[f"ge{k}"]=sum(s>=k for s in scores)
    for key in ("zero","wall_collision","self_collision","avoidable","forced","no_food_limit","board_filled",
                "repeat_episodes","unresolved",*[k for k in d if k.startswith(("lt","ge"))]):
        d[key+"_rate"]=d[key]/n
    prev=n
    for k in PLAN["reach"]:
        count=sum(x["length"]>=k for x in rows)
        d[f"n{k}"],d[f"reach{k}"],d[f"conditional{k}"]=count,count/n,ratio(count,prev)
        prev=count
    return d


def paired(rows):
    rng=np.random.default_rng(PLAN["bootstrap"]["seed"])
    draws=rng.integers(5,size=(50000,5))
    pairs,intervals=[],[]
    for m in BUDGETS:
        for left,right in (("F0","F1"),("F0","F2"),("F0","F3"),("F1","F3"),("F2","F3")):
            base=dict(m=m,base=left,policy=right)
            trials=[]
            for trial in NAMES:
                matching=[(rows[m,trial,s,left],rows[m,trial,s,right]) for s in SEEDS]
                deltas=[b["food_eaten"]-a["food_eaten"] for a,b in matching]
                record=dict(**base,trial=trial,score=mean(deltas),
                    survival=mean(b["survival_steps"]-a["survival_steps"] for a,b in matching),
                    capped=mean(b["capped"]-a["capped"] for a,b in matching),
                    excess=mean(b["excess"]-a["excess"] for a,b in matching),
                    improved=sum(d>0 for d in deltas),worse=sum(d<0 for d in deltas),same=deltas.count(0))
                trials.append(record)
            pairs.extend(trials)
            for key in ("score","survival","capped","excess"):
                values=np.array([r[key] for r in trials])
                lo,hi=np.percentile(values[draws].mean(axis=1),[2.5,97.5])
                intervals.append(dict(**base,metric=key,delta=float(values.mean()),lo=float(lo),hi=float(hi),
                    **{k:sum(x[k] for x in trials) for k in ("improved","worse","same")}))
    return pairs, intervals


def space_summary(data):
    out=[]
    for m in BUDGETS:
        for trial in [*NAMES,"all"]:
            counts={mode:sum(data[m,name,mode] for name in NAMES if trial in (name,"all")) for mode in MODES}
            common=np.minimum.reduce([x[0] for x in counts.values()])
            for mode,arr in counts.items():
                for level in [3,10,20,*PLAN["reach"]]:
                    for group in ("band","above","matched","within_mode_3M_4M"):
                        stop=10 if level==3 else level+10
                        block=arr[:,level:stop if group=="band" and level!=100 else 401]
                        if group=="within_mode_3M_4M":
                            if m<3:
                                continue
                            other=sum(data[7-m,name,mode] for name in NAMES if trial in (name,"all"))
                            weights=np.minimum(block[0],other[0,level:])
                        else:
                            weights=block[0] if group!="matched" else common[level:]
                        n=float(weights.sum())
                        vals=(block/np.maximum(block[0],1))@weights
                        _,lost,tail,split,area,eaten,collisions=map(float,vals)
                        out.append(dict(m=m,trial=trial,mode=mode,level=level,group=group,n=int(n),
                            collisions=round(collisions,8),losses=round(lost,8),food=round(eaten,8),
                            collisions_1k=ratio(1000*collisions,n),losses_1k=ratio(1000*lost,n),
                            tail=ratio(tail,n),split=ratio(split,n),area=ratio(area,n),steps_food=ratio(n,eaten)))
    return out


def intervention_summary(events,cycles):
    """Distinguish event suffixes from paired differences after first divergence."""
    def avg(rs,key):
        return mean(r[key] for r in rs) if rs else None
    out=[]
    for m in BUDGETS:
        for f in MODES:
            for trial in ["all",*NAMES]:
                def match(r):
                    return r["mode"]==f and r["m"]==m and trial in ("all",r["trial"])
                changed=[r for r in events if match(r) and r["floor_changed"]]
                avoided=[r for r in changed if r["avoided"]]
                initial=[r for r in avoided if r["i"]==r["first_change"]]
                delays=[r["collision_delay"] for r in initial if r["collision_delay"] is not None]
                loops=[r for r in cycles if match(r)]
                escaped=[r for r in loops if r["escaped"]]
                first=[r for r in escaped if r["intervention"]==r["first_change"]]
                out.append(dict(m=m,trial=trial,mode=f,changed=len(changed),avoided=len(avoided),
                    safe_to_safe=len(changed)-len(avoided),forced_after=sum(r["forced_end"] for r in changed),
                    consecutive=sum(r["consecutive"] for r in changed),first_avoid=len(initial),
                    first_gain=avg(initial,"gain"),first_survival=avg(initial,"survival"),
                    first_forced=sum(r["forced_end"] for r in initial),
                    collision_n=len(delays),delay1=delays.count(1),delay2=delays.count(2),
                    delay3_9=sum(3<=x<10 for x in delays),delay10_49=sum(10<=x<50 for x in delays),
                    delay50plus=sum(x>=50 for x in delays),median_delay=median(delays) if delays else None,
                    loops=len(loops),no_chance=sum(not r["available"] for r in loops),
                    repeat_at=avg(loops,"revisit"),escaped=len(escaped),escape_rate=ratio(len(escaped),len(loops)),
                    immediate_food=avg(escaped,"immediate_food"),post_escape_gain=avg(escaped,"gain"),
                    post_escape_life=avg(escaped,"survival"),next_loop=sum(r["another"] for r in escaped),
                    collisions_after_escape=sum(r["collision_after"] for r in escaped),
                    first_escape=len(first),escape_delta=avg(first,"score_delta"),life_delta=avg(first,"life_delta")))
    return out


def report_metrics(p):
    checks,index=audit_source()
    table("prior",checks)
    values,events,cycles={},[],[]
    exposure=defaultdict(lambda:np.zeros((7,401)))
    for m in BUDGETS:
        for name in NAMES:
            guard(p,768)
            p.update(detail=f"旧評価・分岐・退路の照合 {m}M {name}",trial=name,seed=NAMES[name])
            for seed in SEEDS:
                data=records(m,name,seed)
                for f,(trace,info) in data.items():
                    meta=dict(m=m,trial=name,train_seed=NAMES[name],seed=seed,mode=f)
                    d=episode(meta,trace,info,exposure[m,name,f],events,cycles)
                    values[m,name,seed,f]=d
                    if f=="F0":
                        prior=index[m,name,seed]
                        for k in ("food_eaten","steps","survival_steps","end_reason","length"):
                            assert str(d[k])==prior[k]
                        assert str(bool(d["cycles"]))==prior["loop"]
                        assert d["avoidable"]==int(prior["avoidable"])
                    base=values[m,name,seed,"F0"]
                    d["score_delta"]=d["food_eaten"]-base["food_eaten"]
                    d["life_delta"]=d["survival_steps"]-base["survival_steps"]
                    raw=data["F0"][0]["action"]
                    n=min(len(raw),len(trace))
                    divergence=np.flatnonzero(raw[:n]!=trace["action"][:n])
                    d["first_change"]=int(divergence[0]) if divergence.size else None
                    if f=="F2" and not base["cycles"]:
                        assert np.array_equal(trace,data["F0"][0]) and info==data["F0"][1]
                    if f=="F3" and not values[m,name,seed,"F1"]["cycles"]:
                        assert np.array_equal(trace,data["F1"][0])
                    if not divergence.size:
                        assert info==data["F0"][1]
    table("fixed",list(values.values()))
    for row in events+cycles:
        d=values[row["m"],row["trial"],row["seed"],row["mode"]]
        row.update(score_delta=d["score_delta"],life_delta=d["life_delta"],first_change=d["first_change"])
    table("events",events)
    table("cycles",cycles)
    table("interventions",intervention_summary(events,cycles))
    summary=[]
    for m in BUDGETS:
        for f in MODES:
            for trial in ["all",*NAMES]:
                rows=[r for (t,name,_,k),r in values.items() if t==m and k==f and trial in (name,"all")]
                row=dict(m=m,trial=trial,mode=f,**summarize(rows))
                if trial=="all" and f=="F0":
                    assert row["cycles"]==checks[m-1]["loops"]
                    assert row["avoidable"]==checks[m-1]["avoidable"]
                    if m==4:
                        assert row["low"]==384
                summary.append(row)
    assert sum(x["safe_at_collision"] for x in values.values() if x["mode"]=="F0")==216
    table("summary",summary)
    pairs,intervals=paired(values)
    table("pairs",pairs)
    table("intervals",intervals)
    table("length",space_summary(exposure))
    return summary,events,cycles


def first_only(p):
    """Re-run just the first intervention then raw AS1, capped at 100 actions like Phase 10.5."""
    from .phase106 import (RUN, Scorer, OrderObservation, configure, load_protocol,
                           candidates,evaluate_branches)
    results=[]
    fixed=read(PUBLIC/"fixed.json")
    with configure("cuda",1), OrderObservation(load_protocol().make_env()) as env:
        for m in BUDGETS:
            for trial in NAMES:
                p.update(detail=f"初手のみ変更・100手追跡 {m}M {trial}")
                guard(p,768)
                scorer=Scorer(RUN.load(trial,m*1000000),"cuda")
                for d in fixed:
                    first=d["first_change"]
                    if d["trial"]!=trial or d["m"]!=m or first is None:
                        continue
                    guard(p,384)
                    seed,f=d["seed"],d["mode"]
                    data=records(m,trial,seed)
                    tr=data[f][0]
                    obs,_=env.reset(seed=seed)
                    for a in tr["action"][:first]:
                        obs,_,_,_,_=env.step(int(a))
                    start=int(tr["length"][first])
                    game=env.unwrapped._game
                    for j in range(100):
                        bs=candidates(obs,game.steps_without_food)
                        q=evaluate_branches(bs,scorer.infer(bs))
                        if not j:
                            assert np.array_equal(q,tr["q"][first])
                        a=int(q.argmax()) if j else int(tr["action"][first])
                        obs,_,end,cut,info=env.step(a)
                        if end or cut:
                            break
                    out=dict(m=m,trial=trial,seed=seed,mode=f,i=first,action=int(tr["action"][first]),
                             single_gain=info["length"]-start,single_alive=info["survival_steps"]-first,
                             single_end=info["end_reason"] or "horizon")
                    for key,mode in (("base","F0"),("continued",f)):
                        t,_=data[mode]
                        window=t[first:first+100]
                        reward=window["reward"][np.arange(len(window)),window["action"]]
                        out[key+"_alive"]=int((reward!=-1).sum())
                        out[key+"_gain"]=int((reward==1).sum())
                    results.append(out)
    table("first_only",results)


def analyze(p):
    assert read(ROOT/"verified.json")==dict(exact=8000,reference=2000)
    p.stage("aggregation",detail="学習seed対応比較・過去評価照合")
    summary,events,cycles=report_metrics(p)
    first_only(p)
    from .phase106_plots import plots
    guard(p,768)
    plots(summary,events,cycles)
