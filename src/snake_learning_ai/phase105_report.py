"""Aggregate the fixed trajectories and keep retrospective alternatives separate."""
from collections import Counter
from statistics import median

from matplotlib.figure import Figure

from . import phase104, phase103_report as common
from .comparison import write_table
from .phase100_report import ratio
from .phase103 import guard, read, write_json
from .phase104_report import average, cycles
from .phase105 import ROOT, PUBLIC, PLAN, RUN, NAMES
from .phase105_analysis import GROUPS, BUDGETS, archive
from .training_report import style

COLORS = ("#758396","#32669f","#009588","#d58a1e","#b54462")
BANDS = (3,*range(10,101,10))


def table(name,rows):
    write_table(PUBLIC/name,rows)


def aggregate(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    c = totals
    n = c["valid"]
    return dict(states=c["states"],terminal=c["terminal"],n=n,
                u_low=c["u_below"],u_rate=ratio(c["u_below"],n),u_clear=c["u_clear"],
                q_low=c["q_below_collision"],q_rate=ratio(c["q_below_collision"],n),
                q_equal=c["q_equal_collision"],q_under_bound=c["q_below_bound"],q_clear=c["q_clear"],
                avg_u=ratio(c["u_sum"],n),avg_q=ratio(c["q_sum"],n),
                mean_du=ratio(c["du"],c["u_below"]),mean_dq=ratio(c["dq"],c["q_below_bound"]),
                max_du=max((r.get("max_du",0) for r in rows),default=None) if n else None,
                max_dq=max((r.get("max_dq",0) for r in rows),default=None) if n else None,
                tiny=c["tiny"],small=c["small"],medium=c["medium"],large=c["large"])


def values():
    combined = {key:[] for key in ("choices","events","arms","losses","bins")}
    for g in BUDGETS:
        for name in NAMES:
            data = read(ROOT/name/(g+"-audit.json"))
            for key in combined:
                combined[key].extend(data[key])
    for key in ("choices","events","arms","losses"):
        table(key,combined[key])
    stats,incidents,outcomes,delays = [],[],[],[]
    for g in BUDGETS:
        for trial in ("all",*NAMES):
            def selected(key):
                return [r for r in combined[key] if r["group"]==g and trial in ("all",r["trial"])]
            bins,events,arms,losses = map(selected,("bins","events","arms","losses"))
            base = dict(group=g,trial=trial)
            gaps = [r["gap"] for r in events]
            incidents.append(dict(**base,n=len(events),rate=len(events)/(500 if trial=="all" else 100),
                                  gap_mean=average(gaps),gap_max=max(gaps,default=None),
                                  gap_min=min(gaps,default=None),gap_median=median(gaps) if gaps else None,
                                  **{k:sum(r["comparison"]==k for r in events) for k in ("strict","near","tie")}))
            for mode in ("actual","best_safe","hindsight"):
                rows = [r for r in arms if r[mode]]
                assert len(rows)==len(events)
                outcomes.append(dict(**base,mode=mode,n=len(rows),gain=average(r["gain"] for r in rows),
                                     survival=average(r["survival"] for r in rows),
                                     **{k:sum(r[k] for r in rows) for k in
                                        ("alive10","alive50","alive100","forced","loop","collision","won")}))
            for band in ("all",*BANDS):
                for context in ("all","ordinary","avoidable","forced","collision"):
                    rows = [r["counts"] for r in bins if band in ("all",r["band"]) and
                            (context in ("all",r["kind"]) or context=="collision" and r["kind"]!="ordinary")]
                    stats.append(dict(**base,band=band,context=context,**aggregate(rows)))
                subset = [r for r in losses if band in ("all",r["band"])]
                waits = [r["delay"] for r in subset if r["delay"] is not None]
                delays.append(dict(**base,band=band,losses=len(subset),collisions=len(waits),
                                   censored=len(subset)-len(waits),mean=average(waits),
                                   median=median(waits) if waits else None))
    table("bounds",stats)
    table("avoidable",incidents)
    table("alternatives",outcomes)
    table("loss_delay",delays)
    for group,expected in (("AS1-2M",[4,1,12,8,11]),("AS1-3M",[31,4,11,7,16])):
        assert [r["n"] for r in incidents if r["group"]==group and r["trial"]!="all"]==expected
    fig = Figure(figsize=(13,5),layout="constrained")
    x,y = fig.subplots(1,2)
    style(x,"Avoidable collisions per 100 episodes")
    style(y,"Underestimation on ordinary boards  /  nonterminal U < −1")
    for j,(group,c) in enumerate(zip(BUDGETS,COLORS[1:])):
        x.bar([i+.21*(j-1.5) for i in range(5)],
              [r["n"] for r in incidents if r["group"]==group and r["trial"]!="all"],.2,color=c,label=group)
        plot = [r for r in stats if r["group"]==group and r["trial"]!="all" and
                r["context"]=="ordinary" and r["band"]=="all"]
        y.bar([i+.21*(j-1.5) for i in range(5)],[r["u_rate"]*1000 for r in plot],.2,color=c,label=group)
    x.set_xticks(range(5),list("ABCDE"))
    x.legend(frameon=False)
    y.set_xticks(range(5),list("ABCDE"))
    y.set_ylabel("Violations per 1,000 nonterminal candidates")
    y.legend(frameon=False)
    fig.savefig(PUBLIC/"bounds.png",dpi=145)


def publish(p):
    p.stage("aggregation",detail="得点・体長・Uの下限逸脱と回避可能衝突の集計")
    guard(p,1024)
    PUBLIC.mkdir(exist_ok=True)
    write_json(PUBLIC/"design.json",read(ROOT/"design.json"))
    data = common.comparisons(GROUPS,archive,table,PLAN,38.620)
    fixed,stats,_ = data
    levels = PLAN["reach"]
    conditional,score = [],[]
    for r in stats:
        for a,b in zip(levels,levels[1:]):
            den,num = r[f"n{a}"],r[f"n{b}"]
            conditional.append(dict(group=r["group"],trial=r["label"],start=a,end=b,
                                    denominator=den,reached=num,rate=ratio(num,den)))
        rows = [x for x in fixed if x["group"]==r["group"] and
                (r["label"]=="all" or x["train_seed"]==NAMES[r["label"]])]
        assert len(rows)==r["n"] and all(x["food_eaten"]+3==x["length"] for x in rows)
        for k in (50,60,70,80):
            n = sum(x["food_eaten"]>=k for x in rows)
            score.append(dict(group=r["group"],trial=r["label"],score=k,required_length=k+3,
                              n=n,total=len(rows),rate=n/len(rows)))
    table("conditional",conditional)
    table("score_reach",score)
    cycles(fixed,budgets=BUDGETS,root=ROOT,public=PUBLIC,emit=table,colors=COLORS)
    values()
    guard(p,768)
    food = common.food(BUDGETS,archive,table)
    traps = common.traps(BUDGETS,archive,table,PUBLIC,censor=True)
    training = common.learning(RUN,table,phase104.PUBLIC)
    common.plots(*data,food,traps,*training,public=PUBLIC,groups=GROUPS,colors=COLORS)
