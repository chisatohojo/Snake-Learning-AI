"""Paired changes, spatial recurrence and descriptive sensitivity to loop episodes."""
from itertools import combinations
from statistics import mean
from matplotlib.figure import Figure

from . import phase103, phase103_report as previous
from .comparison import write_table
from .phase100_report import ratio
from .phase103 import read, write_json, guard
from .phase104 import ROOT, PUBLIC, PLAN, RUN, NAMES
from .phase104_analysis import GROUPS, BUDGETS, archive, FIRST, SECOND, THIRD
from .training_report import style

COLORS = ("#758396","#3480be","#00887b","#c45520")
CATEGORIES = ("neither","onset","resolved","both")


def table(name,rows):
    write_table(PUBLIC/name,rows)


def average(values):
    items = list(values)
    return mean(items) if items else None


def match(before,after):
    """Pair the same environment seeds within training seed, even in a pooled table."""
    def index(rows):
        data = {(r["policy"],r["seed"]):r for r in rows}
        assert len(data)==len(rows)
        return data
    a,b = index(before),index(after)
    assert a.keys()==b.keys()
    for trial,seed in sorted(a):
        l,r = a[trial,seed], b[trial,seed]
        category = CATEGORIES[2*int(l["loop"])+int(r["loop"])]
        yield dict(trial=trial,seed=seed,category=category,old=l["food_eaten"],new=r["food_eaten"],
                   delta=r["food_eaten"]-l["food_eaten"])


def sensitivity(fixed,details,budgets=BUDGETS):
    stats,paired,changes = [],[],[]
    for trial in ("all",*NAMES):
        by_group = {}
        for group in budgets:
            rows = [r for r in fixed if r["group"]==group and trial in ("all",r["policy"])]
            by_group[group] = rows
            loops = [r for r in details if r["group"]==group and trial in ("all",r["trial"])]
            assert sorted((r["trial"],r["seed"]) for r in loops)==sorted(
                (r["policy"],r["seed"]) for r in rows if r["loop"])
            clean = average(r["food_eaten"] for r in rows if not r["loop"])
            full = mean(r["food_eaten"] for r in rows)
            stats.append(dict(group=group,trial=trial,n=len(rows),score=full,loops=len(loops),
                              rate=len(loops)/len(rows),nonloop_score=clean,
                              loop_score=average(r["food_eaten"] for r in rows if r["loop"]),
                              difference=full-clean if clean is not None else None,
                              opportunities=sum(r["opportunities"] for r in loops),
                              **{"mean_"+k:average(r[k] for r in loops) for k in
                                 ("period","length","start","area","duration","mean_q","mean_u")}))
        for left,right in combinations(budgets,2):
            matched = list(match(by_group[left],by_group[right]))
            if trial=="all":
                paired.extend(dict(before=left,after=right,**r) for r in matched)
            for category in ("all",*CATEGORIES):
                part = [r for r in matched if category in ("all",r["category"])]
                old = average(r["old"] for r in part)
                delta = average(r["delta"] for r in part)
                changes.append(dict(before=left,after=right,trial=trial,category=category,n=len(part),
                                    old=old,new=average(r["new"] for r in part),delta=delta,
                                    relative=delta/old if old else None,
                                    contribution=sum(r["delta"] for r in part)/len(matched)))
    return stats,paired,changes


def cycles(fixed,*,budgets=BUDGETS,root=ROOT,public=PUBLIC,emit=table,colors=COLORS):
    details,phases = [],[]
    for group in budgets:
        for name in NAMES:
            data = read(root/name/(group+"-cycles.json"))
            details.extend(data["cycles"])
            phases.extend(data["phases"])
    for r in phases:
        r["bite_gap"] = r["q"]-r[f"q{r['bite']}"] if r["bite"] is not None else None
    stats,paired,changes = sensitivity(fixed,details,budgets)
    for key,rows in (("cycles",details),("cycle_values",phases),("cycle_summary",stats),
                     ("matched",paired),("cycle_changes",changes)):
        emit(key,rows)
    fig = Figure(figsize=(12,5),layout="constrained")
    x,y = fig.subplots(1,2)
    style(x,"Episodes with a loop  /  100 per training seed")
    style(y,"Fixed averages  /  sensitivity to excluding loops")
    for i,(group,c) in enumerate(zip(budgets,colors[1:])):
        part = [r for r in stats if r["group"]==group]
        x.bar([j+.21*(i-(len(budgets)-1)/2) for j in range(5)],[r["loops"] for r in part[1:]],.20,color=c,label=group)
    x.set_xticks(range(5),list("ABCDE"))
    x.legend(frameon=False)
    for k,label,c in zip(("score","nonloop_score","loop_score"),("All (primary)","No loop","Loop only"),COLORS[1:]):
        y.plot(list(budgets),[r[k] for r in stats if r["trial"]=="all"],"o-",color=c,label=label)
    y.set_ylabel("Food eaten")
    y.legend(frameon=False)
    fig.savefig(public/"cycles.png",dpi=145)


def publish(p):
    p.stage("aggregation",detail="同一seedでの循環発生と解消・退路・分岐・見送り")
    guard(p,1024)
    PUBLIC.mkdir(exist_ok=True)
    write_json(PUBLIC/"design.json",read(ROOT/"design.json"))
    data = previous.comparisons(GROUPS,archive,table,PLAN,37.658)
    fixed,stats,_ = data
    assert [r["score"] for r in stats if r["label"]=="all" and r["group"] in (FIRST,SECOND)]==[39.410,42.564]
    thresholds = PLAN["reach"]
    conditional = []
    for r in stats:
        for a,b in zip(thresholds,thresholds[1:]):
            den,num = r[f"n{a}"],r[f"n{b}"]
            conditional.append(dict(group=r["group"],trial=r["label"],start=a,end=b,
                                    denominator=den,reached=num,rate=ratio(num,den)))
    table("conditional",conditional)
    cycles(fixed)
    guard(p,512)
    food = previous.food(BUDGETS,archive,table)
    traps = previous.traps(BUDGETS,archive,table,PUBLIC,censor=True)
    training = previous.learning(RUN,table,phase103.PUBLIC)
    previous.plots(*data,food,traps,*training,public=PUBLIC,groups=GROUPS,colors=COLORS)
