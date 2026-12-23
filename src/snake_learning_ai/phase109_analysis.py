"""Phase 10.9 paired analysis with independently checked legacy trajectories."""
from . import phase102, phase103, phase104, phase105, phase107, phase108
from . import phase107_analysis as prior, phase108_analysis as paired
from .comparison import write_table
from .phase103 import read, replace_result
from .phase107_plots import axes, label, COLORS
from .phase108_plots import plots
from .phase109 import ROOT, PUBLIC, PLAN, START, STOP, STEPS
from .phase109_branch import aggregate
from .phase109_eval import AGES, METHODS, records, location, audit_previous
from .phase109_recovery import diagnose, HORIZONS


def table(key,rows):
    write_table(ROOT/key,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def source(method,step):
    if not 0<step<=STOP or method not in METHODS:
        raise ValueError((method,step))
    phases = (phase102,phase103,phase104,phase105) if method=="AS1" else (phase102,phase107,phase108,None)
    phase = phases[(step-1)//1000000]
    return phase.ROOT if phase else ROOT


def save(fig,stem):
    path=ROOT/(stem+".png")
    fig.savefig(path,dpi=140)
    replace_result(path,PUBLIC/path.name)


def recovery_plot(summary):
    fig,a,b=axes("体長60以上 F0  |  退路喪失後、先に起きた事象（同一体長分布）")
    for ax,event,title in [(a,"recovered","退路が回復した割合（%）"),(b,"collision","回復前に衝突した割合（%）")]:
        for method,color in zip(METHODS,COLORS):
            for m in (3,4):
                r=next(x for x in summary if x["band"]=="60+" and x["matched"] and
                       x["m"]==m and x["method"]==method)
                ax.plot(HORIZONS,[100*r[f"{event}{h}_rate"] for h in HORIZONS],
                        "o-" if m==4 else "o--",color=color,label=f"{method} {m}M")
        ax.legend(frameon=False)
        ax.set_xlabel("Steps after path loss")
        label(ax,title)
    save(fig,"recovery")


def analyze(p):
    p.stage("aggregation",detail="固定16,000件・体長別診断と試行別対応比較")
    assert read(ROOT/"fixed-verified.json")==dict(exact=2000)
    def output(key,rows):
        if key not in ("cycles","summary","reference"):
            table(key,rows)
    data,cycles,(space,order,_)=prior.collect(p,ages=AGES,output=output,folder=location,reader=records)
    previous=read(phase108.PUBLIC/"fixed.json")
    assert len(previous)==12000 and len(data)==16000
    for r in previous:
        assert r==data[r["method"],r["m"],r["mode"],r["trial"][-1],r["seed"]]
    assert audit_previous()==read(ROOT/"prior.json")
    stats=prior.summary(data,cycles,ages=AGES,output=output)
    paired.conditionals(data,stats,space,plan=PLAN,output=table)
    paired.paired(data,plan=PLAN,ages=AGES,output=table)
    paired.cycle_changes(data,cycles,reader=records,budgets=(3,4),output=table)
    branches=aggregate(data,table)
    recovery=diagnose(p,table,space)
    assert sum(x["n"] for x in recovery if x["m"]==4 and x["band"]=="60+" and not x["matched"])==sum(
        x["events"] for x in read(PUBLIC/"preservation.json"))
    p.stage("aggregation",detail="開発評価・処理性能・比較グラフ")
    curves=paired.development(p,stop=STOP,folder_for=source,output=table)
    runtimes=paired.stability(start=START,stop=STOP,steps=STEPS,folder_for=source,output=table)
    plots(curves,runtimes,stats,data,space,order,branches,age=4,output=save)
    recovery_plot(recovery)
