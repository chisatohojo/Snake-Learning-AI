"""Three checkpoints, matched fixed episodes. All diagnostics run after training."""
from statistics import mean

from . import phase102, phase103
from .afterstate import Scorer, OrderObservation
from .phase90_eval import ROOT as WIDE, agent, play, summarize_trace
from .phase101 import episode
from .phase102_analysis import branch, probe
from .phase103 import guard, load_protocol, write_json, read
from .phase103_analysis import FIRST, SECOND, scan, trapped
from .phase104 import ROOT, RUN, NAMES, STOP, STEPS, PLAN

THIRD, BASE = "AS1-3M", "Base-3M"
BUDGETS = {FIRST: 1_000_000, SECOND: 2_000_000, THIRD: STOP}
GROUPS = (BASE, *BUDGETS)


def archive(group):
    return phase103.ROOT if group in (FIRST, SECOND) else ROOT


def source(step):
    return phase102.ROOT if step <= phase102.LIMIT else phase103.ROOT if step <= phase103.STOP else ROOT


def base_traces(p, name, step=STOP):
    """Recover the missing Base paths and verify them against archived M0 digests."""
    wide = "Wide-" + name[-1]
    saved = read(WIDE/"fixed"/f"{wide}-{step}.json")
    refs = [r for r in saved if r["evaluation"]=="M0"]
    assert [r["seed"] for r in refs] == list(load_protocol().seeds("comparison"))
    model = agent(wide,"cuda",step)
    with model.wrapper(model.protocol.make_env()) as env:
        rows = []
        for ref in refs:
            guard(p,256)
            row = play(model,env,ref["seed"],"M0")
            assert summarize_trace(row,step)==ref
            rows.append(dict(ref,actions=row["actions"]))
        return rows


def loop_details(group,name,seed,frames):
    """First spatial repeat. Verify periodicity through timeout, including a partial final lap."""
    seen = {}
    for i,f in enumerate(frames):
        key = tuple(f["body"]), f["direction"], f["food"]
        if key in seen:
            start = seen[key]
            break
        seen[key] = i
    else:
        raise ValueError("Missing repeated state")
    period = i-start
    window = frames[start:]
    fields = ("body","direction","food","action")
    for j,f in enumerate(window):
        origin = window[j%period]
        assert all(f[k]==origin[k] for k in fields)
        # Hunger changes the final truncation reason, never the AS1 inputs or values.
        for a,b in zip(f["branches"],origin["branches"],strict=True):
            assert all(a[k]==b[k] for k in ("r","q","u","future"))
        assert f["branches"][f["action"]]["r"]==0
    meta = dict(group=group,trial=name,seed=seed,start=start,period=period,
                length=len(window[0]["body"]),duration=len(window))
    cells = sorted({f["body"][0] for f in window})
    series = []
    for j,f in enumerate(window[:period]):
        bs = f["branches"]
        pick = bs[f["action"]]
        series.append(dict(**meta,offset=j,visits=1+(len(window)-1-j)//period,
                           head=f["body"][0],food=f["food"],direction=f["direction"],
                           action=f["action"],q=pick["q"],u=pick["u"],
                           bite=next((a for a,b in enumerate(bs) if b["r"]==1),None),
                           **{k+str(a):b[k] for a,b in enumerate(bs) for k in ("q","u","r")}))
    return dict(**meta,area=len(cells),cells=" ".join(map(str,cells)),
                opportunities=sum(r["visits"] for r in series if r["bite"] is not None),
                unique_opportunities=sum(r["bite"] is not None for r in series),
                mean_q=mean(r["q"] for r in series),mean_u=mean(r["u"] for r in series)),series


def cycles(p,name,group,rows,scorer):
    summaries,phases = [],[]
    with OrderObservation(load_protocol().make_env()) as env:
        for row in rows:
            if not row["loop"]:
                continue
            guard(p,256)
            assert row["end_reason"]=="no_food_limit"
            restored,frames = episode(env,row["seed"],scorer,capture=True)
            assert restored==row
            detail,series = loop_details(group,name,row["seed"],frames)
            summaries.append(detail)
            phases.extend(series)
    return dict(cycles=summaries,phases=phases)


def analysis(p):
    p.stage("aggregation",detail="開発診断・循環検出・固定軌跡の照合")
    assert PLAN["horizon"]==phase102.PLAN["counterfactual"]["horizon"]==100
    assert PLAN["lags"]==phase103.PLAN["lags"] and max(PLAN["lags"])+50<=PLAN["horizon"]
    seeds = list(load_protocol().seeds("comparison"))
    for name,seed in NAMES.items():
        p.update(trial=name,seed=seed)
        folder = ROOT/name
        assert read(folder/"reproduced.json")["exact"]
        for step in STEPS:
            path = folder/f"probe-{step}.json"
            if not path.exists():
                guard(p,768)
                p.update(detail=f"{name} {step:,} 開発軌跡・活性率")
                rows = read(folder/f"dev-{step}.json")["rows"]
                write_json(path,probe(p,name,step,rows,loader=RUN.load,check=guard))
        base = folder/(BASE+".json")
        if not base.exists():
            p.update(detail=f"{name} 旧Base 300万の固定M0照合・退路分析")
            guard(p,768)
            write_json(base,scan(p,name,BASE,base_traces(p,name),baseline=BASE))
        for group,step in BUDGETS.items():
            path = folder/(group+"-cycles.json")
            dest = archive(group)/name/(group+".json")
            if path.exists() and dest.exists():
                continue
            p.update(detail=f"{group} {name} 循環再現と退路診断")
            guard(p,768)
            rows = read(source(step)/name/"fixed.json")["rows"]
            assert [r["seed"] for r in rows]==seeds
            scorer = Scorer(RUN.load(name,step),"cuda")
            if not path.exists():
                write_json(path,cycles(p,name,group,rows,scorer))
            if group==THIRD and not dest.exists():
                data = scan(p,name,group,rows)
                data["branches"] = branch(p,name,rows,data["events"],scorer,check=guard)
                data.update(trapped(p,name,group,rows,data["fixed"],scorer))
                write_json(dest,data)
            assert [(r["seed"],r["food_eaten"],r["loop"]) for r in read(dest)["fixed"]]==[
                (r["seed"],r["food_eaten"],r["loop"]) for r in rows]
            del scorer
        print(name,"analysis complete",flush=True)


def report(p):
    from .phase104_report import publish
    publish(p)


def replay(p):
    from .phase104_media import publish
    publish(p)
