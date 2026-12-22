"""Phase 10.5. Reuse old spatial and branching data. Reproduce all choices for the value audit."""
from . import phase103, phase104
from .afterstate import Scorer
from .phase102_analysis import branch, probe
from .phase103 import guard, load_protocol, read, write_json
from .phase103_analysis import scan, trapped
from .phase104_analysis import BUDGETS as PRIOR, base_traces, source as prior_source, archive as prior_archive
from .phase105 import ROOT, RUN, NAMES, STOP, START, STEPS, PLAN
from .phase105_diagnostics import audit

FOURTH, BASE = "AS1-4M", "Base-4M"
BUDGETS = {**PRIOR,FOURTH: STOP}
GROUPS = (BASE,*BUDGETS)


def archive(group):
    return prior_archive(group) if group in PRIOR else ROOT


def source(step):
    return prior_source(step) if step<=START else ROOT


def analysis(p):
    assert PLAN["lags"]==phase103.PLAN["lags"] and PLAN["horizon"]==100
    seeds = list(load_protocol().seeds("comparison"))
    p.stage("aggregation",detail="固定軌跡再現・過小評価と反実仮想")
    for name,seed in NAMES.items():
        folder = ROOT/name
        p.update(trial=name,seed=seed)
        assert read(folder/"reproduced.json")["exact"]
        for step in STEPS:
            dest = folder/f"probe-{step}.json"
            if not dest.exists():
                guard(p,768)
                p.update(detail=f"{name} 開発診断 {step:,}")
                write_json(dest,probe(p,name,step,read(folder/f"dev-{step}.json")["rows"],loader=RUN.load,check=guard))
        base = folder/(BASE+".json")
        if not base.exists():
            guard(p,768)
            p.update(detail=f"{name} 従来DDQN 400万の再生・照合")
            write_json(base,scan(p,name,BASE,base_traces(p,name,STOP),baseline=BASE))
        for group,step in BUDGETS.items():
            guard(p,768)
            dest = archive(group)/name/(group+".json")
            path = folder/(group+"-audit.json")
            assert read(source(step)/name/"reproduced.json")["exact"]
            rows = read(source(step)/name/"fixed.json")["rows"]
            assert [r["seed"] for r in rows]==seeds
            if not path.exists() or not dest.exists():
                scorer = Scorer(RUN.load(name,step),"cuda")
                if not path.exists():
                    write_json(path,audit(p,name,group,rows,scorer))
                if group==FOURTH and not dest.exists():
                    p.update(detail=f"{name} 退路と見送りの分岐")
                    data = scan(p,name,group,rows)
                    data["branches"] = branch(p,name,rows,data["events"],scorer,check=guard)
                    data.update(trapped(p,name,group,rows,data["fixed"],scorer))
                    write_json(dest,data)
                del scorer
            d = read(dest)
            check = read(path)
            assert [r["seed"] for r in check["events"]]==[r["seed"] for r in d["fixed"] if r["avoidable"]]
            assert len(check["losses"])==sum(r["lost"] for r in d["bands"])
            assert sum(r["counts"]["states"] for r in check["bins"])==sum(r["steps"] for r in d["fixed"])
            values = {k:check[k] for k in ("cycles","phases")}
            if group in PRIOR:
                assert values==read(phase104.ROOT/name/(group+"-cycles.json"))
            write_json(folder/(group+"-cycles.json"),values)
            print(name,group,len(check["events"]),flush=True)


def report(p):
    from .phase105_report import publish
    publish(p)


def replay(p):
    from .phase105_media import publish
    publish(p)
