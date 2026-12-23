"""Extend the five verified AS2 runs by one million real steps each."""
import argparse
from pathlib import Path

from . import phase103, phase106, phase108
from .phase3 import configure, read
from .progress import Progress

ROOT = Path("outputs/phase10_9")
PUBLIC = Path("docs/phase10_9-results")
PLAN = read(Path(__file__).with_name("configs")/"phase109.json")
RUN = phase103.Extension(ROOT, PLAN, phase108, method="AS2")
NAMES, START, STOP, STEPS = RUN.names, RUN.start, RUN.stop, RUN.steps
load = RUN.load


def check_sources(sources):
    actual = {}
    for name in NAMES:
        record = sources[name]
        checkpoint = RUN.checkpoint(name, START)
        model = phase108.ROOT/name/"models"/f"model-{START}.pt"
        actual[checkpoint.as_posix()] = record["sha256"]
        actual[model.as_posix()] = record["model_sha256"]
    if actual != PLAN["hashes"]:
        raise ValueError("Phase 10.8 source hash mismatch")


def preflight(p):
    p.stage("test", detail="AS2 300万・元設定とモデル、完全保存の照合")
    phase103.guard(p, 1024)
    assert read(phase108.ROOT/"fixed-verified.json")==dict(exact=2000)
    assert read(phase106.ROOT/"verified.json")==dict(exact=8000,reference=2000)
    assert read(phase108.PUBLIC/"design.json")["inference"]=={k:phase106.PLAN[k] for k in ("inference","F1","F2","F3","events","statistics")}
    assert PLAN["train_policy"]==PLAN["development_policy"]=="F0"
    spec=RUN.design()
    check_sources(spec["sources"])
    PUBLIC.mkdir(parents=True,exist_ok=True)
    path=PUBLIC/"design.json"
    frozen=dict(spec, inference={k:phase106.PLAN[k] for k in ("inference","F1","F2","F3","events","statistics")})
    if path.exists():
        assert read(path)==frozen
    else:
        phase103.write_json(path,frozen)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=["train","verify","fixed","branch","analysis","replay"])
    args=parser.parse_args()
    with Progress(ROOT, "10.9", resume=(ROOT/"status.json").exists()) as p:
        phase103.guard(p,3200)
        with configure("cuda",1):
            for stage in args.stages:
                if stage=="train":
                    preflight(p)
                    RUN.train(p)
                elif stage=="verify":
                    RUN.verify(p)
                elif stage=="fixed":
                    from .phase109_eval import fixed
                    preflight(p)
                    fixed(p)
                elif stage=="branch":
                    from .phase109_branch import branch
                    branch(p)
                elif stage=="analysis":
                    from .phase109_analysis import analyze
                    analyze(p)
                else:
                    from .phase109_media import publish
                    publish(p)


if __name__=="__main__":
    main()
