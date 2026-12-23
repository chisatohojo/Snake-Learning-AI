"""Extend the five verified AS2 runs by one million real steps each."""
import argparse
from pathlib import Path

from . import phase103, phase106, phase107
from .phase3 import configure, read
from .progress import Progress

ROOT = Path("outputs/phase10_8")
PUBLIC = Path("docs/phase10_8-results")
PLAN = read(Path(__file__).with_name("configs")/"phase108.json")
RUN = phase103.Extension(ROOT, PLAN, phase107, method="AS2")
NAMES, START, STOP, STEPS = RUN.names, RUN.start, RUN.stop, RUN.steps
load = RUN.load


def check_sources(sources):
    actual = {}
    for name in NAMES:
        record = sources[name]
        checkpoint = RUN.checkpoint(name, START)
        model = phase107.ROOT/name/"models"/f"model-{START}.pt"
        actual[checkpoint.as_posix()] = record["sha256"]
        actual[model.as_posix()] = record["model_sha256"]
    if actual != PLAN["hashes"]:
        raise ValueError("Phase 10.7 source hash mismatch")


def preflight(p):
    p.stage("test", detail="AS2 200万・元設定とモデル、完全保存の照合")
    phase103.guard(p, 1024)
    assert read(phase107.ROOT/"fixed-verified.json")==dict(checked=4000,reference=500)
    assert read(phase106.ROOT/"verified.json")==dict(exact=8000,reference=2000)
    assert read(phase107.PUBLIC/"design.json")["inference"]==phase106.PLAN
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
    with Progress(ROOT, "10.8", resume=(ROOT/"status.json").exists()) as p:
        phase103.guard(p,3200)
        with configure("cuda",1):
            for stage in args.stages:
                if stage=="train":
                    preflight(p)
                    RUN.train(p)
                elif stage=="verify":
                    RUN.verify(p)
                elif stage=="fixed":
                    from .phase108_eval import fixed
                    preflight(p)
                    fixed(p)
                elif stage=="branch":
                    from .phase108_branch import branch
                    branch(p)
                elif stage=="analysis":
                    from .phase108_analysis import analyze
                    analyze(p)
                else:
                    from .phase108_media import publish
                    publish(p)


if __name__=="__main__":
    main()
