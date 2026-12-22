"""Phase 10.7. AS2 continuation and paired comparisons with frozen AS1 trajectories."""
import argparse
from pathlib import Path

from . import phase102, phase103, phase106
from .phase3 import configure, read
from .progress import Progress

ROOT = Path("outputs/phase10_7")
PUBLIC = Path("docs/phase10_7-results")
PLAN = read(Path(__file__).with_name("configs")/"phase107.json")
RUN = phase103.Extension(ROOT, PLAN, phase102, method="AS2")
NAMES, START, STOP, STEPS = RUN.names, RUN.start, RUN.stop, RUN.steps
load = RUN.load


def preflight(p):
    phase103.guard(p, 1024)
    assert read(phase106.ROOT/"verified.json")==dict(exact=8000,reference=2000)
    assert read(phase106.ROOT/"design.json")==read(phase106.PUBLIC/"design.json")
    for k,v in phase106.PLAN.items():
        assert read(phase106.PUBLIC/"design.json")[k]==v
    assert PLAN["train_policy"]==PLAN["development_policy"]=="F0"
    RUN.preflight(p)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    phase103.write_json(PUBLIC/"design.json",dict(plan=PLAN,
        inference=phase106.PLAN, sources=read(ROOT/"design.json")["sources"]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=["train","verify","fixed","analysis","replay"])
    args=parser.parse_args()
    with Progress(ROOT, "10.7", resume=(ROOT/"status.json").exists()) as p:
        phase103.guard(p,3200)
        with configure("cuda",1):
            for stage in args.stages:
                if stage=="train":
                    preflight(p)
                    RUN.train(p)
                elif stage=="verify":
                    RUN.verify(p)
                elif stage=="fixed":
                    from .phase107_eval import fixed
                    fixed(p)
                elif stage=="analysis":
                    from .phase107_analysis import analyze
                    analyze(p)
                else:
                    from .phase107_media import publish
                    publish(p)


if __name__=="__main__":
    main()
