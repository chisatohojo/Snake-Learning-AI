"""Phase 10.5: continue all five AS1 checkpoints without changing their training identity."""
import argparse
from pathlib import Path

from . import phase103, phase104
from .phase3 import configure, read
from .progress import Progress

ROOT = Path("outputs/phase10_5")
PUBLIC = Path("docs/phase10_5-results")
PLAN = read(Path(__file__).with_name("configs")/"phase105.json")
RUN = phase103.Extension(ROOT, PLAN, phase104)
NAMES, START, STOP, STEPS = RUN.names, RUN.start, RUN.stop, RUN.steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=["train","verify","fixed","analysis","report","replay"])
    args = parser.parse_args()
    with Progress(ROOT, "10.5", resume=(ROOT/"status.json").exists()) as p:
        phase103.guard(p,3200)
        with configure("cuda",1):
            for stage in args.stages:
                if stage in ("train","verify","fixed"):
                    getattr(RUN,stage)(p)
                else:
                    from . import phase105_analysis
                    getattr(phase105_analysis,stage)(p)


if __name__ == "__main__":
    main()
