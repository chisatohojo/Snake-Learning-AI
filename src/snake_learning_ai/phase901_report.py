"""Five fixed endpoints with the same exposure accounting as Phase 9.0."""
from . import phase90_report as shared
from .phase3 import read
from .phase901 import RUN, PUBLIC, FIXED, NAMES
from .training_report import write_csv


def high_length(rows):
    for low, high in ((50, 59), (60, 69), (70, 399)):
        group = [r for r in rows if low <= r["lower"] <= high]
        n = sum(r["steps"] for r in group)
        body = sum(r["body"] for r in group)
        wall = sum(r["wall"] for r in group)
        yield dict(lower=low, upper=high, exposure=n, self_hits=body, wall_hits=wall,
                   per_1000=1000*(wall+body)/n if n else None)


def publish(p):
    shared.publish(p, RUN, PUBLIC, FIXED)
    p.stage("aggregation", detail="高体長の曝露手数・直近3時点の持続性を検査")
    rows = read(RUN.root/"episodes.json")
    high = []
    for mode in shared.MODES:
        for step in FIXED:
            group = [r for r in rows if r["evaluation"] == mode and r["transition"] == step]
            for band in high_length(list(shared.by_length(step, mode, group))):
                high.append(dict(step=step, mode=mode, **band))
    write_csv(PUBLIC/"high-length.csv", high)
    stats = []
    for name in NAMES:
        probes = [read(RUN.root/name/f"probe-{step}.json")["all"]
                  for step in range(RUN.start+shared.PERIOD, RUN.end+1, shared.PERIOD)]
        for key in ("zero", "constant_q", "single_action"):
            flags = [probe[key] for probe in probes]
            stats.append(dict(trial=name, flag=key, hits=sum(flags), total=len(flags),
                              persistent=all(flags[-3:])))
    write_csv(PUBLIC/"persistence.csv", stats)
    p.wait("5時点の固定比較完了", "分岐分析の集計へ")
