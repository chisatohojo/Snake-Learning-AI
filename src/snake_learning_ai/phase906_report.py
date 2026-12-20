"""Stream episode detail to local files. Publish cohort summaries with denominators."""
from collections import defaultdict
import csv
from time import perf_counter

from matplotlib.figure import Figure
import numpy as np

from .comparison import write_table
from .phase3 import read
from .phase905 import episodes as history
from .phase905_stats import rate
from .phase906 import ROOT, PUBLIC, STEPS, NAMES, merged_episodes, manifest, ready
from .phase906_analysis import Results, artificial, average
from .phase906_space import LAGS, BANDS
from .training import write_json
from .training_report import style

COLORS = ("#284d80", "#0b8575", "#bf5527")
LABELS = ["3–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60+"]


def pooled(data):
    n = data["n"]
    metrics = ("free", "ratio", "split", "safe", "single", "no_exit", "tail", "food",
               "components", "lost", "trapped", "reach10", "tail10", "food10", "reach50",
               "tail50", "food50")
    return dict(states=n, **{k:rate(data[k], n) for k in metrics},
                valid50=data["valid"], survival50=rate(data["alive"], data["valid"]))


def population(result):
    for c in STEPS:
        for name in ("all", *NAMES):
            rows = [r for r in result.events if r["condition"] == c and name in ("all", r["trial"])]
            flags = list(rows[0])[7:]
            yield dict(condition=c, trial=name, episodes=len(rows), steps=sum(r["steps"] for r in rows),
                       score=average(r["score"] for r in rows), **{k:sum(r[k] for r in rows) for k in flags})


def timeline(result):
    for c in STEPS:
        for lag in LAGS:
            rows = [r for r in result.timeline if r["condition"] == c and r["lag"] == lag]
            pairs = [(r, result.samples[c, "normal", (r["trial"], r["length"])]) for r in rows]
            pairs = [(r, normal) for r, normal in pairs if normal["n"]]
            stats = {}
            for key in ("free", "ratio", "tail", "food", "safe", "split"):
                stats[key] = average(r[key] for r in rows)
                stats["matched_"+key] = average(r[key] for r, _ in pairs)
                stats["normal_"+key] = average(n[key]/n["n"] for _, n in pairs)
            yield dict(condition=c, lag=lag, n=len(rows), matched=len(pairs),
                       length=average(r["length"] for r in rows), hunger=average(r["hunger"] for r in rows),
                       **stats)


def food_changes(result):
    for c in STEPS:
        rows = [r for r in result.deltas if r["condition"] == c]
        for label in ("all", *BANDS):
            group = [r for r in rows if label in ("all", r["band"])]
            loss = [r for r in group if r["loss"]]
            others = [r for r in group if not r["before"] and not r["after"]]
            yield dict(condition=c, band=label, n=len(group), losses=len(loss), kept=len(others),
                       **{k:average(r[k] for r in group) for k in
                          ("before", "after", "loss", "forced", "safe_before", "safe_after", "hit10")},
                       hit10_loss=average(r["hit10"] for r in loss),
                       hit10_kept=average(r["hit10"] for r in others))


def ad_summary(result):
    groups = defaultdict(list)
    for (source, group, label, h, name, seed), obj in result.ad.items():
        groups[source, group, label, h].append(obj)
    for (source, group, label, h), objs in groups.items():
        n = sum(o.n for o in objs)
        valid = sum(o.valid for o in objs)
        better = sum(o.better for o in objs)
        worse = sum(o.worse for o in objs)
        net = better-worse
        if source == "new" and group == label == "all" and h == 10:
            if (n, valid, better, worse) != (23617, 23605, 118, 98):
                raise ValueError("A/D reference mismatch")
        for weight in (("board", "episode") if group == "all" else ("board",)):
            row = dict(source=source, group=group, label=label, h=h, weight=weight, boards=n,
                       episodes=len(objs), paired=valid, better=better, worse=worse, net=net,
                       net_rate=rate(net, valid), survival=sum(o.ds for o in objs)/n,
                       food=sum(o.df for o in objs)/n)
            if weight == "episode":
                row.update(net_rate=average(o.row()["net_rate"] for o in objs),
                           survival=average(o.ds/o.n for o in objs), food=average(o.df/o.n for o in objs))
            yield row


def post_summary(result):
    for (c, tag, pool, mode), v in sorted(result.post.items()):
        yield dict(condition=c, tag=tag, pool=pool, method=mode, boards=v["n"], noncollision=v["valid"],
                   **{k:rate(v[k], v["valid"]) for k in ("free", "tail", "safe")},
                   **{k:rate(v[k], v["n"]) for k in ("survival", "food", "immediate")},
                   n10=v["n10"], hit10=rate(v["hits10"], v["n10"]),
                   n50=v["n50"], hit50=rate(v["hits50"], v["n50"]))


def writer(f):
    output = None
    def append(row):
        nonlocal output
        if output is None:
            output = csv.DictWriter(f, fieldnames=list(row))
            output.writeheader()
        output.writerow(row)
    return append


def publish(p):
    p.stage("aggregation", detail="時系列・重複状態・A対D・高体長の分岐集計")
    design = manifest()
    if read(ROOT/"design.json") != design:
        raise ValueError("Source changed")
    cuts = {r["name"]: r["fixed"] for r in design["previous"]}
    result = Results()
    previous = history()
    start = perf_counter()
    with (ROOT/"states.csv").open("w", newline="", encoding="utf-8") as f, (
            ROOT/"actions.csv").open("w", newline="", encoding="utf-8") as g:
        states, actions = writer(f), writer(g)
        for j, ep in enumerate(merged_episodes(), 1):
            ready(p)
            result.track(ep, states)
            result.actions(ep, actions)
            if ep["condition"] == "P2":
                saved = next(previous)
                if (ep["name"], ep["seed"]) != (saved["name"], saved["seed"]):
                    raise ValueError("A/D key mismatch")
                result.audit(ep, saved, cuts[ep["name"]])
            speed = j/(perf_counter()-start)
            p.update(detail=f"集計 {j}/750 件 · {speed:.1f} 件/秒", remaining_s=(750-j)/speed)
    run = read(ROOT/"run.json")
    extra = read(ROOT/"entry.json")
    if (len(result.events) != 750 or sum(r["steps"] for r in result.events) != run["steps"]
            or result.forks["new"]+result.forks["904"]+result.forks["905"] != run["branches"]+extra["added"]):
        raise ValueError("Incomplete audit")
    alias = result.aliases.summary()
    write_json(PUBLIC/"natural-examples.json", result.aliases.examples)
    del result.aliases
    print("O2", alias, flush=True)
    lengths = [dict(condition=c, band=b, **pooled(result.samples[c, "length", b]))
               for c in STEPS for b in ("all", *BANDS)]
    survival = [dict(condition=c, group=b, **pooled(result.samples[c, "tail", b]))
                for c in STEPS for b in (0, 1, *(f"{n}-{k}" for n in BANDS for k in (0, 1)))]
    rescued = [dict(condition=c, band=b, **pooled(result.samples[c, "lost", b]))
               for c in STEPS for b in BANDS]
    comparisons = [dict(condition=c, tag=t, pool=pool, h=h, available=result.forks[c, t], **o.row())
                   for (c, t, pool, h), o in sorted(result.cf.items())]
    tables = dict(length=lengths, tail=survival, disconnected=rescued, timing=list(timeline(result)),
                  population=list(population(result)), eating=list(food_changes(result)), loops=result.loops,
                  forecasts=list(ad_summary(result)), paired=comparisons, branches=list(post_summary(result)),
                  natural=[alias], artificial=artificial(), endings=result.events)
    tables["overlap"] = [dict(h=h, **{k:result.cover[h, k] for k in ("steps", "distinct", "overlap")})
                         for h in (10, 50)]
    tables["alternatives"] = [dict(condition=c, tag=tag, **counts)
                              for (c, tag), counts in sorted(result.diagnostics.items())]
    for key, rows in tables.items():
        write_table(PUBLIC/key, rows)
    write_table(ROOT/"collision-windows", result.timeline)
    write_table(ROOT/"food-events", result.deltas)
    write_json(PUBLIC/"runtime.json", dict(run=run, extra=extra, pilot=read(ROOT/"pilot.json"),
               origins={k:result.forks[k] for k in ("904", "905", "new")}))
    figures(tables)
    p.wait("分析完了", "ビューア・検証へ")


def figures(t):
    fig = Figure(figsize=(13, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    for ax, title, ylabel in zip(axes.flat,
            ("Tail disconnected by body length", "Static space before collision",
             "Survival by current static tail access", "Tail disconnected around food pickup"),
            ("States (%)", "Reachable fraction (%)", "Survival through 50 moves (%)", "States (%)")):
        style(ax, title)
        ax.set_ylabel(ylabel)
    for j, (c, color) in enumerate(zip(STEPS, COLORS)):
        rows = [r for r in t["length"] if r["condition"] == c and r["band"] != "all"]
        axes[0, 0].plot(LABELS, [100*r["trapped"] if r["states"] else np.nan for r in rows],
                        "o-", color=color, label=c)
        timing = [r for r in t["timing"] if r["condition"] == c][::-1]
        for k, ls in (("matched_ratio", "-"), ("normal_ratio", "--")):
            axes[0, 1].plot([str(r["lag"]) for r in timing], [100*r[k] for r in timing],
                            color=color, linestyle=ls, marker="." if ls == "-" else None)
        tails = [r for r in t["tail"] if r["condition"] == c and r["group"] in (0, 1)]
        axes[1, 0].bar(np.arange(2)+(j-1)*.25, [100*r["survival50"] for r in tails],
                       width=.24, color=color, label=c)
        food = next(r for r in t["eating"] if r["condition"] == c and r["band"] == "all")
        axes[1, 1].plot(["Before", "After"], [100*food["before"], 100*food["after"]],
                        "o-", color=color, label=c)
    axes[0, 0].legend()
    axes[0, 1].set_xlabel("Moves before collision decision · dashed = matched normal")
    axes[1, 0].set_xticks([0, 1], ["Disconnected", "Reachable"])
    axes[1, 0].legend(ncol=3, loc="lower right")
    axes[1, 1].legend()
    fig.savefig(PUBLIC/"escape.png", dpi=145)
    fig = Figure(figsize=(13, 4.8), layout="constrained")
    left, right = fig.subplots(1, 2)
    style(left, "Main endings · 250 episodes per model family")
    style(right, "Spatial cycles by trial · 50 episodes each")
    for j, (c, color) in enumerate(zip(STEPS, COLORS)):
        data = [r for r in t["population"] if r["condition"] == c]
        for ax, vals in ((left, [data[0][k] for k in ("avoidable", "forced", "timeout")]),
                         (right, [r["loop"] for r in data[1:]])):
            bars = ax.bar(np.arange(len(vals))+(j-1)*.25, vals, width=.24, color=color, label=c)
            ax.bar_label(bars, fontsize=9)
            ax.set_ylabel("Episodes")
            ax.margins(y=.2)
    left.set_xticks(range(3), ["Safe move existed", "No safe move", "Timeout"])
    right.set_xticks(range(5), list("ABCDE"))
    left.legend()
    right.legend()
    fig.savefig(PUBLIC/"endings.png", dpi=145)

    fig = Figure(figsize=(12, 4.6), layout="constrained")
    for ax, metric, title, scale in zip(fig.subplots(1, 2), ("free", "hit50"),
            ("Accessible cells after moving", "Collision within 50 moves"), (1, 100)):
        style(ax, title)
        for j, mode in enumerate(("Q", "area")):
            vals = [r[metric]*scale for r in t["branches"] if r["pool"] == "wider" and
                    r["tag"] == "entry" and r["method"] == mode]
            bars = ax.bar(np.arange(3)+(j-.5)*.37, vals, width=.36, label=mode, color=COLORS[j])
            ax.bar_label(bars, fmt="%.1f")
        ax.set(xticks=range(3), xticklabels=list(STEPS), ylabel="Cells" if scale == 1 else "Collision (%)")
        ax.margins(y=.25)
        ax.legend(ncol=2)
    fig.supxlabel("Only pre-loss states with a strictly wider safe move · retrospective selection")
    fig.savefig(PUBLIC/"entry.png", dpi=145)
