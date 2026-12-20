"""Phase 10.0. Matched training seeds are the units of uncertainty."""
from statistics import mean, median, pstdev, stdev

from matplotlib.figure import Figure
import numpy as np

from .comparison import write_table
from .phase3 import read
from .phase4 import location
from .phase43 import MODES
from .phase100 import PUBLIC, ROOT, PLAN, NAMES, SEEDS, guard
from .protocol import load_protocol
from .training import write_json
from .training_report import style

GROUPS = {"Base": "Wide-", "Order": "Order-"}
COLORS = ["#3b628c", "#cb532a"]
BANDS = [*PLAN["bands"], "30+", "all"]
COUNT = ("steps tail split free lost ate eat_lost eat_trap valid10 hit10 valid50 hit50 "
         "avoidable forced recent_trap").split()


def ratio(a, b):
    return a/b if b else None


def bootstrap(delta):
    spec = PLAN["bootstrap"]
    rng = np.random.default_rng(spec["seed"])
    sample = rng.choice(np.asarray(delta, float), (spec["draws"], len(delta)))
    return np.quantile(sample.mean(1), spec["interval"]).tolist()


def summary(rows):
    scores = [r["food_eaten"] for r in rows]
    steps = sum(r["steps"] for r in rows)
    times = [r["steps_per_food"] for r in rows if r["food_eaten"]]
    def count(k):
        return sum(r[k] for r in rows)
    wall = sum(r["end_reason"] == "wall_collision" for r in rows)
    body = sum(r["end_reason"] == "self_collision" for r in rows)
    n = len(rows)
    assert wall+body == count("avoidable")+count("forced")
    reach = {}
    for threshold in (30, 40, 50, 60):
        number = sum(r["length"] >= threshold for r in rows)
        reach[f"n{threshold}"] = number
        reach[f"reach{threshold}"] = number/n
    seeds = [mean(r["food_eaten"] for r in rows if r["train_seed"] == v) for v in
             sorted(set(r["train_seed"] for r in rows))]
    return dict(n=n, trials=len(seeds), score=mean(scores), median=median(scores), maximum=max(scores),
                sd=pstdev(seeds) if len(seeds)>1 else None, sample_sd=stdev(seeds) if len(seeds)>1 else None,
                episode_sd=pstdev(scores), survival=count("survival_steps")/n,
                steps=steps, zero_scores=n-len(times), food_n=len(times), efficiency=mean(times) if times else None,
                occupancy=count("occupancy")/n, wall=wall/n, body=body/n, won=count("won")/n,
                timeout=sum(r["end_reason"] == "no_food_limit" for r in rows)/n, loop=count("loop")/n,
                avoidable=count("avoidable"), forced=count("forced"), changes=count("changed"),
                avoidable_rate=ratio(count("avoidable"), wall+body), forced_rate=ratio(count("forced"), wall+body),
                collisions_1k=1000*(wall+body)/steps, **reach)


def spatial(data, key):
    rows = [r for r in data if key == "all" or r["length"] == key
            or (key == "30+" and r["length"] >= 30)]
    c = {k: sum(r.get(k, 0) for r in rows) for k in COUNT}
    n = c["steps"]
    return dict(band=key, episodes=len({(r["name"], r["seed"]) for r in rows}), **c,
                tail_rate=ratio(c["tail"], n), split_rate=ratio(c["split"], n),
                free_mean=ratio(c["free"], n), lost_1k=ratio(1000*c["lost"], n),
                collisions_1k=ratio(1000*(c["avoidable"]+c["forced"]), n),
                loss_hit10=ratio(c["hit10"], c["valid10"]), loss_hit50=ratio(c["hit50"], c["valid50"]),
                trap_rate=ratio(c["eat_trap"], c["ate"]), eat_loss_rate=ratio(c["eat_lost"], c["ate"]))


def standardize(space, mode, label):
    """Exploratory overlap weighting. Give both runs the same length distribution."""
    pairs = []
    for k in (30, 40, 50, 60):
        a, b = [r for r in space if r["mode"] == mode and r["label"] == label and r["band"] == k]
        common = min(a["steps"], b["steps"])
        if common:
            pairs.append((a, b, common))
    den = sum(w for _, _, w in pairs)
    row = dict(mode=mode, label=label, common=den,
               **{f"exposure{k}": sum(w for a, b, w in pairs if a["band"] == k) for k in (30, 40, 50, 60)})
    for key in ("tail_rate", "split_rate", "free_mean", "lost_1k", "collisions_1k"):
        for i, group in enumerate(GROUPS):
            row[group+"_"+key] = ratio(sum(pair[i][key]*pair[2] for pair in pairs), den)
        row[key] = row["Order_"+key]-row["Base_"+key] if den else None
    return row


def compare():
    fixed, summaries, space, paired, intervals = [], [], [], [], []
    for group, prefix in GROUPS.items():
        all_rows, all_bands = [], []
        for label in SEEDS:
            folder = ROOT/"fixed"/(prefix+label)
            all_rows.extend(read(folder/"episodes.json"))
            all_bands.extend(read(folder/"length.json"))
        fixed.extend(dict(group=group, **r) for r in all_rows)
        for mode in MODES:
            for label in ["all", *SEEDS]:
                rows = [r for r in all_rows if r["evaluation"] == mode and label in ("all", r["policy"][-1])]
                bands = [r for r in all_bands if r["mode"] == mode and label in ("all", r["name"][-1])]
                meta = dict(group=group, mode=mode, label=label)
                assert len(rows) == (500 if label == "all" else 100)
                stats = summary(rows)
                summaries.append(dict(**meta, **stats))
                for k in BANDS:
                    result = spatial(bands, k)
                    if k == "all":
                        for field in ("steps", "avoidable", "forced"):
                            assert result[field] == stats[field]
                    space.append(dict(**meta, **result))
    assert summaries[0]["score"] == 32.014
    for mode in MODES:
        for label, seed in SEEDS.items():
            old, new = [r for r in summaries if r["label"] == label and r["mode"] == mode]
            old30, new30 = [r for r in space if r["label"] == label and r["mode"] == mode and r["band"] == "30+"]
            diff = {}
            for keys, a, b in [
                (["score", "survival", "efficiency", "reach30", "reach40", "reach50", "reach60",
                  "loop", "body", "wall", "occupancy", "collisions_1k"], old, new),
                (["lost_1k", "tail_rate", "split_rate", "loss_hit10", "loss_hit50"], old30, new30)]:
                for k in keys:
                    diff[k] = b[k]-a[k] if None not in (a[k], b[k]) else None
            paired.append(dict(mode=mode, label=label, seed=seed, base=old["score"], order=new["score"], **diff))
        for k in diff:
            values = [r[k] for r in paired if r["mode"] == mode and r[k] is not None]
            low, high = bootstrap(values) if len(values) == 5 else (None, None)
            intervals.append(dict(mode=mode, metric=k, n=len(values), mean=mean(values) if values else None,
                                  sd=stdev(values) if len(values)>1 else None, low=low, high=high))
    standardized = [standardize(space, mode, label) for mode in MODES for label in SEEDS]
    return dict(fixed=fixed, summary=summaries, escape=space, pairs=paired, bootstrap=intervals,
                standardized=standardized)


def learning(summary_rows):
    curve, probes, failure, ood, runtime = [], [], [], [], []
    dev = list(load_protocol().seeds("development"))
    for group, prefix in GROUPS.items():
        for label, seed in SEEDS.items():
            name = prefix+label
            folder = ROOT/name if group == "Order" else location(name)
            for step in range(100000, 1000001, 100000):
                path = folder/f"development-{step}.json" if group=="Order" else folder/f"development-{step}"/"episodes.json"
                rows = read(path)
                assert [(r["policy"], r["policy_seed"], r["seed"]) for r in rows] == [(name, seed, s) for s in dev]
                curve.append(dict(group=group, name=name, step=step, n=len(rows),
                                  score=mean(r["food_eaten"] for r in rows),
                                  survival=mean(r["survival_steps"] for r in rows)))
    for name in NAMES:
        folder = ROOT/name
        logs = [read(folder/f"log-{step}.json") for step in range(10000, 1000001, 10000)]
        for i in range(9, 100, 10):
            block = logs[i-9:i+1]
            weights = np.diff([logs[i-10]["updates"] if i>9 else 0]+[r["updates"] for r in block])
            loss, q, grad = np.average([r["mean"] for r in block], axis=0, weights=weights)
            data = dict(logs[i]["probe"])
            minimum, avg, sd, maximum = data.pop("q")
            a, b, c = data.pop("actions")
            probes.append(dict(name=name, **data, loss=loss, train_q=q, grad=grad, minimum=minimum,
                               mean=avg, sd=sd, maximum=maximum, straight=a, left=b, right=c))
        score = next(r["score"] for r in summary_rows if r["group"] == "Order" and r["mode"] == "M0"
                     and r["label"] == name[-1])
        failure.append(dict(name=name, score=score, failed=score<1, **{
            "persistent_"+k: all(r[k] for r in probes[-3:]) for k in ("zero", "single_action", "constant_q")}))
        ood.extend(read(ROOT/"fixed"/name/"ablation.json"))
        seconds = sum(r["seconds"] for r in logs)
        runtime.append(dict(name=name, seconds=seconds, speed=1000000/seconds, updates=logs[-1]["updates"],
                            save_seconds=sum(r["save_s"] for r in logs),
                            rss_mib=max(r["rss_mib"] for r in logs),
                            vram_mib=max(r["vram_used_mib"] for r in logs),
                            min_commit_mib=min(min(r["min_commit_mib"], r["commit_free_mib"]) for r in logs),
                            initial_max_abs=read(folder/"initial.json")["max_error"]))
    return dict(development=curve, stability=probes, failures=failure, ablation=ood, runtime=runtime)


def graphs(tables):
    fig = Figure(figsize=(12, 8), layout="constrained")
    ax, pair, reach, modes = fig.subplots(2, 2).flat
    for group, color in zip(GROUPS, COLORS, strict=True):
        dev = [r["score"] for r in tables["development"] if r["group"] == group]
        curves = np.reshape(dev, (5, 10))
        x = np.arange(1, 11)*100
        ax.plot(x, curves.T, color=color, lw=.8, alpha=.25)
        ax.plot(x, curves.mean(0), color=color, lw=2.7, marker="o", label="O2-"+group)
        main = [r for r in tables["summary"] if r["group"] == group and r["label"] == "all"]
        reach.plot(["30", "40", "50", "60"], [100*main[0][f"reach{k}"] for k in (30, 40, 50, 60)],
                   marker="o", color=color, label=group)
        modes.bar(np.arange(3)+(-.18 if group=="Base" else .18), [r["score"] for r in main], width=.36,
                  color=color, label=group)
    for r in tables["pairs"]:
        if r["mode"] == "M0":
            pair.plot(["Base", "Order"], [r["base"], r["order"]], marker="o", label=r["label"])
    modes.set_xticks(range(3), MODES)
    ax.set_xlabel("Transitions (thousands)")
    for panel, title in zip((ax, pair, reach, modes), ("Development M0  /  five training seeds",
            "Fixed M0  /  paired scores", "M0  /  reaching length (%)", "Fixed scores  /  M1 & M2 assisted")):
        style(panel, title)
        panel.legend(frameon=False, ncol=2)
    fig.savefig(PUBLIC/"performance.png", dpi=150)
    fig = Figure(figsize=(12, 9), layout="constrained")
    for panel, (k, title, scale) in zip(fig.subplots(3, 2).flat, [
        ("tail_rate", "Static tail reachable (%)", 100), ("lost_1k", "Loss events per 1,000 moves", 1),
        ("split_rate", "Separated space (%)", 100), ("free_mean", "Mean accessible cells", 1),
        ("loss_hit10", "Collision within 10 moves of loss (%)", 100),
        ("loss_hit50", "Collision within 50 moves of loss (%)", 100)]):
        style(panel, title)
        for group, color in zip(GROUPS, COLORS, strict=True):
            rows = [r for r in tables["escape"] if r["group"] == group and r["label"] == "all"
                    and r["mode"] == "M0" and isinstance(r["band"], int)]
            panel.plot(["3–9","10–19","20–29","30–39","40–49","50–59","60+"],
                       [np.nan if r[k] is None else scale*r[k] for r in rows], color=color,
                       marker="o", label=group)
        panel.legend(frameon=False)
    fig.savefig(PUBLIC/"escape.png", dpi=150)
    fig = Figure(figsize=(12, 8), layout="constrained")
    for panel, k, title in zip(fig.subplots(2, 3).flat, ["loss","grad","mean","variance","active","order_norm"],
                               ["TD loss","Gradient norm","Probe mean Q","Input Q variance",
                                "Positive activation fraction","Order filter norm"]):
        style(panel, title)
        for name in NAMES:
            panel.plot(np.arange(1,11)*100,[r[k] for r in tables["stability"] if r["name"]==name],
                       marker=".", label=name[-1])
        panel.set_xlabel("Transitions (thousands)")
        if k=="loss":
            panel.legend(frameon=False, ncol=3)
    fig.savefig(PUBLIC/"stability.png", dpi=150)


def publish(p):
    p.stage("aggregation", detail="対応 bootstrap・体長別診断・学習安定性")
    guard(p, 256)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    tables = compare()
    tables.update(learning(tables["summary"]))
    for key, rows in tables.items():
        write_table(PUBLIC/key, rows)
    write_json(PUBLIC/"design.json", read(ROOT/"design.json"))
    write_json(PUBLIC/"pilot.json", read(ROOT/"pilot.json"))
    graphs(tables)
    p.wait("集計・グラフ検証へ", "リプレイ生成")
