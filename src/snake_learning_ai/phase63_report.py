"""Separate legacy, new (primary) and pooled estimates. Never censor a seed."""
from statistics import mean, pstdev

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .phase3 import Agent, model_steps, read
from .phase4 import location
from .phase43 import MODES
from .phase52_analysis import validate_rows
from .phase62 import ROOT as PRIOR, weights as prior_weights
from .phase62_report import by_length, outcomes
from .phase63 import (EARLY, FORMAL, GROUPS, LATE, LIMIT, NEW, OLD, PUBLIC, ROOT, RULE,
                      SEEDS, SHORT, TRIALS, seed_for)
from .phase63_cause import investigate
from .phase63_probe import bank_stats, responses
from .protocol import load_protocol
from .training_report import style, write_csv

COLORS = ("#395a80", "#be4724", "#087e76", "#8252a4")
GROUP_COLORS = ("#395a80", "#087e76")
SECTIONS = {"A": OLD, "B": NEW, "C": SEEDS}
FLAGS = ("zero", "constant_q", "single_action")


def flags(history):
    result = {}
    for key in FLAGS:
        hits = [r["all"][key] for r in history]
        result[key+"_first"] = next((r["step"] for r, hit in zip(history, hits) if hit), None)
        result[key+"_times"] = sum(hits)
        result[key+"_temporary"] = any(a and not b for a, b in zip(hits, hits[1:]))
        result[key+"_persistent"] = len(hits) >= 3 and all(hits[-3:])
        result[key+"_last"] = hits[-1]
    return result


def collected(name):
    history = []
    last = 0
    for step in (EARLY if name in SHORT else EARLY+LATE):
        row = read(ROOT/name/f"probe-{step:07d}.json")
        if (row["start"] != last or row["step"] != step or sum(row["executed"]) != step-last
                or sum(row["reward_counts"].values()) != min(200000, step)):
            raise ValueError(f"Invalid interval at {name} {step}")
        history.append(row)
        last = step
    return history


def old_probes(name, bank):
    rows = []
    for step in model_steps():
        model = Agent(prior_weights(name, step), "cuda").online
        activations, q, _ = responses(model, bank)
        rows.append(dict(step=step, all=bank_stats(activations[-1], q)))
    return rows


def export_probes(histories):
    summary, layers, units, archives = [], [], [], []
    for trial, rows in histories.items():
        for r in rows:
            ident = dict(trial=trial, step=r["step"])
            if "archive" in r:
                diff = r["archive"]
                archives.append(dict(**ident, weights=diff["weights"], q=diff["q"],
                                     **{f"activation_{i}": n for i, n in enumerate(diff["activations"])}))
            for label in ("all", "straight", "diverse"):
                if label not in r:
                    continue
                v = r[label]
                summary.append(dict(**ident, bank=label, **{k: v[k] for k in (*FLAGS, "positive", "zero_inputs",
                               "q_variance", "q_range", "q_margin")}, greedy=v["greedy"], executed=r.get("executed"),
                               loss=r.get("loss"), food=r.get("food"), collisions=r.get("collisions"),
                               revisits=r.get("revisits"), reward_counts=r.get("reward_counts")))
            units.append(dict(**ident, **{f"unit_{i}": round(v, 4) for i, v in enumerate(r["all"]["unit_positive"])}))
            for entry in r.get("layers", []):
                layers.append(dict(**ident, **{k: entry.get(k) for k in r["layers"][0]}))
    for stem, values in (("probes", summary), ("layers", layers), ("units", units), ("archive_match", archives)):
        write_csv(PUBLIC/f"{stem}.csv", values)


def summarize(rows, history):
    summary, pairs, trials, bands = [], [], [], []
    for subset, seeds in SECTIONS.items():
        for mode in MODES:
            scores = {}
            for reward in ("R0", "R2"):
                meta = dict(cohort=subset, reward=reward, mode=mode)
                data = [r for r in rows if r["train_seed"] in seeds.values() and r["evaluation"] == mode
                        and r["reward"] == reward]
                if len(data) != len(seeds)*100:
                    raise ValueError("Incorrect cohort")
                label = f"{subset}-{reward}-{mode}"
                result = outcomes(label, data)
                scores[reward] = {}
                for key, seed in seeds.items():
                    episodes = [r for r in data if r["train_seed"] == seed]
                    trial = episodes[0]["policy"]
                    score = mean(r["food_eaten"] for r in episodes)
                    scores[reward][key] = score
                    if subset != "C":
                        trials.append(dict(**meta, key=key, seed=seed, trial=trial,
                                           **outcomes(trial+"-"+mode, episodes), **flags(history[trial])))
                failures = sum(s < RULE["low_score_cutoff"] for s in scores[reward].values())
                summary.append(dict(**meta, **result, failures=failures if mode == "M0" else None,
                                    failure_rate=failures/len(seeds) if mode == "M0" else None))
                bands.extend(by_length(label, data))
            diff = {k: scores["R2"][k]-scores["R0"][k] for k in seeds}
            pairs.append(dict(cohort=subset, mode=mode, mean_difference=mean(diff.values()),
                              sd=pstdev(diff.values()), **{k: diff.get(k) for k in SEEDS}))
    return summary, trials, pairs, bands


def publish(p, bank):
    p.stage("aggregation", detail="初期診断・旧モデルと新規モデルの照合")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    if any(read(ROOT/f"{key}.json")["episodes"] != 3000 for key in ("evaluated", "verified")):
        raise ValueError("Verify all new episodes first")
    histories = {n: collected(n) for n in TRIALS}
    fixed, development, resources = [], [], []
    protocol = load_protocol()
    for method, names in GROUPS.items():
        reward = FORMAL[method]
        legacy = [("Wide-" if reward == "R0" else "R2-")+k for k in OLD]
        for name in legacy+names:
            old = name in legacy
            if old:
                histories[name] = old_probes(name, bank)
            data = read((PRIOR if old else ROOT)/"fixed"/name/"episodes.json")
            validate_rows(data, name, protocol.seeds("comparison"))
            if any(r["train_seed"] != SEEDS[name[-1]] for r in data):
                raise ValueError("Training seed mismatch")
            fixed.extend(dict(r, reward=reward, cohort="A" if old else "B") for r in data)
            folder = location(name) if name.startswith("Wide") else (PRIOR if old else ROOT)/name
            for step in LATE:
                rows = read(folder/f"development-{step}"/"episodes.json")
                if [r["seed"] for r in rows] != list(protocol.seeds("development")):
                    raise ValueError("Unexpected development seeds")
                development.append(dict(trial=name, cohort="A" if old else "B", reward=reward,
                                        step=step, score=mean(r["food_eaten"] for r in rows)))
    for trial in TRIALS:
        final = read(ROOT/trial/"finished.json")
        logs = [read(ROOT/trial/f"step-{step:07d}.json") for step in range(10000, final["steps"]+1, 10000)]
        if (final["updates"] != 1+(final["steps"]-10000)//4 or
                sum(r["batch_count"] for r in logs) != final["updates"]):
            raise ValueError("Incorrect optimizer count")
        resources.append(dict(trial=trial, seed=seed_for(trial), **final,
                              training_seconds=sum(r["train_seconds"] for r in logs),
                              min_commit_mib=min(r["min_commit_free_mib"] for r in logs),
                              rss_mib=max(r["rss_mib"] for r in logs), vram_mib=max(r["vram_used_mib"] for r in logs),
                              min_available_mib=min(r["available_mib"] for r in logs)))
    export_probes(histories)
    investigate(bank.cpu())
    summary, trials, pairs, bands = summarize(fixed, histories)
    write_table(ROOT/"comparison", [r for r in fixed if r["cohort"] == "B"])
    write_table(ROOT/"pooled", fixed)
    write_table(PUBLIC/"comparison", summary)
    for stem, rows in (("trials", trials), ("paired", pairs), ("by_length", bands),
                       ("development", development), ("resources", resources),
                       ("status", [dict(trial=n, **flags(history)) for n, history in histories.items()])):
        write_csv(PUBLIC/f"{stem}.csv", rows)
    figures(histories, development, summary)
    p.wait("集計完了", "ビューア・テスト・Git 反映")


def figures(histories, development, summary):
    fig = Figure(figsize=(12, 7.4), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    titles = ("Positive final units (%)", "All-zero hidden vectors (%)", "Q variance across inputs", "Mean action Q gap")
    for ax, key, title in zip(axes, ("positive", "zero_inputs", "q_variance", "q_range"), titles):
        style(ax, title)
        for trial, color in zip(SHORT, COLORS):
            data = histories[trial]
            values = [r["all"][key] * (100 if key in ("positive", "zero_inputs") else 1) for r in data]
            ax.plot(np.asarray(EARLY)/1000, values, color=color, label=f"{trial} · {' / '.join(SHORT[trial])}")
        ax.axvspan(12, 13, color="#c54434", alpha=.12)
        if key.startswith("q_"):
            ax.set_yscale("symlog", linthresh=1e-8)
        ax.set_xlabel("Transitions (thousands)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(PUBLIC/"activation.png", dpi=150)

    fig = Figure(figsize=(12, 7.3), layout="constrained")
    for trial, ax in zip(SHORT, fig.subplots(2, 2).ravel()):
        style(ax, f"{trial} · {' / '.join(SHORT[trial])}")
        rows = histories[trial][10:]
        for i, label in enumerate(("Conv1", "Conv2", "Conv3", "Conv4", "FC1", "Q")):
            ax.plot([r["step"]/1000 for r in rows], [r["layers"][i]["grad_norm"] for r in rows],
                    label=label, lw=1.4)
        ax.axvspan(12, 13, color="#c54434", alpha=.12)
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.set_xlabel("Transitions (thousands) · last clipped gradient norm")
        ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(PUBLIC/"gradients.png", dpi=150)

    fig = Figure(figsize=(12, 9.6), layout="constrained")
    axes = fig.subplots(7, 2, sharex=True)
    for name, ax in zip(TRIALS, axes.ravel()):
        data = [r["all"]["unit_positive"] for r in histories[name][:len(EARLY)]]
        image = ax.imshow(np.array(data).T, aspect="auto", vmin=0, vmax=1, cmap="viridis",
                          interpolation="nearest", origin="lower")
        ax.set_ylabel(f"{name}\nunit")
    for ax in axes[-1]:
        ax.set_xlabel("Transitions (thousands)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Fraction positive on 1,000 inputs", shrink=.8)
    fig.savefig(PUBLIC/"heatmap.png", dpi=150)

    fig = Figure(figsize=(12, 7.2), layout="constrained")
    axes = fig.subplots(2, 2)
    for i, (method, names) in enumerate(GROUPS.items()):
        top, bottom = axes[:, i]
        style(top, f"{method} · {FORMAL[method]} · positive final units (%)")
        style(bottom, f"{method} · {FORMAL[method]} · Q variance across inputs")
        for name in names:
            data = histories[name][:len(EARLY)]
            top.plot(np.array(EARLY)/1000, [r["all"]["positive"]*100 for r in data], label=name[-1])
            bottom.plot(np.array(EARLY)/1000, [r["all"]["q_variance"] for r in data])
        top.legend(frameon=False, fontsize=8, ncol=5)
        bottom.set_yscale("symlog", linthresh=1e-8)
        bottom.set_xlabel("Transitions (thousands)")
    fig.savefig(PUBLIC/"formal.png", dpi=150)

    fig = Figure(figsize=(12, 4.7), layout="constrained")
    left, right = fig.subplots(1, 2)
    style(left, "Development · new trials · M0")
    style(right, "Fixed M0 · SD across training seeds")
    for i, (reward, color) in enumerate(zip(FORMAL.values(), GROUP_COLORS)):
        y = np.array([r["score"] for r in development if r["cohort"] == "B" and r["reward"] == reward]).reshape(5, 10)
        x = np.array(LATE)/LIMIT
        left.plot(x, y.mean(0), "o-", label=reward, color=color)
        left.fill_between(x, y.min(0), y.max(0), color=color, alpha=.12)
        rows = [r for r in summary if r["reward"] == reward and r["mode"] == "M0"]
        bars = right.bar(np.arange(3)+(.32*i-.16), [r["score_mean"] for r in rows],
                         yerr=[r["trial_sd"] for r in rows], width=.3, capsize=4, color=color)
        right.bar_label(bars, fmt="%.2f", fontsize=9, padding=4)
    left.set(xlabel="Transitions (millions)", ylabel="Mean food count")
    left.legend(frameon=False)
    right.set(xticks=range(3), xticklabels=["A · old (5)", "B · new (5)", "C · all (10)"],
              ylabel="Mean food count", ylim=(0,right.get_ylim()[1]*1.12))
    fig.savefig(PUBLIC/"learning.png", dpi=150)
