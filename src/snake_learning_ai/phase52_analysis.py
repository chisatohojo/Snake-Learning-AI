"""Paired train-time and inference-time mask experiment on fixed comparison seeds."""
import hashlib
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev
from time import time

import numpy as np
import torch
from matplotlib.figure import Figure

from .cnn import CNNInference
from .comparison import representative_episode, write_table
from .diagnostics import records, trace
from .masked import DESIGN, MaskedTrainer, masked_config
from .phase3 import Agent, load_state, model_steps, read
from .phase4 import SEEDS, config_for, location, model_path
from .phase43 import Decisions, MODES
from .phase51_analysis import metrics, outcomes, same_trace
from .phase52 import GROUPS, ROOT, STEPS, TRIALS, manifest, weights
from .protocol import load_protocol
from .replay import Replay
from .training import write_json
from .training_report import style, write_csv

PUBLIC = Path("docs/phase5_2-results")
DEV_EPISODES = 5000
FIXED_EPISODES = 4500
COLORS = ("#436180", "#d36228", "#008672")


class CachedInference(CNNInference):
    """Reuse only the raw Q vector on identical O2; recompute masks at every step."""

    def __init__(self, model, device):
        self.network = CNNInference(model, device)
        self.cache = {}

    def __call__(self, obs):
        key = obs.tobytes()
        if key not in self.cache:
            raw = self.network(obs)
            # CUDA graph replays overwrite the output tensor.
            self.cache[key] = (raw, self.network.last_q.to("cpu", copy=True))
        raw, self.last_q = self.cache[key]
        return raw


def load_agent(name, device, step=STEPS):
    archived = name in GROUPS["T0"]
    path = model_path(name, step) if archived else weights(name, step)
    agent = Agent(path, device)
    cfg = config_for("C") if archived else masked_config(name[:2])
    if (agent.name, agent.seed, agent.steps, agent.config) != (name, SEEDS[name[-1]], step, cfg):
        raise ValueError(f"Unexpected model at {path}")
    return agent


def check_run(device):
    if read(ROOT / "training.json")["settings"] != manifest(device):
        raise ValueError("Changed training settings")
    if list(MODES) != DESIGN["fixed_masks"]:
        raise ValueError("Unexpected evaluation modes")
    for name in TRIALS:
        end = read(ROOT / name / "finished.json")
        if end["steps"] != STEPS or end["updates"] != 247501:
            raise ValueError(f"Incomplete training of {name}")
        if not all(weights(name, step).exists() for step in model_steps()):
            raise ValueError(f"Missing models of {name}")


def play(agent, env, seed, mode):
    decision = Decisions(mode)
    row = trace(agent, env, seed, decision=decision)
    return dict(row, masks=decision.masks, counts=decision.counts, mode=mode)


def describe(row, method, *, seeds=SEEDS):
    mode = row["mode"]
    result = outcomes(row, method + "-" + mode, seeds=seeds)
    c = row["counts"]
    if (c["forced"] != result["forced"] or c["avoidable"] != result["avoidable"]
            or c["changed"] != c["prevented"] + c["safe_redirect"]
            or (mode == "M0" and c["changed"]) or (mode == "M2" and result["avoidable"])):
        raise ValueError("Inconsistent collision or intervention counts")
    digest = hashlib.sha256()
    for field, dtype in (("actions", "u1"), ("masks", "u1"), ("q", "<f4"), ("scores", "<u2")):
        digest.update(np.asarray(row[field], dtype=dtype).tobytes())
    return dict(result, training=method, evaluation=mode, digest=digest.hexdigest(),
                restricted=sum(mask not in (0, 7) for mask in row["masks"]),
                **{k: c[k] for k in ("changed", "prevented", "fallback", "safe_redirect", "tail_excluded")})


def validate_rows(rows, name, seeds):
    expected = [(s, m) for s in seeds for m in MODES]
    if [(r["seed"], r["evaluation"]) for r in rows] != expected or any(r["policy"] != name for r in rows):
        raise ValueError(f"Incorrect seed or mode coverage for {name}")


def verify_checkpoint(name, device):
    files = sorted((ROOT / name / "checkpoints").glob("step-*.pt"))
    if [path.name for path in files] != ["step-0990000.pt", "step-1000000.pt"]:
        raise ValueError("Wrong checkpoint generations")
    trainer = MaskedTrainer("DDQN", SEEDS[name[-1]], masked_config(name[:2]), device)
    trainer.restore(files[-1])
    if (trainer.steps != STEPS or trainer.updates != 247501 or
            any(int(s["step"].item()) != trainer.updates for s in trainer.optimizer.state.values())):
        raise ValueError("Invalid optimizer state")
    torch.testing.assert_close(trainer.online.state_dict(), load_state(weights(name))["online"],
                               check_device=False, atol=0, rtol=0)
    data = trainer.buffer.data
    bits = data[:, 206]
    if np.any((bits != 0) & ((bits & (1 << data[:, 202])) == 0)):
        raise ValueError("Training selected an excluded action")
    if trainer.actions:
        _, nxt, *_ = trainer.buffer.tensors(torch.from_numpy(data[-1:]))
        np.testing.assert_array_equal(nxt[0].numpy(), trainer.obs[0])
        if data[-1, 207] != trainer.obs[1]:
            raise ValueError("Changed next mask")
    trainer.env.close()


def fixed(p, device, verify=False):
    check_run(device)
    run_matrix(p, device, verify, root=ROOT, groups=GROUPS, baseline="T0",
               load_model=load_agent, verify_state=verify_checkpoint)


def run_matrix(p, device, verify, *, root, groups, baseline, load_model, verify_state, diagnostics=None,
               training_seeds=SEEDS, expected_count=FIXED_EPISODES):
    """Paired endpoint models crossed with M0, M1 and M2."""
    seeds = list(load_protocol().seeds("comparison"))
    if len(seeds) != 100:
        raise ValueError("Expected 100 comparison seeds")
    if not verify:
        p.update(evaluated=DEV_EPISODES)
    count = 0
    started = time()
    for method, names in groups.items():
        for name in names:
            p.stage("test" if verify else "evaluation", method=f"{method} DDQN", trial=name, seed=training_seeds[name[-1]],
                    detail=("再現性検証" if verify else "固定評価") + f" {method} / M0・M1・M2 / {count} 件処理済み")
            folder = root / "fixed" / name
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / "episodes.json"
            if verify or path.exists():
                expected = read(path)
                validate_rows(expected, name, seeds)
                if not verify:
                    for saved in expected:
                        p.evaluation(saved["food_eaten"])
                    count += len(expected)
                    continue
            if verify and method != baseline:
                verify_state(name, device)
            agent = load_model(name, device)
            if not verify:
                agent.greedy = CachedInference(agent.online, device)
            saved_t0 = records(name, "comparison") if method == baseline else None
            rows, actions = [], {}
            with agent.wrapper(agent.protocol.make_env()) as env:
                for seed in seeds:
                    if not verify:
                        agent.greedy.cache.clear()
                    for mode in MODES:
                        row = play(agent, env, seed, mode)
                        if saved_t0 is not None and mode == "M0":
                            same_trace(row, next(saved_t0))
                        summary = describe(row, method, seeds=training_seeds)
                        if diagnostics is not None:
                            summary.update(diagnostics(row, method))
                        if verify:
                            if summary != expected[len(rows)]:
                                raise ValueError(f"Changed comparison at {name} / {mode} / {seed}")
                        else:
                            actions[seed, mode] = row["actions"]
                            p.evaluation(row["food_eaten"])
                        rows.append(summary)
                        count += 1
            validate_rows(rows, name, seeds)
            if not verify:
                p.stage("replay", detail=f"固定比較 {name} / 代表リプレイ")
                for mode in MODES:
                    best = representative_episode([r for r in rows if r["evaluation"] == mode])
                    seed = best["seed"]
                    Replay(seed, agent.protocol.config, tuple(actions[seed, mode])).save(folder / (mode+".json"))
                write_json(path, rows)
            print(name, count, flush=True)
    if count != expected_count:
        raise ValueError("Incomplete comparison")
    dest = "verified" if verify else "evaluated"
    write_json(root / (dest + ".json"), dict(episodes=count, seconds=time()-started))
    p.wait("全件再現確認済み" if verify else "固定評価終了", "集計・検証と Git 反映")


def summarize_cell(label, data):
    result = metrics(label, data, STEPS)
    totals = {key: sum(r[key] for r in data)
              for key in ("restricted", "changed", "prevented", "fallback", "safe_redirect", "tail_excluded", "steps")}
    mode = data[0]["evaluation"]
    return dict(result, **totals, interventions_per_1000=1000*totals["changed"]/totals["steps"],
                evaluation_policy={"M0": "NN only", "M1": "O2 rule", "M2": "privileged rule"}[mode])


def paired_effects(means):
    result = []
    for fixed in (*GROUPS, *MODES):
        vary_training = fixed in MODES
        for a, b in combinations(GROUPS if vary_training else MODES, 2):
            left, right = ((a+"-"+fixed, b+"-"+fixed) if vary_training else (fixed+"-"+a, fixed+"-"+b))
            diffs = {key: means[right, key]-means[left, key] for key in SEEDS}
            result.append(dict(vary="training" if vary_training else "evaluation",
                               reference=left, comparison=right, **diffs, delta=mean(diffs.values()),
                               sd=pstdev(diffs.values())))
    return result


def training_log(name):
    steps = range(10_000, STEPS+1, 10_000)
    logs = [read(ROOT / name / f"step-{step:07d}.json") for step in steps]
    for row, step in zip(logs, steps, strict=True):
        if (row["trial"] != name or row["seed"] != SEEDS[name[-1]] or row["transition"] != step or
                row["updates"] != 1+(step-10_000)//4 or not np.isfinite(
                    [row["loss"], row["mean_q"], row["gradient_norm"]]).all()):
            raise ValueError(f"Invalid log at {name} / {step}")
    elapsed = sum(r["train_seconds"] for r in logs)
    return dict(trial=name, seed=SEEDS[name[-1]], seconds=elapsed, steps_per_second=STEPS/elapsed,
                updates=logs[-1]["updates"], max_rss_mib=max(r["rss_mib"] for r in logs),
                min_available_mib=min(r["available_mib"] for r in logs),
                min_commit_free_mib=min(r["commit_free_mib"] for r in logs),
                max_vram_mib=max(r.get("vram_used_mib", 0) for r in logs))


def reward_exposure(method, name):
    """Include food in the active episode. A negative reward always ends an episode."""
    folder = location(name) if method == "T0" else ROOT / name
    final = load_state(folder / "checkpoints" / "step-1000000.pt")
    positive = int(final["episode_return"])
    negative = timeouts = elapsed = episodes = 0
    train_seeds = load_protocol().seeds("training")
    for step in range(10_000, STEPS+1, 10_000):
        for episode in read(folder / f"step-{step:07d}.episodes"):
            elapsed += episode["steps"]
            episodes += 1
            if (episode["seed"] not in train_seeds or episode["transition"] != elapsed or
                    episode["episode"] != episodes):
                raise ValueError("Incorrect training episode order or split")
            positive += episode["food_eaten"]
            negative += episode["end_reason"] in ("wall_collision", "self_collision")
            timeouts += episode["end_reason"] == "no_food_limit"
    if elapsed + len(final["actions"]) != STEPS or final["completed_episodes"] != episodes:
        raise ValueError("Missing transitions")
    return dict(method=method, trial=name, completed=episodes, timeouts=timeouts, positive=positive,
                negative=negative, zero=STEPS-positive-negative)


def publish(p):
    p.stage("aggregation", detail="9 条件の照合・学習曲線と失敗分析")
    if read(ROOT / "evaluated.json")["episodes"] != FIXED_EPISODES:
        raise ValueError("Incomplete fixed data")
    PUBLIC.mkdir(exist_ok=True, parents=True)
    protocol = load_protocol()
    all_rows, dev, trials, cells, means = [], [], [], [], {}
    for method, names in GROUPS.items():
        for name in names:
            data = read(ROOT / "fixed" / name / "episodes.json")
            validate_rows(data, name, protocol.seeds("comparison"))
            all_rows.extend(data)
            for mode in MODES:
                trial = summarize_cell(name+"-"+mode, [r for r in data if r["evaluation"] == mode])
                trials.append(trial)
                means[method+"-"+mode, name[-1]] = trial["score_mean"]
            folder = location(name) if method == "T0" else ROOT / name
            for step in range(100_000, STEPS+1, 100_000):
                source = folder / f"development-{step}"
                episodes = read(source / "episodes.json")
                mode = DESIGN["training_masks"].get(method, "M0")
                if (read(source / "summary.json").get("mode", "M0") != mode or
                        [r["seed"] for r in episodes] != list(protocol.seeds("development"))):
                    raise ValueError(f"Wrong development split or policy in {source}")
                dev.append(dict(method=method, mode=mode, trial=name, step=step,
                                score=mean(r["food_eaten"] for r in episodes)))
        for mode in MODES:
            label = method+"-"+mode
            cells.append(summarize_cell(label, [r for r in all_rows if r["method"] == label]))
    write_table(ROOT / "comparison", all_rows)
    write_csv(PUBLIC / "rewards.csv", [reward_exposure(m, name) for m, names in GROUPS.items() for name in names])
    for title, data in (("comparison", cells), ("development", dev), ("trials", trials),
                        ("paired", paired_effects(means)), ("training", [training_log(n) for n in TRIALS])):
        write_csv(PUBLIC / f"{title}.csv", data)
    figures(dev, cells)
    p.wait("集計と作図完了", "動画素材・検証・Git 反映")


def figures(dev, cells):
    fig = Figure(figsize=(11.6, 4.8), layout="constrained")
    curve, scores = fig.subplots(1, 2)
    style(curve, "Development · matched masks")
    style(scores, "Fixed scores · 500 episodes per cell")
    x = np.arange(1, 11) / 10
    for i, (key, color) in enumerate(zip(GROUPS, COLORS)):
        data = np.array([r["score"] for r in dev if r["method"] == key]).reshape(5, 10)
        curve.fill_between(x, data.min(axis=0), data.max(axis=0), color=color, alpha=.11)
        curve.plot(x, data.mean(axis=0), "o-", color=color, ms=4, label=key+"-"+MODES[i])
        means = [r["score_mean"] for r in cells[i::3]]
        spread = [r["trial_sd"] for r in cells[i::3]]
        bars = scores.bar(np.arange(3)+(i-1)*.27, means, .25, color=color, yerr=spread,
                          label=MODES[i], capsize=3, error_kw={"ecolor": "#213c4d"})
        scores.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    curve.set(xlabel="Training transitions (millions)", ylabel="Mean food count", ylim=(0, None))
    scores.set(xticks=range(3), xticklabels=list(GROUPS), xlabel="Training mask", ylabel="Mean food count")
    scores.set_ylim(0, scores.get_ylim()[1]*1.12)
    for ax in (curve, scores):
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.15))
    fig.savefig(PUBLIC / "learning.png", dpi=150)
    fig = Figure(figsize=(11.6, 5.6), layout="constrained")
    endings, reach = fig.subplots(1, 2)
    labels = [r["method"] for r in cells]
    style(endings, "How episodes ended")
    style(reach, "Length reached")
    left = np.zeros(len(cells))
    for key, title, col in (("forced", "Trapped", COLORS[0]), ("avoidable", "Avoidable", COLORS[1]),
                            ("no_food", "Timeout", "#d5af3a"), ("clear_rate", "Clear", COLORS[2])):
        pct = [100*r[key] if key == "clear_rate" else r[key]/5 for r in cells]
        endings.barh(labels, pct, left=left, color=col, height=.68, label=title)
        left += pct
    endings.set(xlim=(0, 100), xlabel="Episodes (%)")
    endings.invert_yaxis()
    endings.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.12))
    levels = (30, 40, 50, 60)
    data = np.array([[100*r[f"reach_{k}"] for k in levels] for r in cells])
    reach.grid(False)
    reach.imshow(data, cmap="BuGn", vmin=0, vmax=100, aspect="auto")
    reach.set(yticks=range(len(cells)), yticklabels=labels, xticks=range(len(levels)), xticklabels=levels,
              xlabel="Body length")
    for (i, j), v in np.ndenumerate(data):
        reach.text(j, i, f"{v:.1f}%", va="center", ha="center", color="white" if v > 65 else "#143647")
    fig.savefig(PUBLIC / "failures.png", dpi=150)
