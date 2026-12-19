"""Phase 6.3. Frozen design, monitored reproduction and paired reward trials."""
import argparse
from importlib.resources import files
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from .cnn import CNNTrainer
from .comparison import write_table
from .phase3 import Agent, configure, load_state, read, save_model, verified_checkpoint
from .phase4 import SEEDS as OLD, config_for
from .phase62 import DESIGN as BASE, weights as prior_weights
from .phase63_probe import bank_id, load_banks, make_banks, measure, responses
from .progress import Progress
from .protocol import load_protocol
from .reward_ddqn import RewardTrainer
from .training import evaluate, memory, resources, write_json

ROOT = Path("outputs/phase6_3")
PUBLIC = Path("docs/phase6_3-results")
DESIGN = read(files("snake_learning_ai").joinpath("configs", "phase63.json"))
NEW = DESIGN["formal_seeds"]
SEEDS = dict(OLD, **NEW)
SHORT = DESIGN["diagnostic"]
FORMAL = DESIGN["formal"]
GROUPS = {method: [f"{method}-{k}" for k in NEW] for method in FORMAL}
TRIALS = list(SHORT) + [name for names in GROUPS.values() for name in names]
LIMIT = DESIGN["formal_steps"]
RESERVE = DESIGN["reserve_mib"]
RULE = DESIGN["monitor"]
EARLY = list(range(0, RULE["early_end"]+1, RULE["early_interval"]))
LATE = list(range(RULE["later_interval"], LIMIT+1, RULE["later_interval"]))


def budget(name):
    return DESIGN["diagnostic_steps"] if name in SHORT else LIMIT


def seed_for(name):
    return DESIGN["diagnostic_seed"] if name in SHORT else NEW[name[-1]]


def condition(name):
    return SHORT[name] if name in SHORT else (FORMAL[name[:2]], "relu")


def config(name):
    rule, activation = condition(name)
    cfg = config_for("C")
    if name not in SHORT or rule == "R2":
        cfg["reward_rule"] = BASE["rewards"][rule]
    if activation == "leaky":
        cfg["final_negative_slope"] = DESIGN["negative_slope"]
    return cfg


def trainer_for(name, device="cuda", seed=None):
    cfg = config(name)
    cls = RewardTrainer if "reward_rule" in cfg else CNNTrainer
    return cls("DDQN", seed_for(name) if seed is None else seed, cfg, device)


def weights(name, step=LIMIT):
    return ROOT / name / "models" / f"model-{step:07d}.pt"


def load_agent(name, device, step=LIMIT):
    agent = Agent(weights(name, step), device)
    if (agent.name, agent.seed, agent.config, agent.steps) != (name, seed_for(name), config(name), step):
        raise ValueError("Model identity mismatch")
    return agent


def manifest(bank):
    if set(OLD.values()) & set(NEW.values()) or len(set(NEW.values())) != 5:
        raise ValueError("Training seeds must be independent")
    return dict(design=DESIGN, previous=OLD, configs={n: config(n) for n in TRIALS},
                bank=bank_id(bank), protocol=load_protocol().settings, torch=str(torch.__version__),
                device=torch.cuda.get_device_name())


def check_memory(extra):
    return memory().get("commit_free_mib", float("inf")) >= RESERVE + extra


def pilot(p):
    p.stage("pilot", detail="開発観測固定・学習 seed と既存条件照合")
    make_banks(ROOT)
    bank = load_banks(ROOT, "cuda")
    plan = manifest(bank)
    if "3050" not in plan["device"]:
        raise ValueError("Expected RTX 3050")
    path = ROOT/"design.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Frozen design mismatch")
    write_json(path, plan)
    folder = ROOT/"pilot"
    folder.mkdir(exist_ok=True)
    stats = []
    for watch in (False, True):
        p.stage("pilot", method="DDQN / R2", detail="診断あり" if watch else "診断なし")
        trainer = trainer_for("S1-F", seed=9031)
        elapsed = 0.
        prev = None
        losses = []
        started = perf_counter()
        for step in range(0, 14001, 1000):
            if step == 11000:
                speed_start = perf_counter()
            _, metrics = trainer.advance(step)
            losses.extend(metrics)
            if watch:
                before = perf_counter()
                _, prev = measure(trainer, bank, max(0, step-1000), prev, metrics)
                torch.cuda.synchronize()
                elapsed += perf_counter()-before
        stats.append(dict(watch=watch, speed=4000/(perf_counter()-speed_start),
                          seconds=perf_counter()-started, probe_seconds=elapsed, **resources("cuda")))
        if not watch:
            trainer.save(folder/"plain.pt")
            reference = losses
        else:
            trainer.save(folder/"probed.pt")
            assert losses == reference
            plain, probed = (load_state(folder/f"{n}.pt") for n in ("plain", "probed"))
            for key in ("online", "target", "optimizer", "buffer", "torch_rng", "cuda_rng"):
                torch.testing.assert_close(plain.pop(key), probed.pop(key), rtol=0, atol=0)
            if plain != probed:
                raise ValueError("Diagnostic changed recovery metadata")
            restored = trainer_for("S1-F", seed=9031)
            restored.restore(folder/"probed.pt")
            assert restored.advance(14160) == trainer.advance(14160)
            torch.testing.assert_close(restored.online.state_dict(), trainer.online.state_dict(), rtol=0, atol=0)
            np.testing.assert_array_equal(restored.buffer.data, trainer.buffer.data)
        trainer.env.close()
        print(stats[-1], flush=True)
    write_json(folder/"result.json", stats)
    p.wait("診断の非干渉と復元を確認", "D0〜D3 と正式比較へ")


def compare_archive(name, trainer, bank):
    old = "Wide-D" if name == "D0" else "R2-D"
    with torch.random.fork_rng(devices=[]):
        prior = Agent(prior_weights(old, trainer.steps), trainer.device)
    before, old_q, _ = responses(prior.online, bank)
    now, q, _ = responses(trainer.online, bank)
    def delta(a, b):
        return float((a.detach()-b.detach()).abs().max())
    differences = dict(weights=max(delta(x, y) for x, y in zip(
        trainer.online.parameters(), prior.online.parameters(), strict=True)),
        activations=[delta(x, y) for x, y in zip(before, now, strict=True)], q=delta(old_q, q))
    print(name, trainer.steps, differences, flush=True)
    return differences


def develop(p, name, folder, step, offset, agent_loader=load_agent):
    path = folder/f"development-{step}"
    marker = path/"summary.json"
    p.update(evaluated=offset)
    if not marker.exists():
        p.stage("evaluation", detail=f"{name} / 開発 M0 / {step:,}")
        with torch.random.fork_rng(devices=[]):
            agent = agent_loader(name, "cuda", step)
        rows, replay = evaluate(agent, name, agent.protocol.seeds("development"), progress=p)
        write_table(path/"episodes", rows)
        replay.save(path/"replay.json")
        write_json(marker, dict(transition=step, episodes=len(rows),
                                score=float(np.mean([r["food_eaten"] for r in rows]))))
    if read(marker)["episodes"] != 50:
        raise ValueError("Incomplete development evaluation")
    p.update(evaluated=offset+50)


def run_trial(p, bank, name, index, offset, *, root=ROOT, trainer_factory=trainer_for,
              agent_loader=load_agent, signed=False):
    folder = root/name
    folder.mkdir(exist_ok=True)
    checkpoints = folder/"checkpoints"
    total = budget(name)
    session = trainer_factory(name)
    seed = session.seed
    cfg = session.config
    stages = EARLY if name in SHORT else EARLY+LATE
    generations = sorted(checkpoints.glob("step-*.json"))
    previous = None
    start = 0
    if generations:
        path = generations[-1].with_suffix(".pt")
        session.restore(path)
        if session.steps != read(generations[-1])["transition"]:
            raise ValueError("Checkpoint boundary mismatch")
        start = max(t for t in stages if t <= session.steps)
        saved_model = folder/"models"/f"model-{start:07d}.pt"
        previous = {k: v.to("cuda") for k, v in load_state(saved_model)["online"].items()}
        p.stage("training", checkpoint=str(path), detail=f"{name} 復元 / {session.steps:,}")
    version = "6.3.0" if name in SHORT else "6.3.1"
    completed = index if signed else max(0, index-len(SHORT))
    if signed:
        version = "6.4"
    method = "R0 · Leaky ReLU" if signed else " · ".join(condition(name))
    p.update(method=f"{version} / {method} DDQN", trial=name, seed=seed,
             done_trials=index, trial_steps=session.steps, trial_total=total, transitions=offset+session.steps,
             updates=session.updates, evaluated=completed*500)
    last = resources("cuda")
    progress = []
    # On resume include per-interval losses persisted since the previous diagnostic.
    for step in range(start+10_000, session.steps+1, 10_000):
        saved = read(folder/f"step-{step:07d}.json")
        progress.extend([[saved["loss"]]] * saved["batch_count"])
    def diagnose(step):
        nonlocal start, previous, progress
        p.stage("aggregation", detail=f"{version} / {name} / {step:,} 活性化・勾配診断")
        diag, previous = measure(session, bank, start, previous, progress,
                                 unit_path=folder/f"units-{step:07d}.npz", signed=signed)
        if name in ("D0", "D1") and step in (10000, 50000):
            diag["archive"] = compare_archive(name, session, bank)
        write_json(folder/f"probe-{step:07d}.json", diag)
        p.stage("saving", detail=f"{name} / {step:,} 診断モデル")
        save_model(folder/"models", name, step, seed, cfg, session.online)
        start, progress = step, []

    if not generations:
        diagnose(0)
    while True:
        step = session.steps
        if step in LATE and name not in SHORT:
            develop(p, name, folder, step, (completed*10+LATE.index(step))*50, agent_loader)
        if step == total:
            break
        if step % 10000 == 0:
            episodes, metrics = [], []
            elapsed = 0.
            minimum = float("inf")
        p.training(name, seed, completed_steps=offset, steps=step, budget=total, updates=session.updates,
                   detail=f"{version} / {name} / 診断済み {start:,} 手")
        end = step + (1000 if step < RULE["early_end"] else 10000)
        before = perf_counter()
        while session.steps < end:
            free = memory().get("commit_free_mib", float("inf"))
            minimum = min(minimum, free)
            if free < RESERVE+128:
                p.wait("コミット残量低下", "余裕を確保して検証済み保存位置から再開")
                session.env.close()
                return False
            done, losses = session.advance(session.steps+500, progress=p)
            episodes.extend(done)
            metrics.extend(losses)
            progress.extend(losses)
        elapsed += perf_counter()-before
        if end in stages:
            diagnose(end)
        if end % 10000 == 0:
            p.stage("saving", detail=f"{name} / {end:,} 遷移")
            snapshot = resources("cuda")
            log = dict(trial=name, seed=seed, transition=end, updates=session.updates,
                       completed_episodes=session.completed_episodes, train_seconds=elapsed,
                       steps_per_second=10000/elapsed, min_commit_free_mib=minimum,
                       batch_count=len(metrics), **dict(zip(("loss", "mean_q", "norm"),
                       np.mean(metrics, axis=0).tolist())), **snapshot)
            write_json(folder/f"step-{end:07d}.episodes", episodes)
            write_json(folder/f"step-{end:07d}.json", log)
            p.stage("saving", detail=f"{name} / {end:,} 完全保存")
            verified_checkpoint(session, checkpoints, log)
            p.update(checkpoint=str(checkpoints/f"step-{end:07d}.pt"))
            if end % 100000 == 0 or end == total:
                print(name, end, round(log["steps_per_second"]), flush=True)
            growth = max(0, snapshot.get("private_mib", 0)-last.get("private_mib", 0))
            if not check_memory(session.buffer.data.nbytes/2**20+growth):
                p.wait("コミット残量低下・保存済み", "余裕を確保して再開")
                session.env.close()
                return False
            last = snapshot
    session.env.close()
    write_json(folder/"finished.json", dict(steps=total, updates=session.updates, end=time()))
    p.update(done_trials=index+1)
    return True


def train(p, bank):
    marker = ROOT/"training.json"
    if not marker.exists():
        write_json(marker, dict(start=time()))
    offset = 0
    for index, name in enumerate(TRIALS):
        end = ROOT/name/"finished.json"
        if not end.exists():
            if not check_memory(1024):
                p.wait("コミット残量低下", "余裕を確保して再開")
                return
            if not run_trial(p, bank, name, index, offset):
                return
            torch.cuda.empty_cache()
        if read(end)["steps"] != budget(name) or not weights(name, budget(name)).is_file():
            raise ValueError("Incomplete trial")
        offset += budget(name)
    p.stage("trained", transitions=offset, done_trials=len(TRIALS), evaluated=5000)
    p.wait("全 14 試行と開発評価完了", "固定比較・検証へ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "verify", "report", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "6.3", resume=(ROOT/"status.json").exists(), total_trials=len(TRIALS),
                  total_transitions=sum(map(budget, TRIALS)), total_evaluations=8000) as p, configure("cuda", 1):
        if not check_memory(1536):
            p.wait("Windows コミット残量低下", "4 GiB と起動用 1.5 GiB を確保して再開")
            return
        if mode == "pilot":
            return pilot(p)
        bank = load_banks(ROOT, "cuda")
        if manifest(bank) != read(ROOT/"design.json") or len(read(ROOT/"pilot/result.json")) != 2:
            raise ValueError("Frozen design or pilot mismatch")
        if mode == "train":
            return train(p, bank)
        if any(read(ROOT/name/"finished.json")["steps"] != budget(name) for name in TRIALS):
            raise ValueError("Incomplete trials")
        if mode in ("compare", "verify"):
            from .phase63_eval import fixed
            fixed(p, mode == "verify")
        if mode == "report":
            from .phase63_report import publish
            publish(p, bank)
        if mode == "replay":
            from .phase63_media import publish
            publish(p)


if __name__ == "__main__":
    main()
