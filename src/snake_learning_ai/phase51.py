"""Phase 5.1 experiment coordinator. Keep archived training directories read-only."""
import argparse
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from .comparison import summarize, write_table
from .dqn import epsilon
from .policies import PolicySpec
from .hybrid import DESIGN, HybridAgent, HybridTrainer, hybrid_config
from .phase3 import configure, model_steps, pilot, read, save_model, verified_checkpoint
from .phase4 import SEEDS
from .progress import Progress
from .protocol import load_protocol
from .training import evaluate, memory, resources, write_json

ROOT = Path("outputs/phase5_1")
TRIALS = [f"{method}-{key}" for method in DESIGN["features"] for key in SEEDS]
STEPS = DESIGN["fixed_step"]


def experiment_status():
    return Progress(ROOT, "5.1", resume=(ROOT / "status.json").exists(),
                    total_transitions=STEPS * len(TRIALS), total_trials=len(TRIALS),
                    total_evaluations=6500)


def benchmark(p, device):
    for method in DESIGN["features"]:
        p.stage("pilot", detail=f"{method} / {device} / 復元と処理速度", method=f"{method} DDQN")
        pilot(ROOT / "pilot" / method, device, 1, hybrid_config(method), trainer_type=HybridTrainer)
    p.wait(f"{device} の測定完了", "測定値の照合と次工程の開始")


def weights(name, step=STEPS):
    return ROOT / name / "models" / f"model-{step:07d}.pt"


def development(p, name, step, device):
    folder = ROOT / name / f"development-{step}"
    p.stage("evaluation", detail=f"開発評価 {name} / {step:,} 遷移")
    with torch.random.fork_rng(devices=[]):
        agent = HybridAgent(weights(name, step), device)
    if (agent.steps, agent.name) != (step, name):
        raise ValueError("Development model mismatch")
    rows, replay = evaluate(agent, name, agent.protocol.seeds("development"), progress=p)
    write_table(folder / "episodes", rows)
    p.stage("replay", detail=f"{name} / 開発評価の代表リプレイ")
    replay.save(folder / "replay.json")
    spec = PolicySpec(name, f"O2 + {agent.config['features']} tail-aware O1 features", True)
    write_json(folder / "summary.json", dict(summarize(name, rows, spec=spec), transition=step))


def train_trial(p, index, name, device, *, root=ROOT, config_factory=hybrid_config,
                trainer_type=HybridTrainer, assess=development, record_extremes=False,
                commit_reserve_mib=0):
    """Shared million-step DDQN schedule for the five paired training seeds."""
    folder = root / name
    folder.mkdir(exist_ok=True)
    checkpoints = folder / "checkpoints"
    method = name.split("-")[0]
    config = config_factory(method)
    seed = SEEDS[name[-1]]
    trainer = trainer_type("DDQN", seed, config, device)
    generations = sorted(checkpoints.glob("step-*.json"))
    if generations:
        last = generations[-1]
        trainer.restore(last.with_suffix(".pt"))
        if trainer.steps != read(last)["transition"] or trainer.steps > STEPS:
            raise ValueError("Invalid recovery boundary")
        p.stage("training", checkpoint=str(last.with_suffix(".pt")), detail=f"{name} / {trainer.steps:,} 遷移から再開")
    previous = resources(device)
    interval = config["development_interval"]
    dev_size = len(trainer.protocol.seeds("development"))
    models = model_steps()
    while True:
        step = trainer.steps
        p.update(trial=name, seed=seed, done_trials=index, trial_steps=step, trial_total=STEPS,
                 method=f"{method} DDQN / {device}", updates=trainer.updates, transitions=index * STEPS + step)
        if step in models:
            p.stage("saving", detail=f"{name} / モデル単体")
            save_model(folder / "models", name, step, seed, config, trainer.online)
        if step and step % interval == 0:
            summary = folder / f"development-{step}" / "summary.json"
            if not summary.exists():
                p.update(evaluated=((index * STEPS + step) // interval - 1) * dev_size)
                assess(p, name, step, device)
            if read(summary)["episodes"] != dev_size:
                raise ValueError("Incomplete development evaluation")
        p.update(evaluated=((index * STEPS + step) // interval) * dev_size)
        if step == config["steps"]:
            break
        p.training(name, seed, completed_steps=index * STEPS, steps=step, budget=STEPS, updates=trainer.updates)
        start = perf_counter()
        boundary = step + config["checkpoint_interval"]
        if commit_reserve_mib:
            episodes, metrics = [], []
            minimum = float("inf")
            while trainer.steps < boundary:
                free = memory().get("commit_free_mib")
                if free is not None:
                    minimum = min(minimum, free)
                    if free < commit_reserve_mib + 128:
                        # Only the last committed boundary is visible on resume.
                        p.wait("Windows コミット残量低下", "余裕を確保して直近の検証済み保存位置から再開")
                        trainer.env.close()
                        return False
                finished, losses = trainer.advance(min(boundary, trainer.steps + 500), progress=p)
                episodes.extend(finished)
                metrics.extend(losses)
        else:
            episodes, metrics = trainer.advance(boundary, progress=p)
        elapsed = perf_counter() - start
        p.stage("saving", detail=f"{name} / {trainer.steps:,} 遷移")
        loss, q, norm = np.mean(metrics, axis=0).tolist()
        snapshot = resources(device)
        log = dict(trial=name, transition=trainer.steps, updates=trainer.updates, seed=seed,
                   completed_episodes=trainer.completed_episodes, train_seconds=elapsed,
                   steps_per_second=(trainer.steps - step) / elapsed, loss=loss, mean_q=q,
                   gradient_norm=norm, epsilon=epsilon(trainer.steps, config), **snapshot)
        if commit_reserve_mib and "commit_free_mib" in snapshot:
            log["min_commit_free_mib"] = min(minimum, snapshot["commit_free_mib"])
        if record_extremes:
            values = np.asarray(metrics)
            log.update(max_loss=float(values[:, 0].max()), max_abs_mean_q=float(abs(values[:, 1]).max()),
                       max_norm=float(values[:, 2].max()),
                       clipped=int((values[:, 2] > config["max_grad_norm"]).sum()))
        prefix = folder / f"step-{trainer.steps:07d}"
        write_json(prefix.with_suffix(".episodes"), episodes)
        write_json(prefix.with_suffix(".json"), log)
        verified_checkpoint(trainer, checkpoints, log)
        p.update(checkpoint=str(checkpoints / prefix.with_suffix(".pt").name))
        if trainer.steps % interval == 0:
            print(name, trainer.steps, round(log["steps_per_second"]), flush=True)
        growth = max(0, snapshot.get("private_mib", 0) - previous.get("private_mib", 0))
        required = commit_reserve_mib + trainer.buffer.data.nbytes / 2**20 + growth
        if snapshot.get("commit_free_mib", float("inf")) < required:
            p.wait("Windows コミット残量低下・保存済み", "空き容量を確保して train を再実行")
            trainer.env.close()
            return False
        previous = snapshot
    trainer.env.close()
    write_json(folder / "finished.json", dict(steps=trainer.steps, updates=trainer.updates, end=time()))
    p.update(done_trials=index + 1)
    return True


def manifest(device):
    return dict(design=DESIGN, device=device, torch=str(torch.__version__),
                protocol=load_protocol().settings, configs={m: hybrid_config(m) for m in DESIGN["features"]})


def train(p, device):
    marker = ROOT / "training.json"
    expected = manifest(device)
    if marker.exists():
        if read(marker)["settings"] != expected:
            raise ValueError("Training configuration changed")
    else:
        for method in DESIGN["features"]:
            result = read(ROOT / "pilot" / method / f"pilot-{device}-1.json")
            if result["updates"] != 500 or "max_weight_difference" not in result:
                raise ValueError("Pilot verification required")
        write_json(marker, dict(settings=expected, start=time()))
    for i, name in enumerate(TRIALS):
        finished = ROOT / name / "finished.json"
        if finished.exists():
            if read(finished)["steps"] != STEPS or not weights(name).exists():
                raise ValueError(f"Incomplete {name}")
            continue
        if not train_trial(p, i, name, device):
            return
        if device == "cuda":
            torch.cuda.empty_cache()
    p.stage("trained", done_trials=len(TRIALS), transitions=STEPS * len(TRIALS), detail="固定評価前")
    p.wait("全 10 試行の学習と開発評価が完了", "固定比較を開始")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "report", "replay", "verify"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    with experiment_status() as p, configure(args.device, 1):
        if args.mode == "pilot":
            benchmark(p, args.device)
        elif args.mode == "train":
            train(p, args.device)
        elif args.mode == "compare":
            from .phase51_analysis import fixed
            fixed(p, args.device)
        elif args.mode == "verify":
            from .phase51_analysis import verify
            verify(p, args.device)
        elif args.mode == "report":
            from .phase51_analysis import publish
            publish(p)
        elif args.mode == "replay":
            from .phase51_media import publish
            publish(p, args.device)


if __name__ == "__main__":
    main()
