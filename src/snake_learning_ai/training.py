"""Pilot, sequential training, periodic development evaluation and fixed comparison."""

import argparse
import ctypes
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, time

import numpy as np
import psutil


def memory():
    process = psutil.Process().memory_info()
    result = {"rss_mib": process.rss / 2**20, "available_mib": psutil.virtual_memory().available / 2**20}
    if sys.platform == "win32":
        class PerformanceInfo(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("pages", ctypes.c_size_t * 10),
                        ("counts", ctypes.c_ulong * 3)]

        info = PerformanceInfo()
        if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError()
        committed, limit = info.pages[:2]
        page_mib = info.pages[9] / 2**20
        result.update(commit_mib=committed * page_mib, commit_free_mib=(limit - committed) * page_mib,
                      private_mib=process.private / 2**20)
    return result


STARTUP = memory()

import torch

from .comparison import representative_episode, summarize, write_table
from .dqn import Trainer, epsilon, settings
from .evaluation import EpisodeResult
from .policies import PolicySpec
from .replay import Replay


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def resources(device):
    result = memory()
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        result.update(vram_used_mib=(total - free) / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    return result


@torch.inference_mode()
def evaluate(trainer, name, seeds, *, progress=None):
    rows = []
    recordings = {}
    with trainer.wrapper(trainer.protocol.make_env()) as env:
        for seed in seeds:
            start = perf_counter()
            obs, _ = env.reset(seed=seed)
            policy_time = 0.0
            env_time = perf_counter() - start
            rewards = 0.0
            actions = []
            while True:
                before = perf_counter()
                action = trainer.greedy(obs)
                selected = perf_counter()
                obs, reward, terminated, truncated, info = env.step(action)
                after = perf_counter()
                actions.append(action)
                rewards += reward
                policy_time += selected - before
                env_time += after - selected
                if terminated or truncated:
                    break
            episode = EpisodeResult.from_info(info, terminated=terminated, duration_seconds=after - start)
            rows.append(dict(asdict(episode), policy=name, policy_seed=trainer.seed,
                             reward_total=rewards, policy_seconds=policy_time, env_seconds=env_time,
                             steps_per_food=episode.steps / episode.food_eaten if episode.food_eaten else None))
            recordings[seed] = actions
            if progress is not None:
                progress.evaluation(episode.food_eaten)
    selected = representative_episode(rows)["seed"]
    replay = Replay(selected, trainer.protocol.config, tuple(recordings[selected]))
    return rows, replay


def trial_summary(name, rows):
    return summarize(name, rows, spec=PolicySpec(name, "O1 (tail-aware danger flags)", True))


def pilot(root, device):
    config = settings()
    root.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA build and GPU are needed for this pilot")
    before = resources(device)
    trainer = Trainer("DDQN", 9001, config, device)
    trainer.advance(10_500)
    warm = resources(device)
    start = perf_counter()
    _, metrics = trainer.advance(15_500)
    elapsed = perf_counter() - start
    path = root / f"pilot-{device}.pt"
    trainer.save(path)
    evaluated, _ = evaluate(trainer, "pilot", trainer.protocol.seeds("development")[:2])
    expected_episodes, expected_updates = trainer.advance(15_756)
    restored = Trainer("DDQN", 9001, config, device)
    restored.restore(path)
    episodes, updates = restored.advance(15_756)
    if (episodes != expected_episodes or not np.allclose(updates, expected_updates, rtol=1e-5, atol=1e-6)
            or not np.array_equal(trainer.buffer.data, restored.buffer.data)
            or trainer.steps != restored.steps or trainer.updates != restored.updates):
        raise RuntimeError("Pilot recovery diverged")
    for param, other in zip(trainer.online.parameters(), restored.online.parameters(), strict=True):
        torch.testing.assert_close(param, other)
    result = dict(device=device, torch=str(torch.__version__), startup=STARTUP, imported=before,
                  warmed=warm, after_restore=resources(device), steps_per_second=5000 / elapsed,
                  elapsed=elapsed, updates=len(metrics), max_abs_loss_q_norm=np.abs(metrics).max(axis=0).tolist(),
                  evaluation_seeds=[row["seed"] for row in evaluated], recovery_steps=256)
    write_json(root / f"pilot-{device}.json", result)
    print(json.dumps(result), flush=True)


def assessment(trainer, name, folder, split):
    step = trainer.steps
    if split == "comparison" and step != trainer.config["steps"]:
        raise ValueError("Fixed comparison requires the final checkpoint")
    if split not in ("development", "comparison"):
        raise ValueError(split)
    output = folder / f"{split}-{step}"
    marker = output / "summary.json"
    if marker.exists():
        return
    start = perf_counter()
    rows, replay = evaluate(trainer, name, trainer.protocol.seeds(split))
    write_table(output / "episodes", rows)
    replay.save(output / "replay.json")
    summary = trial_summary(name, rows)
    summary.update(transition=step, replay_seed=replay.seed, evaluation_seconds=perf_counter() - start,
                   finished_at=time())
    write_json(marker, summary)
    print(name, step, split, "mean score", summary["score_mean"], flush=True)


def run_trial(root, algorithm, label, device):
    config = settings()
    name = f"{algorithm}-{label}"
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(algorithm, config["seeds"][label], config, device)
    # A completed log marks the atomic commit of its checkpoint and episode records.
    checkpoints = sorted(folder.glob("step-*.json"))
    if checkpoints:
        trainer.restore(checkpoints[-1].with_suffix(".pt"))
        print(name, "restored", trainer.steps, flush=True)
    interval = config["checkpoint_interval"]
    previous = resources(device)
    while True:
        if trainer.steps and trainer.steps % config["development_interval"] == 0:
            assessment(trainer, name, folder, "development")
        if trainer.steps == config["steps"]:
            break
        begin = trainer.steps
        started = perf_counter()
        episodes, metrics = trainer.advance(min(config["steps"], begin + interval))
        elapsed = perf_counter() - started
        step = trainer.steps
        loss, q, grad = np.mean(metrics, axis=0).tolist()
        snapshot = resources(device)
        prefix = folder / f"step-{step:07d}"
        write_json(prefix.with_suffix(".episodes"), episodes)
        trainer.save(prefix.with_suffix(".pt"))
        log = dict(trial=name, transition=step, seed=trainer.seed, updates=trainer.updates,
                   completed_episodes=trainer.completed_episodes, epsilon=epsilon(step, config),
                   loss=loss, mean_q=q, gradient_norm=grad, train_seconds=elapsed,
                   steps_per_second=(step - begin) / elapsed, **snapshot)
        log["block_seconds"] = perf_counter() - started
        log["finished_at"] = time()
        write_json(prefix.with_suffix(".json"), log)
        print(name, step, f'{log["steps_per_second"]:.0f} steps/s, loss={loss:.5f}', flush=True)
        # Cover a checkpoint copy and the observed private memory growth of one block.
        growth = max(0, snapshot.get("private_mib", 0) - previous.get("private_mib", 0))
        previous = snapshot
        if snapshot.get("commit_free_mib", float("inf")) < trainer.buffer.data.nbytes / 2**20 + growth:
            raise MemoryError("Low system commit headroom. Saved through step " + str(step))
    assessment(trainer, name, folder, "comparison")
    trainer.env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "train"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase2"))
    args = parser.parse_args()
    config = settings()
    torch.set_num_threads(config["torch_threads"])
    torch.set_num_interop_threads(1)
    if args.mode == "pilot":
        pilot(args.root / "pilot", args.device)
        return
    args.root.mkdir(parents=True, exist_ok=True)
    manifest = args.root / "training.json"
    if not manifest.exists():
        write_json(manifest, dict(config=config, device=args.device, torch=str(torch.__version__), started_at=time(),
                                  startup=STARTUP, imported=resources(args.device)))
    else:
        original = json.loads(manifest.read_text(encoding="utf-8"))
        if (original["config"], original["device"], original["torch"]) != (config, args.device, str(torch.__version__)):
            raise ValueError("Use a separate output directory for a different configuration")
    for label in config["seeds"]:
        for algorithm in ("DQN", "DDQN"):
            run_trial(args.root, algorithm, label, args.device)


if __name__ == "__main__":
    main()
