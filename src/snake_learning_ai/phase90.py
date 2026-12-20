"""Read-only Phase 4.2 sources. Continue the same DDQN identity to an external stop."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from typing import Callable
from pathlib import Path
import shutil
from time import perf_counter, time

import numpy as np
import torch

from . import phase42 as old
from .cnn import CNNTrainer
from .dqn import epsilon
from .phase3 import Agent, configure, load_state, read, save_model, verified_checkpoint
from .phase4 import SEEDS, config_for
from .phase63 import ROOT as PROBES, develop
from .phase63_probe import bank_id, load_banks, measure
from .progress import Progress
from .protocol import load_protocol
from .training import memory, resources, write_json

ROOT = Path("outputs/phase9_0")
PUBLIC = Path("docs/phase9_0-results")
START, END = 2_000_000, 4_000_000
EXTRA = END - START
INTERVAL, PERIOD = 10_000, 100_000
NAMES = old.NAMES
TOTAL = EXTRA*len(NAMES)
FIXED = (1000000, START, 3000000, END)
RESERVE = 4096


def weights(name, step):
    if step <= START:
        return old.weights(name, step)
    return ROOT/name/"models"/f"model-{step}.pt"


def source(name):
    return old.ROOT/name/"checkpoints"/f"step-{START}.pt"


def agent(name, device, step):
    result = Agent(weights(name, step), device)
    if ((result.name, result.seed, result.steps, result.config) !=
            (name, SEEDS[name[-1]], step, config_for("C"))):
        raise ValueError(f"Invalid Wide model {name}/{step}")
    return result


def validate_count(step, updates):
    if not START <= step <= END or updates != 497501+(step-START)//4:
        raise ValueError(f"Invalid continuation counters {step}/{updates}")


def same_state(left, right):
    for key in ("heads", "risk"):
        if key in left:
            for k, v in left[key].items():
                other = right[key][k]
                if torch.is_tensor(v):
                    torch.testing.assert_close(v, other, rtol=0, atol=0)
                elif v != other:
                    raise ValueError("Different pending labels")
    for key in ("online", "target", "buffer", "torch_rng", "cuda_rng"):
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    torch.testing.assert_close(left["optimizer"]["state"], right["optimizer"]["state"], rtol=0, atol=0)
    if (left.keys() != right.keys() or left["optimizer"]["param_groups"] != right["optimizer"]["param_groups"]
            or any(left[k] != right[k] for k in left if k not in
                   ("online", "target", "buffer", "torch_rng", "cuda_rng", "optimizer", "heads", "risk"))):
        raise ValueError("Different environment, RNG, Adam or continuation state")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def recovered(name, path, step, run=None):
    run = run or DEFAULT
    trainer = run.trainer_type("DDQN", SEEDS[name[-1]], config_for("C"), "cuda")
    try:
        trainer.restore(path)
        run.validate(trainer.steps, trainer.updates)
        adam = trainer.optimizer.state
        if (step != trainer.steps or epsilon(step, trainer.config) != 0.05
                or any(param not in adam or adam[param]["step"].item() != trainer.updates
                       for param in trainer.online.parameters())
                or sum(v.numel() for v in trainer.online.parameters()) != 244355
                or not isinstance(trainer.online[-2], torch.nn.ReLU)):
            raise ValueError(f"Invalid restored state {name}/{step}")
        if trainer.actions:
            buf = trainer.buffer
            idx = np.arange(step-len(trainer.actions), step) % len(buf.data)
            np.testing.assert_array_equal(buf.data[idx, 202], trainer.actions)
            if (buf.data[idx, 203].astype(int)-1).sum() != trainer.episode_return:
                raise ValueError("Active episode reward mismatch")
            _, obs, *_ = buf.tensors(torch.from_numpy(buf.data[idx[-1:]]))
            np.testing.assert_array_equal(obs[0].numpy(), trainer.obs)
        yield trainer
    finally:
        trainer.env.close()


def plan(bank):
    manifest = read(old.ROOT/"manifest.json")
    if (manifest["config"] != config_for("C") or manifest["device"] != "cuda" or manifest["end"] != START
            or manifest["protocol"] != load_protocol().settings or manifest["torch"] != str(torch.__version__)
            or "3050" not in torch.cuda.get_device_name() or read(PROBES/"design.json")["bank"] != bank_id(bank)):
        raise ValueError("Unexpected hardware, configuration, protocol or diagnostic observations")
    return dict(base="2d758d900b25cad9a5d3843bbe3308551029a514", start=START, until=END, seeds=SEEDS,
                config=config_for("C"), protocol=manifest["protocol"], bank=bank_id(bank), fixed=list(FIXED),
                sources={n: fingerprint(source(n)) for n in NAMES},
                device=torch.cuda.get_device_name(), torch=str(torch.__version__))


def diagnose(trainer, bank, start, previous, losses):
    stats, _ = measure(trainer, bank, start, previous, losses)
    stats["q_mean"] = stats["layers"][-1]["pre"][1]
    stats["norm"] = float(np.mean([r[2] for r in losses]))
    stats["weight_change"] = float(np.linalg.norm([layer["weight_delta"] for layer in stats["layers"]]))
    return stats


@dataclass(frozen=True)
class Extension:
    root: Path
    start: int
    end: int
    source: Callable
    weights: Callable
    agent: Callable
    plan: Callable
    margin: int = 384
    trainer_type: type = CNNTrainer
    metrics: tuple = ("loss", "mean_q", "norm")

    @property
    def extra(self):
        return self.end-self.start

    def validate(self, step, updates):
        if not self.start <= step <= self.end or updates != 1+(step-10000)//4:
            raise ValueError(f"Invalid continuation counters {step}/{updates}")


DEFAULT = Extension(ROOT, START, END, source, weights, agent, plan)


def pilot(p, bank, run=DEFAULT):
    folder = run.root/"pilot"
    folder.mkdir(exist_ok=True)
    p.stage("pilot", method="Wide DDQN / CUDA", detail="元の設定・モデル・完全保存の照合")
    design = run.plan(bank)
    checks = {}
    for name in NAMES:
        p.update(trial=name, seed=SEEDS[name[-1]])
        with recovered(name, run.source(name), run.start, run) as t:
            path = folder/"roundtrip.pt"
            t.save(path)
            same_state(load_state(run.source(name)), load_state(path))
            with torch.random.fork_rng(devices=[]):
                model = run.agent(name, "cpu", run.start)
            torch.testing.assert_close(model.online.state_dict(), t.online.state_dict(),
                                       check_device=False, rtol=0, atol=0)
            torch.testing.assert_close(t.online.state_dict(), t.target.state_dict(), rtol=0, atol=0)
            checks[name] = dict(steps=t.steps, updates=t.updates, episode_seed=t.episode_seed,
                                actions=len(t.actions), completed=t.completed_episodes,
                                model=fingerprint(run.weights(name, run.start)))
            print(name, checks[name], flush=True)
            del model
        del t
    write_json(folder/"recovery.json", checks)
    name = NAMES[0]
    p.stage("pilot", trial=name, seed=SEEDS["A"], detail="復元後の速度・診断非干渉・メモリ検証")
    samples = []
    for diagnostic in (False, True):
        with recovered(name, run.source(name), run.start, run) as t:
            t.advance(run.start+500)
            previous = {k: x.clone() for k, x in t.online.state_dict().items()}
            begin = perf_counter()
            for j in range(8):
                if memory()["commit_free_mib"] < RESERVE+run.margin:
                    p.wait("パイロット中の空き低下", "メモリ解放後に pilot を再開")
                    return
                episodes, metrics = t.advance(t.steps+500)
                if diagnostic and j == 3:
                    write_json(folder/"probe.json", diagnose(t, bank, run.start+500, previous, metrics))
                samples.append(resources("cuda"))
            elapsed = perf_counter()-begin
            dest = folder/f"pilot-{int(diagnostic)}.pt"
            t.save(dest)
            if not diagnostic:
                speed = 4000/elapsed
            else:
                same_state(load_state(dest), load_state(folder/"pilot-0.pt"))
                speed = min(speed, 4000/elapsed)
        del t
    result = dict(speed=speed, train_estimate_s=run.extra*len(NAMES)/speed,
                  disk_gib=shutil.disk_usage(run.root).free/2**30,
                  min_commit_mib=min(r["commit_free_mib"] for r in samples),
                  **{k: max(r[k] for r in samples) for k in ("rss_mib", "vram_used_mib", "peak_reserved_mib")})
    write_json(run.root/"design.json", design)
    write_json(folder/"resources.json", samples)
    write_json(run.root/"pilot.json", result)
    print(result, flush=True)
    p.wait("全5試行の完全復元・パイロット検証済み", f"追加{run.extra*len(NAMES):,}遷移へ")


class AddedProgress:
    """Absolute trainer counter, incremental budget for the Phase 9.0 dashboard."""

    def __init__(self, p, index, t, run=DEFAULT):
        self.start = run.start
        self.p = p
        p.training(NAMES[index], t.seed, completed_steps=index*run.extra, steps=t.steps-run.start,
                   budget=run.extra, updates=t.updates, method=f"Wide DDQN · 累計 {t.steps:,}",
                   done_trials=index, unit="追加遷移", cumulative=t.steps)

    def tick(self, steps, updates):
        self.p.tick(steps-self.start, updates)
        self.p.update(cumulative=steps, method=f"Wide DDQN · 累計 {steps:,}")


def save_block(t, folder, episodes, metrics, seconds, minimum, p, run=DEFAULT):
    run.validate(t.steps, t.updates)
    p.stage("saving", detail=f"追加 {t.steps-run.start:,} / 累計 {t.steps:,} · 完全保存")
    log = dict(trial=folder.name, seed=t.seed, transition=t.steps, updates=t.updates,
               completed_episodes=t.completed_episodes, train_seconds=seconds,
               steps_per_second=4*len(metrics)/seconds, min_commit_free_mib=minimum,
               batch_count=len(metrics), **dict(zip(run.metrics, np.mean(metrics, axis=0).tolist())),
               disk_free_gib=shutil.disk_usage(folder).free/2**30, **resources("cuda"))
    write_json(folder/f"step-{t.steps}.episodes", episodes)
    write_json(folder/f"step-{t.steps}.json", log)
    verified_checkpoint(t, folder/"checkpoints", log)
    p.update(checkpoint=str(folder/"checkpoints"/f"step-{t.steps}.pt"))


def train_trial(p, bank, index, name, run=DEFAULT):
    folder = run.root/name
    folder.mkdir(exist_ok=True)
    saves = sorted((folder/"checkpoints").glob("step-*.json"))
    path = saves[-1].with_suffix(".pt") if saves else run.source(name)
    begin = read(saves[-1])["transition"] if saves else run.start
    p.stage("saving", trial=name, seed=SEEDS[name[-1]], detail=f"{name} 累計 {begin:,} から復元",
            checkpoint=str(path), trial_steps=begin-run.start, trial_total=run.extra,
            transitions=index*run.extra+begin-run.start, done_trials=index)
    with recovered(name, path, begin, run) as t:
        while True:
            if memory()["commit_free_mib"] < RESERVE+run.margin:
                p.wait("コミット残量低下・保存済み", "空き確保後に train で再開")
                return False
            if t.steps > run.start and t.steps % PERIOD == 0:
                offset = (index*(run.extra//PERIOD)+(t.steps-run.start)//PERIOD-1)*50
                with torch.random.fork_rng(devices=[0]):
                    develop(p, name, folder, t.steps, offset, run.agent)
            if t.steps == run.end:
                break
            if memory()["commit_free_mib"] < RESERVE+run.margin:
                p.wait("コミット残量低下・保存済み", "空き確保後に train で再開")
                return False
            counter = AddedProgress(p, index, t, run)
            previous = t.steps//INTERVAL*INTERVAL
            end = previous+INTERVAL
            episodes, metrics = [], []
            elapsed, minimum = 0., float("inf")
            if t.steps > previous:
                log = read(folder/f"step-{t.steps}.json")
                episodes = read(folder/f"step-{t.steps}.episodes")
                metrics = [tuple(log[k] for k in run.metrics)]*log["batch_count"]
                elapsed, minimum = log["train_seconds"], log["min_commit_free_mib"]
            while t.steps < end:
                before = perf_counter()
                rows, batch = t.advance(min(t.steps+500, end), progress=counter)
                elapsed += perf_counter()-before
                episodes.extend(rows)
                metrics.extend(batch)
                if len(run.metrics) > 3 and batch:
                    avg = np.mean(metrics, axis=0)
                    p.update(detail=f"TD {avg[0]:.5f} · BCE10 {avg[3]:.4f} · BCE50 {avg[4]:.4f}",
                             ddqn_loss=avg[0], bce10=avg[3], bce50=avg[4])
                free = memory()["commit_free_mib"]
                minimum = min(minimum, free)
                if free < RESERVE+run.margin and t.steps < end:
                    save_block(t, folder, episodes, metrics, elapsed, minimum, p, run)
                    p.wait("コミット残量低下・途中保存済み", "空き確保後に train で再開")
                    return False
            if len(metrics) != INTERVAL//4:
                raise ValueError("Missing update metrics")
            if end % PERIOD == 0:
                p.stage("aggregation", detail=f"{name} / {end:,} · Q値・活性化・勾配診断")
                old_weights = load_state(run.weights(name, end-PERIOD))["online"]
                previous_weights = {k: v.to("cuda") for k, v in old_weights.items()}
                history = [read(folder/f"step-{j}.json") for j in range(end-PERIOD+INTERVAL, end, INTERVAL)]
                stats = diagnose(t, bank, end-PERIOD, previous_weights,
                                 [(r["loss"], r["mean_q"], r["norm"]) for r in history]+[np.mean(metrics, axis=0)[:3]])
                write_json(folder/f"probe-{end}.json", stats)
                save_model(folder/"models", name, end, t.seed, t.config, t.online,
                           extra=t.model_extra() if hasattr(t, "model_extra") else None)
                print(name, end, t.updates, round(INTERVAL/elapsed), flush=True)
            save_block(t, folder, episodes, metrics, elapsed, minimum, p, run)
        write_json(folder/"finished.json", dict(steps=t.steps, updates=t.updates, end=time()))
        p.update(done_trials=index+1)
    return True


def train(p, bank, run=DEFAULT):
    marker = run.root/"training.json"
    if not marker.exists():
        write_json(marker, dict(start=time()))
    for i, name in enumerate(NAMES):
        completed = run.root/name/"finished.json"
        if not completed.exists():
            if memory()["commit_free_mib"] < RESERVE+run.margin+512:
                p.wait("次の試行の起動余裕を確保中", "メモリ解放後に train で再開")
                return
            if not train_trial(p, bank, i, name, run):
                return
            torch.cuda.empty_cache()
        if read(completed)["steps"] != run.end:
            raise ValueError("Unexpected stopping point")
        run.validate(run.end, read(completed)["updates"])
    p.stage("trained", transitions=run.extra*len(NAMES), done_trials=len(NAMES),
            evaluated=len(NAMES)*(run.extra//PERIOD)*50)
    p.wait("追加学習と開発評価完了", "復元再計算・固定評価・検証へ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "restore", "compare", "verify", "report", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "9.0", resume=(ROOT/"status.json").exists(), total_trials=5,
                  total_transitions=TOTAL, total_evaluations=11000) as p, configure("cuda", 1):
        if memory()["commit_free_mib"] < RESERVE+1536:
            p.wait("コミット残量低下", "4 GiB と起動余裕を確保して再開")
            return
        bank = load_banks(PROBES, "cuda")
        if mode == "pilot":
            return pilot(p, bank)
        if plan(bank) != read(ROOT/"design.json") or not read(ROOT/"pilot.json")["speed"]:
            raise ValueError("Design or source mismatch")
        if mode == "train":
            return train(p, bank)
        if any(read(ROOT/name/"finished.json")["steps"] != END for name in NAMES):
            raise ValueError("Missing completed trial")
        if mode in ("restore", "compare", "verify"):
            from .phase90_eval import run
            return run(p, mode)
        if read(ROOT/"verified.json")["episodes"] != 4000 or len(read(ROOT/"restored.json")) != 5:
            raise ValueError("Unverified results")
        if mode == "report":
            from .phase90_report import publish
        else:
            from .phase90_media import publish
        publish(p)


if __name__ == "__main__":
    main()
