"""Long horizon final activation comparison. All archived inputs are read only."""
import argparse
from importlib.resources import files
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from . import phase63 as prev
from .cnn import CNNTrainer, cnn_network
from .phase3 import Agent, configure, load_state, read
from .phase52_analysis import run_matrix, validate_rows
from .phase62 import ROOT as R62
from .phase62_analysis import analyze
from .phase63 import LIMIT, LATE, RULE, SEEDS, check_memory, run_trial
from .phase63_probe import bank_id, load_banks, measure
from .progress import Progress
from .protocol import load_protocol
from .reward_ddqn import RewardTrainer
from .training import resources, write_json

ROOT = Path("outputs/phase6_4")
PUBLIC = Path("docs/phase6_4-results")
DESIGN = read(files("snake_learning_ai").joinpath("configs", "phase64.json"))
TRIALS = [f"A1-{key}" for key in SEEDS]
ARCHIVE = {k: f"Wide-{k}" if k in prev.OLD else f"S0-{k}" for k in SEEDS}


def baseline(name):
    return prev.config_for("C") if name[-1] in prev.OLD else prev.config(ARCHIVE[name[-1]])


def config(name):
    return {**baseline(name), **DESIGN["A1"]}


def trainer_for(name, device="cuda", seed=None):
    cls = CNNTrainer if name[-1] in prev.OLD else RewardTrainer
    return cls("DDQN", SEEDS[name[-1]] if seed is None else seed, config(name), device)


def weights(name, step=LIMIT):
    if name in TRIALS:
        return ROOT/name/"models"/f"model-{step:07d}.pt"
    return (prev.prior_weights if name.startswith("Wide-") else prev.weights)(name, step)


def load_agent(name, device, step=LIMIT):
    agent = Agent(weights(name, step), device)
    cfg = config(name) if name in TRIALS else baseline(name)
    if (agent.name, agent.seed, agent.steps, agent.config) != (name, SEEDS[name[-1]], step, cfg):
        raise ValueError(f"Unexpected model {name}/{step}")
    return agent


def archive_rows(name):
    root = R62 if name.startswith("Wide-") else prev.ROOT
    return read(root/"fixed"/name/"episodes.json")


def development(name, step):
    return read(weights(name, step).parents[1]/f"development-{step}"/"episodes.json")


def match_initial(name, online):
    key = name[-1]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEEDS[key])
        expected = cnn_network(baseline(name)).state_dict()
    torch.testing.assert_close(online, expected, rtol=0, atol=0, check_device=False)
    ref = "D0" if key == "D" else ARCHIVE[key]
    if ref == "D0" or key in prev.NEW:
        stored = load_state(prev.weights(ref, 0))["online"]
        torch.testing.assert_close(online, stored, rtol=0, atol=0, check_device=False)
        return ref
    return "seed reconstruction"


def manifest(bank):
    protocol = load_protocol()
    old = read(prev.ROOT/"design.json")
    if (old["bank"] != bank_id(bank) or bank.shape != (1000, 7, 20, 20) or
            old["protocol"] != protocol.settings or old["design"]["monitor"] != RULE or
            read(R62/"training.json")["settings"]["protocol"] != protocol.settings or
            DESIGN["seeds"] != SEEDS or DESIGN["steps"] != LIMIT):
        raise ValueError("Archived design mismatch")
    return dict(design=DESIGN, monitor=RULE, configs={n: config(n) for n in TRIALS},
                bank=old["bank"], protocol=protocol.settings, torch=str(torch.__version__),
                device=torch.cuda.get_device_name())


def validate_archive():
    protocol = load_protocol()
    for root, size in ((R62, 4500), (prev.ROOT, 3000)):
        if read(root/"verified.json")["episodes"] != size:
            raise ValueError("Missing reference verification")
    matched = {}
    for key, name in ARCHIVE.items():
        agent = load_agent(name, "cpu")
        if not isinstance(agent.online[-2], torch.nn.ReLU):
            raise ValueError("Expected legacy ReLU")
        rows = archive_rows(name)
        validate_rows(rows, name, protocol.seeds("comparison"))
        if any(r["train_seed"] != SEEDS[key] for r in rows):
            raise ValueError("Unpaired training seeds")
        for step in LATE:
            rows = development(name, step)
            if [(r["policy"], r["policy_seed"], r["seed"]) for r in rows] != [
                    (name, SEEDS[key], s) for s in protocol.seeds("development")]:
                raise ValueError("Invalid development results")
        trial = trainer_for("A1-"+key, "cpu")
        matched[key] = match_initial(name, trial.online.state_dict())
        trial.env.close()
    return matched


def pilot(p):
    p.stage("pilot", detail="開発観測固定・学習 seed と既存条件照合")
    bank = load_banks(prev.ROOT, "cuda")
    plan = manifest(bank)
    write_json(ROOT/"initial.json", validate_archive())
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
        p.stage("pilot", method="DDQN / R0 Leaky ReLU", detail="診断あり" if watch else "診断なし")
        trainer = trainer_for("A1-F", seed=9031)
        elapsed = 0.
        last = None
        losses = []
        started = perf_counter()
        for step in range(0, 14001, 1000):
            if step == 11000:
                speed_start = perf_counter()
            _, metrics = trainer.advance(step)
            losses.extend(metrics)
            if watch:
                before = perf_counter()
                _, last = measure(trainer, bank, max(0, step-1000), last, metrics, signed=True,
                                  unit_path=folder/f"units-{step}.npz")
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
            restored = trainer_for("A1-F", seed=9031)
            restored.restore(folder/"probed.pt")
            assert restored.advance(14160) == trainer.advance(14160)
            torch.testing.assert_close(restored.online.state_dict(), trainer.online.state_dict(), rtol=0, atol=0)
            np.testing.assert_array_equal(restored.buffer.data, trainer.buffer.data)
        trainer.env.close()
        print(stats[-1], flush=True)
    write_json(folder/"result.json", stats)
    p.wait("診断の非干渉と復元を確認", "A1-A〜J の正式比較へ")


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
            if not run_trial(p, bank, name, index, offset, root=ROOT, trainer_factory=trainer_for,
                             agent_loader=load_agent, signed=True):
                return
            torch.cuda.empty_cache()
        if read(end)["steps"] != LIMIT or not weights(name, LIMIT).is_file():
            raise ValueError("Incomplete trial")
        match_initial(name, load_state(weights(name, 0))["online"])
        offset += LIMIT
    p.stage("trained", transitions=offset, done_trials=len(TRIALS), evaluated=5000)
    p.wait("全 10 試行と開発評価完了", "固定比較・検証へ")


def verify_checkpoint(name, device):
    files = sorted((ROOT/name/"checkpoints").glob("step-*.pt"))
    if [f.stem for f in files] != ["step-0990000", "step-1000000"]:
        raise ValueError("Invalid checkpoint rotation")
    trainer = trainer_for(name, device)
    trainer.restore(files[-1])
    if (trainer.steps, trainer.updates) != (1000000, 247501):
        raise ValueError("Incomplete recovery")
    torch.testing.assert_close(trainer.online.state_dict(), load_state(weights(name))["online"],
                               rtol=0, atol=0, check_device=False)
    trainer.env.close()


def fixed(p, verify):
    run_matrix(p, "cuda", verify, root=ROOT, groups={"A1": TRIALS}, baseline=None, training_seeds=SEEDS,
               load_model=load_agent, verify_state=verify_checkpoint, expected_count=3000,
               diagnostics=lambda row, group: analyze(row, prev.BASE["rewards"]["R0"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "verify", "report", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "6.4", resume=(ROOT/"status.json").exists(), total_trials=len(TRIALS),
                  total_transitions=len(TRIALS)*LIMIT, total_evaluations=8000) as p, configure("cuda", 1):
        if not check_memory(1536):
            p.wait("Windows コミット残量低下", "4 GiB と起動用 1.5 GiB を確保して再開")
            return
        if mode == "pilot":
            return pilot(p)
        bank = load_banks(prev.ROOT, "cuda")
        if manifest(bank) != read(ROOT/"design.json") or len(read(ROOT/"pilot/result.json")) != 2:
            raise ValueError("Frozen design or pilot mismatch")
        if mode == "train":
            return train(p, bank)
        if any(read(ROOT/name/"finished.json")["steps"] != LIMIT for name in TRIALS):
            raise ValueError("Incomplete trials")
        if mode in ("compare", "verify"):
            fixed(p, mode == "verify")
        if mode == "report":
            from .phase64_report import publish
            publish(p, bank)
        if mode == "replay":
            from .phase64_media import publish
            publish(p)


if __name__ == "__main__":
    main()
