"""Extend the preselected Wide trials without modifying the Phase 4.1 archive."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

import numpy as np
import torch

from .cnn import CNNTrainer
from .dqn import epsilon
from .phase3 import assess, configure, load_state, read, train_one, write_json
from .phase4 import ROOT as PREVIOUS, SEEDS, config_for, model_path, settings_manifest, trials
from .protocol import load_protocol

ROOT = Path("outputs/phase4_2")
START, END = 1_000_000, 2_000_000
NAMES = trials("C")


def checkpoint(name):
    return PREVIOUS / name / "checkpoints" / f"step-{START}.pt"


def weights(name, step):
    if step <= START:
        return model_path(name, step)
    return ROOT / name / "models" / f"model-{step}.pt"


def validate_start(name):
    """Compare all serializable state and the reconstructed in-flight observation."""
    path = checkpoint(name)
    trainer = CNNTrainer("DDQN", SEEDS[name[-1]], config_for("C"), "cuda")
    trainer.restore(path)
    if (trainer.steps != START or trainer.updates != 247501 or epsilon(START, trainer.config) != 0.05
            or epsilon(END, trainer.config) != 0.05):
        raise ValueError(f"Invalid counters or epsilon for {name}")
    with TemporaryDirectory() as folder:
        test = Path(folder) / "roundtrip.pt"
        trainer.save(test)
        actual, original = load_state(test), load_state(path)
        for key in ("online", "target", "buffer", "torch_rng", "cuda_rng"):
            torch.testing.assert_close(actual.pop(key), original.pop(key), rtol=0, atol=0)
        torch.testing.assert_close(actual["optimizer"].pop("state"), original["optimizer"].pop("state"),
                                   rtol=0, atol=0)
        if actual != original:
            raise ValueError(f"Checkpoint metadata or RNG mismatch for {name}")
    torch.testing.assert_close(trainer.online.state_dict(), load_state(weights(name, START))["online"],
                               rtol=0, atol=0, check_device=False)
    if any(state["step"].item() != trainer.updates for state in trainer.optimizer.state.values()):
        raise ValueError("Unexpected Adam step")
    last = (trainer.steps - 1) % trainer.config["capacity"]
    if trainer.actions:
        _, obs, *_ = trainer.buffer.tensors(torch.from_numpy(trainer.buffer.data[last:last+1]))
        np.testing.assert_array_equal(obs[0].numpy(), trainer.obs)
    trainer.env.close()
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), steps=trainer.steps,
                updates=trainer.updates, episode=trainer.episode_seed, moves=len(trainer.actions),
                completed=trainer.completed_episodes)


def prepare():
    archived = read(PREVIOUS / "training.json")["settings"]
    if archived != settings_manifest(archived["devices"]) or archived["devices"]["C"] != "cuda":
        raise ValueError("Incompatible Phase 4.1 settings")
    if read(PREVIOUS / "selection.json")["candidate"] != "C":
        raise ValueError("Expected method C")
    state = {}
    for name in NAMES:
        state[name] = validate_start(name)
        print(name, "verified", state[name], flush=True)
    expected = dict(start=START, end=END, device="cuda", config=config_for("C"),
                    sources=state, protocol=load_protocol().settings, torch=str(torch.__version__))
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists() and read(path) != expected:
        raise ValueError("Extension settings or source checkpoints changed")
    if not path.exists():
        write_json(path, expected)


def extend():
    prepare()
    clock = ROOT / "started.json"
    if not clock.exists():
        write_json(clock, {"started_at": time()})
    for name in NAMES:
        marker = ROOT / name / "finished.json"
        if marker.exists():
            if read(marker)["steps"] != END:
                raise ValueError("Unexpected final step")
            continue
        train_one(ROOT, name, "cuda", board_config=config_for("C"),
                  initial_checkpoint=checkpoint(name), until=END)
        torch.cuda.empty_cache()


def fixed():
    for name in NAMES:
        if read(ROOT / name / "finished.json")["steps"] != END:
            raise ValueError("All Wide models must reach two million first")
    for name in NAMES:
        assess(weights(name, END), ROOT / name / f"comparison-{END}", "comparison", "cuda", final_step=END)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "train", "compare"])
    args = parser.parse_args()
    with configure("cuda", 1):
        {"check": prepare, "train": extend, "compare": fixed}[args.mode]()
