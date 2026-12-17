"""Phase 4.1. Freeze the design before any new fixed comparisons."""
import argparse
from importlib.resources import files
from pathlib import Path
from statistics import mean
from time import time

import torch

from .cnn import cnn_settings, experiment
from .phase3 import assess, configure, pilot, read, train_one, write_json
from .protocol import load_protocol

ROOT = Path("outputs/phase4")
ARCHIVE = Path("outputs/phase3")
DESIGN = read(files("snake_learning_ai").joinpath("configs", "phase4.json"))
METHODS = DESIGN["methods"]
SEEDS = experiment()["seeds"]


def config_for(method):
    config = cnn_settings()
    if method != "A":
        for key in ("architecture", "channels_last"):
            config[key] = METHODS[method][key]
        if METHODS[method].get("parity"):
            config["parity"] = True
    return config


def trials(method):
    prefix = METHODS[method]["prefix"] if method != "O1" else "DDQN"
    return [f"{prefix}-{key}" for key in SEEDS]


def location(name):
    return (ARCHIVE if name.startswith(("CNN-", "DDQN-")) else ROOT) / name


def model_path(name, step=1_000_000):
    return location(name) / "models" / f"model-{step:07d}.pt"


def settings_manifest(devices):
    return dict(design=DESIGN, base=experiment(), config=cnn_settings(), devices=devices,
                torch=str(torch.__version__), protocol=load_protocol().settings)


def train(devices):
    marker = ROOT / "training.json"
    ROOT.mkdir(parents=True, exist_ok=True)
    expected = settings_manifest(devices)
    if marker.exists():
        if read(marker)["settings"] != expected:
            raise ValueError("Cannot resume under different settings")
    else:
        write_json(marker, dict(settings=expected, started_at=time()))
    for method, device in devices.items():
        torch.use_deterministic_algorithms(device == "cuda")
        for name in trials(method):
            if (location(name) / "finished.json").exists():
                continue
            train_one(ROOT, name, device, board_config=config_for(method))
            if device == "cuda":
                torch.cuda.empty_cache()


def select_candidate():
    """All fifteen final models must exist. No fixed scores used here."""
    selection = DESIGN["selection"]
    scores = {}
    for method in METHODS:
        values = []
        for name in trials(method):
            if not model_path(name).exists() or read(location(name) / "finished.json")["steps"] != 1_000_000:
                raise ValueError(f"Unfinished trial: {name}")
            for step in selection["steps"]:
                result = read(location(name) / f"development-{step}" / "summary.json")
                if result["policy"] != name or result["transition"] != step or result["episodes"] != 50:
                    raise ValueError(f"Invalid development evaluation of {name}")
                values.append(result["score_mean"])
        scores[method] = mean(values)
    return dict(scores=scores, candidate=max(selection["tie_break"], key=scores.get))


def compare(devices):
    selection = select_candidate()
    dest = ROOT / "selection.json"
    if dest.exists() and read(dest) != selection:
        raise ValueError("Selection inputs changed")
    write_json(dest, selection)
    print(selection, flush=True)
    for method, device in devices.items():
        torch.use_deterministic_algorithms(device == "cuda")
        for name in trials(method):
            assess(model_path(name), location(name) / "comparison-1000000", "comparison", device)
    write_json(ROOT / "evaluated.json", dict(finished_at=time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare"])
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--devices", nargs=2, choices=["cpu", "cuda"], metavar=("B", "C"))
    args = parser.parse_args()
    if args.mode == "pilot":
        if not args.device:
            parser.error("Select --device for pilot")
        with configure(args.device, args.threads):
            for method in ("B", "C"):
                print("Pilot", method, flush=True)
                config = config_for(method)
                config.pop("parity", None)
                pilot(ROOT / "pilot" / method, args.device, args.threads, config)
                if method == "C" and args.device == "cuda":
                    pilot(ROOT / "pilot" / "C-parity", args.device, args.threads, config_for(method))
                if args.device == "cuda":
                    torch.cuda.empty_cache()
        return
    if args.mode == "train":
        if not args.devices:
            parser.error("Select --devices for methods B and C")
        devices = dict(zip(("B", "C"), args.devices))
    else:
        frozen = read(ROOT / "training.json")["settings"]
        devices = frozen["devices"]
        if frozen != settings_manifest(devices):
            raise ValueError("Training and evaluation settings differ")
    with configure("cuda" if "cuda" in devices.values() else "cpu", 1):
        if args.mode == "train":
            train(devices)
        else:
            compare(devices)


if __name__ == "__main__":
    main()
