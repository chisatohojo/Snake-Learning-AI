"""Phase 5.2. One progress owner for all sequential jobs."""
import argparse
from functools import partial
from pathlib import Path
from time import time

import torch

from .comparison import summarize, write_table
from .masked import DESIGN, MaskedInference, MaskedObservation, MaskedTrainer, masked_config
from .phase3 import Agent, configure, pilot, read
from .phase4 import SEEDS, trials
from .phase51 import train_trial
from .policies import PolicySpec
from .progress import Progress
from .protocol import load_protocol
from .training import evaluate, write_json

ROOT = Path("outputs/phase5_2")
STEPS = DESIGN["fixed_step"]
TRIALS = [f"{m}-{key}" for m in DESIGN["training_masks"] for key in SEEDS]
GROUPS = {"T0": trials("C"), **{m: [n for n in TRIALS if n.startswith(m)] for m in DESIGN["training_masks"]}}


def benchmark(p, device):
    for method in DESIGN["training_masks"]:
        p.stage("pilot", detail=f"{method} / {device} / 復元・速度試験", method=f"{method} DDQN")
        pilot(ROOT / "pilot" / method, device, 1, masked_config(method), trainer_type=MaskedTrainer)
    p.wait("パイロット終了", "速度・復元結果を確認して正式試行を開始")


def weights(name, step=STEPS):
    return ROOT / name / "models" / f"model-{step:07d}.pt"


def development(p, name, step, device):
    mode = DESIGN["training_masks"][name[:2]]
    p.stage("evaluation", detail=f"開発評価 {name} / {mode} / {step:,} 遷移")
    folder = ROOT / name / f"development-{step}"
    with torch.random.fork_rng(devices=[]):
        agent = Agent(weights(name, step), device)
    if agent.name != name or agent.steps != step or agent.config["training_mask"] != mode:
        raise ValueError("Development configuration mismatch")
    agent.wrapper = partial(MaskedObservation, mode=mode)
    agent.greedy = MaskedInference(agent.online, device)
    rows, replay = evaluate(agent, name, agent.protocol.seeds("development"), progress=p)
    write_table(folder / "episodes", rows)
    p.stage("replay", detail=f"{name} / {mode} / 開発評価")
    replay.save(folder / "replay.json")
    spec = PolicySpec(name, f"O2 + {mode}", mode == "M2")
    write_json(folder / "summary.json", dict(summarize(name, rows, spec=spec), transition=step, mode=mode))


def manifest(device):
    return dict(design=DESIGN, device=device, torch=str(torch.__version__),
                protocol=load_protocol().settings, configs={m: masked_config(m) for m in DESIGN["training_masks"]})


def train(p, device):
    path = ROOT / "training.json"
    settings = manifest(device)
    if path.exists():
        if read(path)["settings"] != settings:
            raise ValueError("Training configuration changed")
    else:
        for method in DESIGN["training_masks"]:
            result = read(ROOT / "pilot" / method / f"pilot-{device}-1.json")
            if result["updates"] != 500 or "max_weight_difference" not in result:
                raise ValueError("Pilot verification required")
        write_json(path, dict(settings=settings, start=time()))
    for index, name in enumerate(TRIALS):
        marker = ROOT / name / "finished.json"
        if marker.exists():
            if read(marker)["steps"] != STEPS or not weights(name).exists():
                raise ValueError(f"Incomplete {name}")
            continue
        if not train_trial(p, index, name, device, root=ROOT, config_factory=masked_config,
                           trainer_type=MaskedTrainer, assess=development):
            return
        if device == "cuda":
            torch.cuda.empty_cache()
    p.stage("trained", done_trials=len(TRIALS), transitions=len(TRIALS)*STEPS, detail="固定評価前")
    p.wait("全 10 試行の学習と開発評価が完了", "固定比較を開始")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "report", "replay", "verify"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    with Progress(ROOT, "5.2", resume=(ROOT / "status.json").exists(), total_transitions=len(TRIALS)*STEPS,
                  total_trials=len(TRIALS), total_evaluations=9500) as p, configure(args.device, 1):
        if args.mode == "pilot":
            benchmark(p, args.device)
        elif args.mode == "train":
            train(p, args.device)
        elif args.mode in ("compare", "verify"):
            from .phase52_analysis import fixed
            fixed(p, args.device, verify=args.mode == "verify")
        elif args.mode == "report":
            from .phase52_analysis import publish
            publish(p)
        elif args.mode == "replay":
            from .phase52_media import publish
            publish(p, args.device)


if __name__ == "__main__":
    main()
