"""Paired training reward comparison, unmodified evaluation environments."""
import argparse
from importlib.resources import files
from pathlib import Path
from time import time

import numpy as np
import torch

from .reward_ddqn import RewardTrainer
from .comparison import summarize, write_table
from .phase3 import Agent, configure, load_state, model_steps, pilot, read
from .phase4 import SEEDS, config_for, model_path, trials
from .phase51 import train_trial
from .phase52_analysis import MODES, run_matrix
from .policies import PolicySpec
from .progress import Progress
from .protocol import load_protocol
from .training import evaluate, memory, write_json

ROOT = Path("outputs/phase6_2")
PUBLIC = Path("docs/phase6_2-results")
DESIGN = read(files("snake_learning_ai").joinpath("configs", "phase62.json"))
RESERVE = DESIGN["commit_reserve_mib"]
GROUPS = {"R0": trials("C"), **{m: [f"{m}-{k}" for k in SEEDS] for m in ("R1", "R2")}}
TRIALS = GROUPS["R1"] + GROUPS["R2"]
STEPS = DESIGN["steps"]


def reward_config(method):
    base = config_for("C")
    if base["gamma"] != DESIGN["gamma"] or STEPS != base["steps"]:
        raise ValueError("Phase 4.1 settings changed")
    return base if method == "R0" else dict(base, reward_rule=DESIGN["rewards"][method])


def weights(name, step=STEPS):
    if name in GROUPS["R0"]:
        return model_path(name, step)
    return ROOT / name / "models" / f"model-{step:07d}.pt"


def load_agent(name, device, step=STEPS):
    method = "R0" if name in GROUPS["R0"] else name[:2]
    agent = Agent(weights(name, step), device)
    if (agent.name, agent.seed, agent.steps, agent.config) != (name, SEEDS[name[-1]], step, reward_config(method)):
        raise ValueError(f"Unexpected model at {name} / {step}")
    return agent


def manifest():
    return dict(design=DESIGN, seeds=SEEDS, device="cuda", torch=str(torch.__version__),
                protocol=load_protocol().settings, configs={m: reward_config(m) for m in GROUPS})


def ready(p):
    if memory().get("commit_free_mib", float("inf")) < RESERVE + 1024:
        p.wait("Windows コミット残量低下", "4 GiB と起動用 1 GiB を確保して再開")
        return False
    return True


def benchmark(p):
    if not ready(p):
        return
    for name in GROUPS["R0"]:
        load_agent(name, "cuda")
    for method in ("R1", "R2"):
        p.stage("pilot", method=f"{method} DDQN", detail=f"{method} / CUDA・安定性・復元")
        pilot(ROOT / "pilot" / method, "cuda", 1, reward_config(method), trainer_type=RewardTrainer)
    p.wait("パイロット完了", "計測値を確認して正式学習を開始")


def development(p, name, step, device):
    p.stage("evaluation", detail=f"開発評価 M0 / {name} / {step:,} 遷移")
    with torch.random.fork_rng(devices=[]):
        agent = load_agent(name, device, step)
    rows, replay = evaluate(agent, name, agent.protocol.seeds("development"), progress=p)
    folder = ROOT / name / f"development-{step}"
    write_table(folder / "episodes", rows)
    p.stage("replay", detail=f"{name} / 開発評価の代表リプレイ")
    replay.save(folder / "replay.json")
    spec = PolicySpec(name, "O2 / unmasked DDQN", False)
    write_json(folder / "summary.json", dict(summarize(name, rows, spec=spec), transition=step, mode="M0"))


def train(p):
    marker = ROOT / "training.json"
    settings = manifest()
    if marker.exists():
        if read(marker)["settings"] != settings:
            raise ValueError("Training settings changed")
    else:
        for method in ("R1", "R2"):
            result = read(ROOT / "pilot" / method / "pilot-cuda-1.json")
            if (result["updates"] != 500 or not np.isfinite(result["max_abs_loss_q_grad"]).all()
                    or not np.isfinite([result["max_weight_difference"], result["max_metric_difference"]]).all()):
                raise ValueError("Incomplete pilot")
        write_json(marker, dict(settings=settings, start=time()))
    for i, name in enumerate(TRIALS):
        done = ROOT / name / "finished.json"
        if done.exists():
            if read(done)["steps"] != STEPS or not weights(name).exists():
                raise ValueError(f"Incomplete trial {name}")
            continue
        if not ready(p):
            return
        if not train_trial(p, i, name, "cuda", root=ROOT, config_factory=reward_config,
                           trainer_type=RewardTrainer, assess=development, record_extremes=True,
                           commit_reserve_mib=RESERVE):
            return
        torch.cuda.empty_cache()
    p.stage("trained", transitions=len(TRIALS)*STEPS, done_trials=len(TRIALS))
    p.wait("全 10 試行と開発評価が完了", "固定比較を開始")


def check_run():
    if read(ROOT / "training.json")["settings"] != manifest() or list(MODES) != DESIGN["evaluation"]:
        raise ValueError("Unexpected evaluation settings")
    for name in TRIALS:
        end = read(ROOT / name / "finished.json")
        if end["steps"] != STEPS or end["updates"] != 247501:
            raise ValueError(f"Incomplete training of {name}")
        if not all(weights(name, step).exists() for step in model_steps()):
            raise ValueError(f"Missing model of {name}")


def verify_checkpoint(name, device):
    paths = sorted((ROOT / name / "checkpoints").glob("step-*.pt"))
    if [path.name for path in paths] != ["step-0990000.pt", "step-1000000.pt"]:
        raise ValueError(f"Incorrect rotation for {name}")
    trainer = RewardTrainer("DDQN", SEEDS[name[-1]], reward_config(name[:2]), device)
    trainer.restore(paths[-1])
    if (trainer.steps != STEPS or trainer.updates != 247501 or
            any(int(s["step"].item()) != trainer.updates for s in trainer.optimizer.state.values())):
        raise ValueError("Invalid optimizer counters")
    torch.testing.assert_close(trainer.online.state_dict(), load_state(weights(name))["online"],
                               check_device=False, rtol=0, atol=0)
    if trainer.actions:
        _, following, *_ = trainer.buffer.tensors(torch.from_numpy(trainer.buffer.data[-1:]))
        np.testing.assert_array_equal(following[0].numpy(), trainer.obs)
    trainer.env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "report", "verify", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "6.2", resume=(ROOT / "status.json").exists(), total_trials=len(TRIALS),
                  total_transitions=len(TRIALS)*STEPS, total_evaluations=9500) as p, configure("cuda", 1):
        if mode == "pilot":
            benchmark(p)
        elif mode == "train":
            train(p)
        elif mode in ("compare", "verify"):
            check_run()
            from .phase62_analysis import analyze
            run_matrix(p, "cuda", mode == "verify", root=ROOT, groups=GROUPS, baseline="R0",
                       diagnostics=lambda row, method: analyze(row, DESIGN["rewards"][method]),
                       load_model=load_agent, verify_state=verify_checkpoint)
        elif mode == "report":
            from .phase62_report import publish
            publish(p)
        elif mode == "replay":
            from .phase62_media import publish
            publish(p)


if __name__ == "__main__":
    main()
