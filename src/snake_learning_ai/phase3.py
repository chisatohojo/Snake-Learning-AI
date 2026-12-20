"""Sequential Phase 3 experiments. All new files live under the Phase 3 root."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from .cnn import CNNInference, CNNTrainer, cnn_network, cnn_settings, experiment
from .comparison import run_comparison, summarize, write_table
from .dqn import Trainer, epsilon, network, settings
from .observations import BoardObservation, FeatureObservation
from .policies import PolicySpec
from .protocol import load_protocol
from .training import STARTUP, evaluate, resources, write_json


def configure(device, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device == "cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        return torch.cuda.stream(torch.cuda.Stream())
    return nullcontext()


def pilot(root, device, threads, config=None, *, trainer_type=CNNTrainer):
    root.mkdir(exist_ok=True, parents=True)
    config = config or cnn_settings()
    before = resources(device)
    trainer = trainer_type("DDQN", 9031, config, device)
    trainer.advance(10400)
    warm = resources(device)
    encoded = trainer.buffer.encode_seconds
    start = perf_counter()
    _, metrics = trainer.advance(12400)
    elapsed = perf_counter() - start
    after = resources(device)
    # Measure decoding separately to avoid synchronizing every training kernel.
    sample = trainer.buffer.sample(trainer.sampling, config["batch_size"], device)
    trainer.buffer.tensors(sample)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(200):
        trainer.buffer.tensors(sample)
    if device == "cuda":
        torch.cuda.synchronize()
    decode = (perf_counter() - start) / 200
    start = perf_counter()
    for _ in range(500):
        trainer.greedy(trainer.obs)
    greedy = (perf_counter() - start) / 500
    speed = 2000 / elapsed
    result = dict(device=device, threads=threads, startup=STARTUP, imported=before, warm=warm,
                  after=after, steps_per_second=speed, seconds=elapsed, updates=len(metrics),
                  max_abs_loss_q_grad=np.abs(metrics).max(axis=0).tolist(),
                  encode_us=(trainer.buffer.encode_seconds - encoded) * 1e6 / 2000,
                  decode_batch_us=decode * 1e6, greedy_us=greedy * 1e6,
                  buffer_bytes=trainer.buffer.data.nbytes, torch=str(torch.__version__))
    print(result, flush=True)
    path = root / f"pilot-{device}-{threads}.pt"
    trainer.save(path)
    restored = trainer_type("DDQN", 9031, config, device)
    restored.restore(path)
    episodes, updates = trainer.advance(12560)
    replayed, resumed = restored.advance(12560)
    assert episodes == replayed and trainer.steps == restored.steps
    assert trainer.updates == restored.updates == 641
    for current in (trainer, restored):
        assert all(int(state["step"].item()) == 641 for state in current.optimizer.state.values())
    np.testing.assert_array_equal(trainer.buffer.data, restored.buffer.data)
    np.testing.assert_allclose(updates, resumed, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(trainer.online.state_dict(), restored.online.state_dict(), rtol=1e-5, atol=1e-6)
    result["max_weight_difference"] = max((a - b).abs().max().item() for a, b in
                                          zip(trainer.online.parameters(), restored.online.parameters()))
    result["max_metric_difference"] = float(np.max(np.abs(np.subtract(updates, resumed))))
    print("Recovery", result["max_weight_difference"], result["max_metric_difference"])
    write_json(path.with_suffix(".json"), result)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def verified_checkpoint(trainer, folder, log):
    """Commit a recoverable generation before retiring the oldest valid one."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"step-{trainer.steps:07d}.pt"
    candidate = path.with_suffix(".checking")
    trainer.save(candidate)
    state = load_state(candidate)
    if state["identity"] != trainer.identity() or state["steps"] != trainer.steps:
        raise ValueError("Checkpoint identity or count mismatch")
    if state["updates"] != trainer.updates or state["actions"] != trainer.actions:
        raise ValueError("Checkpoint progress mismatch")
    if (state["episode_seed"] != trainer.episode_seed or state["episode_return"] != trainer.episode_return
            or state["completed_episodes"] != trainer.completed_episodes
            or state["generators"] != [rng.bit_generator.state for rng in trainer.rngs]
            or not torch.equal(state["torch_rng"], torch.get_rng_state())
            or (trainer.device == "cuda" and not torch.equal(state["cuda_rng"], torch.cuda.get_rng_state()))):
        raise ValueError("Checkpoint episode or RNG state mismatch")
    if not torch.equal(state["buffer"], trainer.buffer.snapshot()):
        raise ValueError("Checkpoint replay data mismatch")
    for key, model in (("online", trainer.online), ("target", trainer.target), ("optimizer", trainer.optimizer)):
        torch.testing.assert_close(state[key], model.state_dict(), check_device=False, rtol=0, atol=0)
    trainer.validate_extra(state)
    os.replace(candidate, path)
    write_json(path.with_suffix(".json"), log)
    generations = sorted(folder.glob("step-*.json"))
    for stale in generations[:-experiment()["keep_checkpoints"]]:
        stale.unlink()
        stale.with_suffix(".pt").unlink(missing_ok=True)


def save_model(folder, name, step, seed, config, model, *, extra=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"model-{step:07d}.pt"
    tmp = path.with_suffix(".tmp")
    data = dict(name=name, transition=step, seed=seed, config=config, online=model.state_dict(), **(extra or {}))
    torch.save(data, tmp)
    saved = load_state(tmp)
    for key in ("online", *(extra or {})):
        if isinstance(data[key], dict):
            torch.testing.assert_close(saved[key], data[key], check_device=False, rtol=0, atol=0)
        elif saved[key] != data[key]:
            raise ValueError("Model metadata mismatch")
    os.replace(tmp, path)
    return path


class Agent:
    """Inference from online weights only, without exploration or replay memory."""

    def __init__(self, path, device):
        state = load_state(path)
        self.name = state["name"]
        self.steps = state["transition"]
        self.seed = state["seed"]
        self.protocol = load_protocol()
        self.config = state["config"]
        self.device = device
        is_cnn = self.config["observation"] == "O2"
        self.wrapper = BoardObservation if is_cnn else FeatureObservation
        factory = cnn_network if is_cnn else network
        self.online = factory(self.config)
        self.online.load_state_dict(state["online"])
        self.online.to(device).eval().requires_grad_(False)
        if is_cnn:
            self.greedy = CNNInference(self.online, device)

    def greedy(self, obs):
        return self.online(torch.from_numpy(obs).to(self.device)).argmax().item()


def assess(path, folder, split, device, single=False, *, final_step=None):
    if split not in ("development", "comparison"):
        raise ValueError("Only development and fixed comparison are available")
    agent = Agent(path, device)
    if split == "comparison" and (agent.steps != (final_step or settings()["steps"]) or single):
        raise ValueError("Fixed comparison requires a final model and all seeds")
    seeds = agent.protocol.seeds(split)
    marker = folder / "summary.json"
    if marker.exists():
        return read(marker)
    started = perf_counter()
    rows, replay = evaluate(agent, agent.name, seeds[:1] if single else seeds)
    write_table(folder / "episodes", rows)
    replay.save(folder / "replay.json")
    o1 = agent.wrapper is FeatureObservation
    spec = PolicySpec(agent.name, "O1 (tail-aware danger flags)" if o1 else "O2 (board and direction)", o1)
    summary = summarize(agent.name, rows, spec=spec)
    summary.update(transition=agent.steps, replay_seed=replay.seed, evaluation_seconds=perf_counter() - started)
    write_json(marker, summary)
    print(agent.name, split, agent.steps, "score", summary["score_mean"], flush=True)
    return summary


def train_one(root, name, device, *, board_config=None, initial_checkpoint=None, until=None):
    label = name[-1]
    spec = experiment()
    seed = spec["seeds"][label]
    cnn = name.startswith("CNN-") or board_config is not None
    config = board_config or (cnn_settings() if cnn else settings())
    stop = config["steps"] if until is None else until
    if stop % config["checkpoint_interval"] or stop <= 0:
        raise ValueError("Training must end on a checkpoint boundary")
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = folder / "checkpoints"
    trainer_type = CNNTrainer if cnn else Trainer
    trainer = trainer_type("DDQN", seed, config, device)
    generations = sorted(checkpoint_dir.glob("step-*.json"))
    if generations:
        latest = generations[-1]
        trainer.restore(latest.with_suffix(".pt"))
        if trainer.steps != read(latest)["transition"]:
            raise ValueError("Mismatched checkpoint metadata")
        print(name, "resuming at", trainer.steps, flush=True)
    elif initial_checkpoint is not None:
        trainer.restore(initial_checkpoint)
        if trainer.steps != config["steps"]:
            raise ValueError("Extension requires the original final checkpoint")
    if trainer.steps > stop or trainer.steps % config["checkpoint_interval"]:
        raise ValueError("Invalid progress for the requested budget")
    previous = resources(device)
    while True:
        step = trainer.steps
        extra = step in spec["extra_models"]
        inherited = initial_checkpoint is not None and step == config["steps"]
        if step and not inherited and (extra or step % config["development_interval"] == 0):
            path = save_model(folder / "models", name, step, seed, config, trainer.online)
            assess(path, folder / f"development-{step}", "development", device, single=extra)
        if step == stop:
            break
        start = perf_counter()
        episodes, metrics = trainer.advance(step + config["checkpoint_interval"])
        elapsed = perf_counter() - start
        loss, q, norm = np.mean(metrics, axis=0).tolist()
        snapshot = resources(device)
        log = dict(trial=name, transition=trainer.steps, updates=trainer.updates, seed=seed,
                   completed_episodes=trainer.completed_episodes, train_seconds=elapsed,
                   steps_per_second=(trainer.steps - step) / elapsed, loss=loss, mean_q=q,
                   gradient_norm=norm, epsilon=epsilon(trainer.steps, config), **snapshot)
        prefix = folder / f"step-{trainer.steps:07d}"
        write_json(prefix.with_suffix(".episodes"), episodes)
        write_json(prefix.with_suffix(".json"), log)
        verified_checkpoint(trainer, checkpoint_dir, log)
        print(name, trainer.steps, f'{log["steps_per_second"]:.0f} steps/s, loss={loss:.5f}', flush=True)
        growth = max(0, snapshot.get("private_mib", 0) - previous.get("private_mib", 0))
        if snapshot.get("commit_free_mib", float("inf")) < trainer.buffer.data.nbytes / 2**20 + growth:
            raise MemoryError(f"Low commit headroom. Saved through step {trainer.steps}")
        previous = snapshot
    trainer.env.close()
    write_json(folder / "finished.json", dict(name=name, steps=trainer.steps, finished_at=time()))


def new_trials():
    spec = experiment()
    return [f"{prefix}-{label}" for prefix in ("DDQN", "CNN") for label in spec["seeds"]
            if f"{prefix}-{label}" not in spec["reuse"]]


def train_all(root, device):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training.json"
    manifest = dict(phase3=experiment(), base=settings(), protocol=load_protocol().settings,
                    cnn_device=device, torch=str(torch.__version__))
    if path.exists():
        original = read(path)
        if any(original[key] != value for key, value in manifest.items()):
            raise ValueError("Existing training configuration differs")
    else:
        write_json(path, dict(manifest, started_at=time(), startup=STARTUP))
    for name in new_trials():
        if not (root / name / "finished.json").exists():
            use_cuda = device == "cuda" and name.startswith("CNN-")
            torch.use_deterministic_algorithms(use_cuda)
            train_one(root, name, "cuda" if use_cuda else "cpu")
            if device == "cuda":
                torch.cuda.empty_cache()


def model_steps():
    config = settings()
    return sorted(experiment()["extra_models"] +
                  list(range(config["development_interval"], config["steps"] + 1, config["development_interval"])))


def import_phase2(root, phase2):
    """Extract weights from the three archived runs. Only read the old experiment."""
    config = settings()
    protocol = load_protocol()
    if root.resolve() == phase2.resolve():
        raise ValueError("Use a separate Phase 3 directory")
    for name in experiment()["reuse"]:
        seed = config["seeds"][name[-1]]
        model = network(config)
        for step in model_steps():
            state = load_state(phase2 / name / f"step-{step:07d}.pt")
            if state["identity"] != ("DDQN", seed, config, protocol.settings, "cpu") or state["steps"] != step:
                raise ValueError(f"Incompatible Phase 2 state for {name} at {step}")
            model.load_state_dict(state["online"])
            path = save_model(root / name / "models", name, step, seed, config, model)
            if step in experiment()["extra_models"]:
                assess(path, root / name / f"development-{step}", "development", "cpu", single=True)


def fixed_comparison(root, phase2, device):
    manifest = read(root / "training.json")
    protocol = load_protocol()
    if (manifest["phase3"] != experiment() or manifest["base"] != settings()
            or manifest["protocol"] != protocol.settings or manifest["cnn_device"] != device):
        raise ValueError("Evaluation must match the completed training configuration")
    final_step = settings()["steps"]
    for name in new_trials():
        marker = root / name / "finished.json"
        if not marker.exists() or read(marker)["steps"] != final_step:
            raise ValueError(f"Waiting for the final model of {name}")
    import_phase2(root, phase2)
    for name in experiment()["reuse"] + new_trials():
        folder = root / name
        use_cuda = name.startswith("CNN-") and device == "cuda"
        torch.use_deterministic_algorithms(use_cuda)
        assess(folder / "models" / f"model-{final_step:07d}.pt", folder / f"comparison-{final_step}",
               "comparison", "cuda" if use_cuda else "cpu")
    run_comparison(protocol, root / "baselines")
    write_json(root / "evaluated.json", {"finished_at": time()})


def record_model(path, device, seed, output):
    agent = Agent(path, device)
    if seed not in agent.protocol.seeds("development") and seed not in agent.protocol.seeds("comparison"):
        raise ValueError("Use a development or fixed comparison seed")
    if seed in agent.protocol.seeds("comparison") and agent.steps != settings()["steps"]:
        raise ValueError("Only the final model may use comparison seeds")
    rows, recording = evaluate(agent, agent.name, [seed])
    recording.save(output)
    print(rows[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "train", "compare", "record"))
    parser.add_argument("--phase2", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=1000000)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase3/model-replay.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3"))
    args = parser.parse_args()
    if args.mode != "pilot" and args.threads != settings()["torch_threads"]:
        parser.error("Thread count may only vary in the pilot")
    if args.mode == "record" and args.model is None:
        parser.error("record requires --model")
    with configure(args.device, args.threads):
        if args.mode == "pilot":
            pilot(args.root / "pilot", args.device, args.threads)
        elif args.mode == "train":
            train_all(args.root, args.device)
        elif args.mode == "compare":
            fixed_comparison(args.root, args.phase2, args.device)
        else:
            record_model(args.model, args.device, args.seed, args.output)


if __name__ == "__main__":
    main()
