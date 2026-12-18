"""Optional, isolated CPU smoke run for the progress monitor."""
from pathlib import Path
from tempfile import mkdtemp

import torch

from snake_learning_ai.dqn import Trainer, settings
from snake_learning_ai.progress import Progress
from snake_learning_ai.training import evaluate, write_json


def main():
    root = Path("outputs")
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="monitor_smoke_", dir=root))
    print(folder, flush=True)
    torch.set_num_threads(1)
    config = dict(settings(), capacity=8192, steps=20_000, learning_starts=512)
    seeds = (1729, 2718)
    dev = range(1_000_000, 1_000_005)
    with Progress(folder, "5.0", method="DDQN / CPU（モニター動作試験）",
                  done_trials=0, total_trials=len(seeds), transitions=0,
                  total_transitions=config["steps"] * len(seeds),
                  evaluated=0, total_evaluations=len(dev) * len(seeds)) as status:
        status.stage("pilot", detail="短時間の通知・復元試験")
        for i, seed in enumerate(seeds):
            trainer = Trainer("DDQN", seed, config, "cpu")
            trial = f"Smoke-{i+1}"
            try:
                for until in (10_000, 20_000):
                    status.training(trial, seed, completed_steps=i * config["steps"],
                                    steps=trainer.steps, budget=config["steps"], updates=trainer.updates)
                    trainer.advance(until, progress=status)
                    status.stage("saving")
                    path = folder / f"{trial}-{until}.pt"
                    trainer.save(path)
                    status.update(checkpoint=str(path))
                    if until == 10_000:
                        trainer.env.close()
                        trainer = Trainer("DDQN", seed, config, "cpu")
                        trainer.restore(path)
                        assert trainer.steps == until
                    print(trial, until, trainer.updates, flush=True)
                status.stage("evaluation", done_trials=i + 1)
                rows, replay = evaluate(trainer, trial, dev, progress=status)
                status.stage("aggregation")
                write_json(folder / f"{trial}.json", rows)
                status.stage("replay")
                replay.save(folder / f"{trial}-replay.json")
            finally:
                trainer.env.close()
        status.stage("done", detail="モニター動作試験終了")


if __name__ == "__main__":
    main()
