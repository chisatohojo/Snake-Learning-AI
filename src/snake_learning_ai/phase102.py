"""Paired formal afterstate trials. Only this phase's own checkpoints are resumable."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

import numpy as np
import torch

from .afterstate import AfterTrainer, CHANNELS, OrderObservation, Scorer, candidates, settings
from .cnn import cnn_network
from .dqn import epsilon
from .phase3 import configure, load_state, read, save_model, verified_checkpoint
from .phase4 import SEEDS
from .phase90 import same_state
from .phase100 import guard
from .phase101 import episode
from .progress import Progress
from .protocol import load_protocol
from .training import resources, write_json

PLAN = read(Path(__file__).with_name("configs")/"phase102.json")
ROOT = Path("outputs/phase10_2")
PUBLIC = Path("docs/phase10_2-results")
LIMIT = PLAN["limit"]
STAGES = PLAN["models"]
TRIALS = [f"{m}-{letter}" for letter in PLAN["seeds"] for m in PLAN["methods"]]


def config(name):
    method, letter = name.split("-")
    return dict(settings(method, SEEDS[letter]), seeds=SEEDS, steps=LIMIT)


def trainer(name):
    return AfterTrainer(name[:3], SEEDS[name[-1]], config=config(name))


def model_path(name, step):
    return ROOT/name/"models"/f"model-{step:07d}.pt"


def load(name, step, device="cuda"):
    saved = load_state(model_path(name, step))
    assert (saved["name"], saved["seed"], saved["transition"], saved["config"]) == (
        name, SEEDS[name[-1]], step, config(name))
    net = cnn_network(saved["config"])
    net.load_state_dict(saved["online"])
    return net.to(device).eval().requires_grad_(False)


def forecast(step, index, speed):
    """Integrate the remaining exploitation fraction, allowing 0.3 ms per greedy decision."""
    def greedy(n):
        return .95*(min(n,500000)**2/1000000 + max(n-500000,0))

    left = (10-index)*LIMIT-step
    extra = (10-index)*greedy(LIMIT)-greedy(step)
    base = max(.001, 1/(speed or 570)-.0003*min(.95,.95*step/500000))
    return left*(base+.0001)+extra*.0003


@torch.no_grad()
def check_initial(letter):
    nets, diff = [], {}
    with OrderObservation(load_protocol().make_env()) as env:
        obs = env.reset(seed=PLAN["trace_seed"])[0]
        batch = torch.tensor(np.stack([b.planes for b in candidates(obs, 0)]), device="cuda")
    for method, channels in CHANNELS.items():
        t = trainer(method+"-"+letter)
        model = t.online
        assert sum(w.numel() for w in model.parameters()) == 244097+(channels-7)*288
        nets.append(model)
        x = batch[:, :channels].contiguous()
        scalar = torch.cat([model(image[None]) for image in x])
        actual = model(x)
        torch.testing.assert_close(actual, scalar, rtol=1e-5, atol=1e-6)
        diff[method] = (actual-scalar).abs().max().item()
        t.env.close()
    for i, (a, b) in enumerate(zip(nets[0].parameters(), nets[1].parameters(), strict=True)):
        assert torch.equal(a, b if i else b[:, :7])
    assert not nets[1][0].weight[:, 7].count_nonzero()
    left, right = nets[0](batch[:, :7].contiguous()), nets[1](batch)
    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
    diff["between"] = float((left-right).abs().max())
    return diff


def stage_eval(p, t, method, index):
    folder = ROOT/method
    path = folder/f"dev-{t.steps}.json"
    offset = index*500 + (t.steps//100000-1)*50
    p.stage("evaluation", evaluated=offset, detail=f"{method} / {t.steps:,} 開発評価")
    if not path.exists():
        guard(p, 384)
        start = perf_counter()
        scorer = Scorer(t.online, "cuda")
        rows = []
        with OrderObservation(t.protocol.make_env()) as env:
            for seed in t.protocol.seeds("development"):
                guard(p)
                row, _ = episode(env, seed, scorer)
                rows.append(row)
                p.evaluation(row["food_eaten"])
                p.update(detail=f"{method} / {t.steps:,} 開発 候補 {3*sum(r['steps'] for r in rows):,}")
        write_json(path, dict(rows=rows, seconds=perf_counter()-start))
    rows = read(path)["rows"]
    assert [r["seed"] for r in rows] == list(t.protocol.seeds("development"))
    score = sum(r["food_eaten"] for r in rows)/50
    print(method, t.steps, "dev", score, flush=True)
    p.update(evaluated=offset+50, latest_score=score)


def train_one(p, method, index):
    folder = ROOT/method
    folder.mkdir(exist_ok=True)
    checkpoints = folder/"checkpoints"
    seed = SEEDS[method[-1]]
    t = trainer(method)
    prior = [read(ROOT/n/"finished.json") for n in TRIALS[:index]]
    seconds = sum(r["seconds"] for r in prior)
    calls = sum(r["calls"] for r in prior)
    updates = sum(r["updates"] for r in prior)
    previous = sorted(checkpoints.glob("step-*.json"))
    if previous:
        t.restore(previous[-1].with_suffix(".pt"))
        assert t.steps == read(previous[-1])["step"]
        p.update(checkpoint=str(previous[-1].with_suffix(".pt")))
    else:
        guard(p, 384)
        save_model(folder/"models", method, 0, seed, t.config, t.online)
    p.update(trial=method, seed=seed, done_trials=index, method=method+" Afterstate DDQN",
             transitions=index*LIMIT+t.steps, trial_steps=t.steps, trial_total=LIMIT)
    if t.steps and t.steps % PLAN["dev_interval"] == 0:
        stage_eval(p, t, method, index)
    trial_s = 0.
    for step in range(10000,t.steps+1,10000):
        log_path = folder/f"log-{step}.json"
        if not log_path.exists():
            write_json(log_path, dict(read(checkpoints/f"step-{step:07d}.json"), save_s=None))
        trial_s += read(log_path)["seconds"]
    while t.steps < LIMIT:
        p.training(method, seed, completed_steps=index*LIMIT, steps=t.steps, budget=LIMIT,
                   updates=t.updates, evaluated=index*500+t.steps//100000*50, detail=f"{method} / 3 候補一括評価")
        elapsed = 0.
        minimum = 1e9
        losses, episodes = [], []
        prev = t.checkpoint_extra()
        encoded = t.buffer.encode_seconds
        for chunk in range(20):
            minimum = min(minimum, guard(p, 256))
            start = perf_counter()
            done, metrics = t.advance(t.steps+500)
            elapsed += perf_counter()-start
            episodes.extend(done)
            losses.extend(v for v in metrics if v is not None)
            now = index*LIMIT+t.steps
            avg = now/(seconds+trial_s+elapsed)
            speed = (chunk+1)*500/elapsed
            inf, teach = 3*(calls+t.greedy.calls), 192*(updates+t.updates)
            p.update(transitions=now, trial_steps=t.steps, speed=speed, average_speed=avg,
                     updates=t.updates, total_updates=updates+t.updates,
                     inference_candidates=inf, teacher_candidates=teach,
                     remaining_s=forecast(t.steps,index,speed),
                     detail=f"平均{avg:.0f}/秒 推論{inf:,} 教師{teach:,} 開発{p.state['evaluated']} 固定0")
        guard(p, 384)
        trial_s += elapsed
        step = t.steps
        assert t.attempts == (step-10000)//4+1
        p.stage("saving", detail=f"{method} {step:,} 完全保存検証")
        metrics = np.mean(losses, axis=0).tolist() if losses else [None]*3
        log = dict(method=method, step=step, updates=t.updates, epsilon=epsilon(step,t.config),
                   seconds=elapsed, speed=10000/elapsed, greedy=t.greedy.calls-prev["calls"],
                   attempts=t.attempts-prev["attempts"], valid=t.valid-prev["valid"],
                   skipped=t.skipped-prev["skipped"], loss=metrics[0], prediction=metrics[1], grad=metrics[2],
                   encode_us=100*(t.buffer.encode_seconds-encoded), min_commit_mib=minimum,
                   **resources("cuda"))
        write_json(folder/f"train-{step}.json", episodes)
        before = perf_counter()
        if step in STAGES:
            save_model(folder/"models",method,step,seed,t.config,t.online)
        verified_checkpoint(t,checkpoints,log)
        log["save_s"] = perf_counter()-before
        write_json(folder/f"log-{step}.json",log)
        p.update(checkpoint=str(checkpoints/f"step-{step:07d}.pt"))
        if step % PLAN['dev_interval'] == 0:
            stage_eval(p,t,method,index)
    assert t.steps == LIMIT and t.updates+t.skipped == 247501
    write_json(folder/"finished.json", dict(steps=t.steps, seconds=trial_s, updates=t.updates, end=time(),
                                            **t.checkpoint_extra()))
    p.update(done_trials=index+1)
    t.env.close()


def train(p):
    assert SEEDS == PLAN["seeds"] and 90101 not in SEEDS.values() and CHANNELS == PLAN["methods"]
    assert LIMIT == 1000000 and len(STAGES) == 15
    p.stage("test", detail="全5組の共通初期重み・一括推論照合", total_transitions=10*LIMIT,
            total_trials=10, total_evaluations=6000, evaluated=0)
    metadata = dict(plan=PLAN, settings={n:config(n) for n in TRIALS},
                    protocol=load_protocol().settings, device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), initial={k:check_initial(k) for k in SEEDS})
    assert "3050" in metadata["device"]
    if (ROOT/"design.json").exists():
        assert read(ROOT/"design.json") == metadata
    else:
        write_json(ROOT/"design.json", metadata)
        write_json(ROOT/"start.json", dict(start=time()))
    for i, name in enumerate(TRIALS):
        if not (ROOT/name/"finished.json").exists():
            guard(p, 600)
            train_one(p, name, i)
        assert read(ROOT/name/"finished.json")["steps"] == LIMIT
    p.stage("trained", detail="1,000万実遷移・開発5,000件完了", evaluated=5000,done_trials=10,
            transitions=10*LIMIT,trial_steps=LIMIT)


def verify(p):
    for method in TRIALS:
        if (ROOT/method/"verified.json").exists():
            continue
        p.stage("test", trial=method, detail="99万→100万・乱数と完全状態の再計算")
        guard(p, 600)
        folder = ROOT/method
        t = trainer(method)
        t.restore(folder/"checkpoints/step-0990000.pt")
        rows = []
        for _ in range(20):
            guard(p, 256)
            rows.extend(t.advance(t.steps+500)[0])
        assert rows == read(folder/"train-1000000.json")
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/"recomputed.pt"
            t.save(path)
            same_state(load_state(path),load_state(folder/"checkpoints/step-1000000.pt"))
        other = trainer(method)
        other.restore(folder/"checkpoints/step-1000000.pt")
        np.testing.assert_array_equal(t.obs, other.obs)
        g, h = t.env.unwrapped._game, other.env.unwrapped._game
        assert (g.info(), g.snake, g.direction, g.rng.bit_generator.state) == (
            h.info(), h.snake, h.direction, h.rng.bit_generator.state)
        torch.testing.assert_close(t.online.state_dict(),load_state(model_path(method,LIMIT))["online"],
                                   rtol=0,atol=0,check_device=False)
        write_json(folder/"verified.json",dict(start=990000, step=t.steps, exact=True,
                                               models=[s for s in STAGES if load(method,s,'cpu') is not None]))
        print(method,"exact", flush=True)
        t.env.close()
        other.env.close()
        del t, other



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train","verify","fixed","analysis","report","replay"])
    stage = parser.parse_args().stage
    with Progress(ROOT,"10.2",resume=(ROOT/"status.json").exists()) as p:
        guard(p, 1800)
        with configure("cuda",1):
            if stage == "train":
                train(p)
            elif stage == "verify":
                verify(p)
            else:
                from . import phase102_analysis
                getattr(phase102_analysis, stage)(p)


if __name__ == "__main__":
    main()
