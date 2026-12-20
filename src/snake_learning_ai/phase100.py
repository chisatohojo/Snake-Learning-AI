"""Phase 10.0: change one input plane, keep the pre-move DDQN objective."""
import argparse
from pathlib import Path
from time import perf_counter, sleep, time

import numpy as np
import torch

from .cnn import cnn_network
from .diagnostics import records
from .order import OrderObservation, OrderTrainer, SEEDS, config_for, settings
from .phase3 import configure, load_state, read, save_model, verified_checkpoint
from .phase63_probe import classify, distribution
from .phase90 import same_state
from .progress import Progress
from .protocol import load_protocol
from .training import evaluate, memory, resources, write_json

ROOT = Path("outputs/phase10_0")
PUBLIC = Path("docs/phase10_0-results")
PLAN = read(Path(__file__).with_name("configs") / "phase100.json")
LIMIT = PLAN["steps"]
NAMES = {"Order-"+k: seed for k, seed in SEEDS.items()}


def guard(p, extra=0):
    threshold = PLAN["reserve_mib"] + PLAN["saving_margin_mib"] + extra
    previous = p.state.copy()
    low = memory().get("commit_free_mib", 1e9)
    if low < threshold:
        p.wait("コミット残量低下・次の処理前に待機", f"残量 {threshold} MiB 以上で自動再開")
        while memory().get("commit_free_mib", 1e9) < threshold:
            sleep(5)
        p.stage(previous["stage"], detail=previous.get("detail"))
    return low


def bank():
    protocol = load_protocol()
    straight, diverse = [], []
    with OrderObservation(protocol.make_env()) as env:
        for seed, row in zip(protocol.seeds("development"), records("Wide-A", "development"), strict=True):
            assert seed == row["seed"]
            obs, _ = env.reset(seed=seed)
            for _ in range(10):
                straight.append(obs)
                obs = env.step(0)[0]
            indices = set(np.linspace(0, len(row["actions"])-1, 10, dtype=int))
            obs, _ = env.reset(seed=seed)
            for step, action in enumerate(row["actions"]):
                if step in indices:
                    diverse.append(obs)
                obs = env.step(action)[0]
    x = np.stack(straight+diverse)
    np.testing.assert_array_equal(x[:, :7], np.load("outputs/phase6_3/banks.npy"))
    return torch.from_numpy(x).cuda()


@torch.no_grad()
def probe(t, x):
    hidden = t.online[:-1](x)
    q = t.online[-1](hidden)
    layer = t.online[0].weight
    return dict(step=t.steps, q=distribution(q), variance=float(q.var(0, unbiased=False).mean()),
                actions=np.bincount(q.argmax(1).cpu(), minlength=3).tolist(),
                active=float((hidden > 0).float().mean()), order_norm=float(layer[:, 7].norm()),
                order_grad=float(layer.grad[:, 7].norm()) if layer.grad is not None else None,
                **classify(hidden, q))


@torch.no_grad()
def initial(t, x):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(t.seed)
        base = cnn_network(config_for("C")).cuda()
    assert sum(v.numel() for v in base.parameters()) == 244355
    assert sum(v.numel() for v in t.online.parameters()) == 244643
    for k, w in t.online.state_dict().items():
        if k == "0.weight":
            assert not w[:, 7].count_nonzero()
            w = w[:, :7]
        torch.testing.assert_close(w, base.state_dict()[k], rtol=0, atol=0)
    a, b = base(x[:, :7].contiguous()), t.online(x)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    return (a-b).abs().max().item()


def design():
    return dict(plan=PLAN, config=settings(), protocol=load_protocol().settings,
                torch=str(torch.__version__), device=torch.cuda.get_device_name())


def pilot(p):
    p.stage("pilot", method="O2-Order DDQN", detail="初期重み・復元・速度検証",
            total_transitions=5*LIMIT, transitions=0, total_trials=5, total_evaluations=4000)
    guard(p, 1800)
    x = bank()
    folder = ROOT/"pilot"
    folder.mkdir(exist_ok=True)
    assert list(NAMES.values()) == PLAN["training_seeds"]
    diffs = {n: initial(OrderTrainer(seed), x) for n, seed in NAMES.items()}
    seed = PLAN["pilot"]
    t = OrderTrainer(seed)
    t.advance(11000)
    guard(p, 256)
    encoded = t.buffer.encode_seconds
    start = perf_counter()
    _, metrics = t.advance(15000)
    duration = perf_counter()-start
    encode = (t.buffer.encode_seconds-encoded)/4000
    batch = t.buffer.sample(np.random.default_rng(0), 64, "cuda")
    t.buffer.tensors(batch)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(200):
        t.buffer.tensors(batch)
    torch.cuda.synchronize()
    decode = (perf_counter()-start)/200
    diag = probe(t, x)
    assert diag["order_grad"] > 0 and diag["order_norm"] > 0
    start = perf_counter()
    verified_checkpoint(t, folder, {})
    save_s = perf_counter()-start
    # Also time a full-capacity snapshot using pilot rows only.
    t.buffer.data[15000:] = t.buffer.data[0]
    t.buffer.total = 200000
    start = perf_counter()
    verified_checkpoint(t, folder/"size-only", {"synthetic": True})
    full_s = perf_counter()-start
    t.buffer.total = 15000
    t.buffer.data[15000:] = 0
    baseline = t.advance(15400)
    t.save(folder/"continuous.pt")
    reloaded = OrderTrainer(seed)
    reloaded.restore(folder/"step-0015000.pt")
    assert baseline == reloaded.advance(15400)
    reloaded.save(folder/"restored.pt")
    same_state(load_state(folder/"continuous.pt"), load_state(folder/"restored.pt"))
    result = dict(initial_max_abs=diffs, probe=diag, speed=4000/duration, update_rate=len(metrics)/duration,
                  encode_us=1e6*encode, decode_us=1e6*decode, buffer_bytes=t.buffer.data.nbytes,
                  checkpoint_s=save_s, full_save_s=full_s, exact=True, **resources("cuda"))
    write_json(ROOT/"pilot.json", result)
    write_json(ROOT/"design.json", design())
    print(result, flush=True)
    p.wait("初期値・保存復元を確認", "正式試行の開始")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "train", "verify", "fixed", "report", "replay"])
    stage = parser.parse_args().stage
    with Progress(ROOT, "10.0", resume=(ROOT/"status.json").exists()) as p:
        guard(p, 1800)
        with configure("cuda", 1):
            if stage == "pilot":
                pilot(p)
                return
            if read(ROOT/"design.json") != design():
                raise ValueError("Experiment configuration mismatch")
            dispatch(p, stage)


def development(p, t, name, folder, index):
    target = folder/f"development-{t.steps}.json"
    offset = index*500+(t.steps//100000-1)*50
    p.stage("evaluation", evaluated=offset, detail=f"開発評価 {name} / {t.steps:,}・固定 0/1500")
    if not target.exists():
        rows, _ = evaluate(t, name, t.protocol.seeds("development"), progress=p)
        write_json(target, rows)
    rows = read(target)
    assert [r["seed"] for r in rows] == list(t.protocol.seeds("development"))
    score = sum(r["food_eaten"] for r in rows)/50
    p.update(evaluated=offset+50, latest_score=score)
    print(name, t.steps, score, flush=True)


def train_one(p, bank_x, name, seed, index):
    guard(p, 600)
    folder = ROOT/name
    folder.mkdir(exist_ok=True)
    checkpoints = folder/"checkpoints"
    t = OrderTrainer(seed)
    diff = initial(t, bank_x)
    generations = sorted(checkpoints.glob("step-*.json"))
    if generations:
        path = generations[-1].with_suffix(".pt")
        t.restore(path)
        assert t.steps == read(generations[-1])["step"]
        p.update(checkpoint=str(path))
    else:
        write_json(folder/"initial.json", dict(max_error=diff, **probe(t, bank_x)))
    p.update(trial=name, seed=seed, done_trials=index, evaluated=index*500+(t.steps//100000)*50)
    if t.steps and t.steps % 100000 == 0:
        development(p, t, name, folder, index)
    while t.steps < LIMIT:
        p.training(name, seed, completed_steps=index*LIMIT, steps=t.steps, budget=LIMIT,
                   updates=t.updates, detail=f"開発 {p.state['evaluated']}/2500・固定 0/1500")
        episodes, metrics = [], []
        elapsed = 0
        minimum = 1e9
        for _ in range(20):
            minimum = min(minimum, guard(p, 256))
            start = perf_counter()
            finished, loss = t.advance(t.steps+500, progress=p)
            elapsed += perf_counter()-start
            episodes.extend(finished)
            metrics.extend(loss)
        step = t.steps
        assert t.updates == (step-10000)//4+1
        guard(p, 256)
        p.stage("saving", detail=f"{name} / {step:,}・完全保存検証")
        log = dict(name=name, seed=seed, step=step, updates=t.updates, seconds=elapsed,
                   speed=10000/elapsed, min_commit_mib=minimum,
                   mean=np.mean(metrics, axis=0).tolist(), peak=np.max(np.abs(metrics), axis=0).tolist(),
                   **resources("cuda"))
        if step % 100000 == 0:
            log["probe"] = probe(t, bank_x)
            save_model(folder/"models", name, step, seed, t.config, t.online)
        write_json(folder/f"episodes-{step}.json", episodes)
        before = perf_counter()
        write_json(folder/f"log-{step}.json", log)
        verified_checkpoint(t, checkpoints, log)
        log["save_s"] = perf_counter()-before
        write_json(folder/f"log-{step}.json", log)
        p.update(checkpoint=str(checkpoints/f"step-{step:07d}.pt"))
        if step % 100000 == 0:
            guard(p, 256)
            development(p, t, name, folder, index)
    assert t.updates == 247501
    write_json(folder/"finished.json", dict(steps=t.steps, updates=t.updates, end=time()))
    t.env.close()
    p.update(done_trials=index+1)


def train(p):
    if not (ROOT/"start.json").exists():
        write_json(ROOT/"start.json", dict(start=time()))
    x = bank()
    p.update(method="O2-Order DDQN", total_transitions=5000000, total_trials=5, total_evaluations=4000)
    for index, (name, seed) in enumerate(NAMES.items()):
        if not (ROOT/name/"finished.json").exists():
            train_one(p, x, name, seed, index)
    p.stage("trained", detail="開発 2500/2500・固定評価と検証は未完了")


def verify(p):
    p.stage("test", detail="99万→100万 再計算")
    for name, seed in NAMES.items():
        guard(p, 600)
        p.update(trial=name, seed=seed, detail=f"{name} 99万→100万 完全一致検証")
        folder = ROOT/name
        t = OrderTrainer(seed)
        t.restore(folder/"checkpoints/step-0990000.pt")
        rows = []
        for _ in range(20):
            guard(p, 256)
            rows.extend(t.advance(t.steps+500)[0])
        assert rows == read(folder/"episodes-1000000.json")
        guard(p, 512)
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/"verified.pt"
            t.save(path)
            same_state(load_state(path), load_state(folder/"checkpoints/step-1000000.pt"))
        assert t.steps == LIMIT and t.updates == 247501
        torch.testing.assert_close(t.online.state_dict(), load_state(folder/"models/model-1000000.pt")["online"],
                                   check_device=False, rtol=0, atol=0)
        t.env.close()
        del t
        write_json(folder/"verification.json", dict(exact=True, start=990000, stop=LIMIT))
        print(name, "exact", flush=True)


def dispatch(p, stage):
    if stage == "train":
        train(p)
    elif stage == "verify":
        verify(p)
    elif stage == "fixed":
        from .phase100_eval import fixed
        fixed(p)
    elif stage == "report":
        from .phase100_report import publish
        publish(p)
    else:
        from .phase100_media import publish
        publish(p)


if __name__ == "__main__":
    main()
