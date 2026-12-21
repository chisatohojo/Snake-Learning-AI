"""Run only the predeclared 2 x 200k afterstate pilot and its development diagnostics."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

import numpy as np
import torch

from .afterstate import (AfterTrainer, CHANNELS, GAMMA, OrderObservation, Scorer, candidates,
                         evaluate_branches, settings)
from .cnn import cnn_network
from .dqn import epsilon
from .phase3 import configure, load_state, read, save_model, verified_checkpoint
from .phase4 import SEEDS
from .phase90 import same_state
from .phase100 import guard
from .progress import Progress
from .protocol import load_protocol
from .training import resources, write_json

PLAN = read(Path(__file__).with_name("configs")/"phase101.json")
ROOT = Path("outputs/phase10_1")
PUBLIC = Path("docs/phase10_1-results")
SEED = PLAN["seed"]
LIMIT = PLAN["limit"]
STAGES = PLAN["models"]


def model_path(method, step):
    return ROOT/method/"models"/f"model-{step:07d}.pt"


def load(method, step, device="cuda"):
    saved = load_state(model_path(method, step))
    assert (saved["name"], saved["seed"], saved["transition"], saved["config"]) == (
        method, SEED, step, settings(method, SEED))
    net = cnn_network(saved["config"])
    net.load_state_dict(saved["online"])
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def check_initial():
    nets, diff = [], {}
    with OrderObservation(load_protocol().make_env()) as env:
        obs = env.reset(seed=PLAN["trace_seed"])[0]
        batch = torch.tensor(np.stack([b.planes for b in candidates(obs, 0)]), device="cuda")
    for method, channels in CHANNELS.items():
        t = AfterTrainer(method, SEED)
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


def episode(env, seed, scorer, capture=False):
    obs, _ = env.reset(seed=seed)
    game = env.unwrapped._game
    seen, frames, actions = set(), [], []
    counts = Counter()
    loop = False
    while True:
        food = int(obs[2].argmax())
        state = tuple(game.snake), game.direction, food
        loop |= state in seen
        seen.add(state)
        bs = candidates(obs, game.steps_without_food)
        u = scorer.infer(bs) if scorer else np.zeros(3, np.float32)
        q = evaluate_branches(bs, u)
        if not np.isfinite(q).all():
            raise FloatingPointError("Invalid candidate value")
        a = int(q.argmax())
        rewards = [b.reward for b in bs]
        best_r = int(np.argmax(rewards))
        counts.update(food_available=int(1 in rewards), changed=int(a != best_r),
                      sacrifices=int(rewards[a] < rewards[best_r]),
                      tie_changed=int(a != best_r and rewards[a] == rewards[best_r]),
                      avoidable=int(rewards[a] == -1 and max(rewards)>-1),
                      forced=int(max(rewards)==-1), selected_q=float(q[a]))
        for i, b in enumerate(bs):
            counts["q_sum"] += float(q[i])
            counts["q_sq"] += float(q[i])**2
            if not b.terminated:
                counts["n_u"] += 1
                counts["u_sum"] += float(u[i])
                counts["u_sq"] += float(u[i])**2
        if capture:
            body = [y*20+x for x,y in game.snake]
            frames.append(dict(body=body, food=food, direction=game.direction, action=a,
                               branches=[dict(body=body if b.reward==-1 else
                                              [int(b.planes[0].argmax())]+(body if b.reward else body[:-1]),
                                              food=None if b.reward==1 else food,
                                              direction=int(b.planes[3:7,0,0].argmax()), r=b.reward,
                                              u=None if b.terminated else float(u[i]),
                                              future=0. if b.terminated else float(GAMMA*u[i]),
                                              q=float(q[i]), reason=b.reason) for i,b in enumerate(bs)]))
        actions.append(a)
        obs, reward, end, cut, info = env.step(a)
        chosen = bs[a]
        assert (reward, end, cut, info["steps_without_food"]) == (
            chosen.reward, chosen.terminated, chosen.truncated, chosen.hunger)
        if end or cut:
            break
    return dict(**info, loop=loop, actions=actions, counts=dict(counts)), frames


def stage_eval(p, t, method, index):
    folder = ROOT/method
    path = folder/f"dev-{t.steps}.json"
    offset = index*350 + STAGES.index(t.steps)*50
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
    t = AfterTrainer(method, SEED)
    previous = sorted(checkpoints.glob("step-*.json"))
    if previous:
        t.restore(previous[-1].with_suffix(".pt"))
        assert t.steps == read(previous[-1])["step"]
        p.update(checkpoint=str(previous[-1].with_suffix(".pt")))
    else:
        guard(p, 384)
        save_model(folder/"models", method, 0, SEED, t.config, t.online)
    p.update(trial=method, seed=SEED, done_trials=index, method=method+" DDQN pilot",
             transitions=index*LIMIT+t.steps, trial_steps=t.steps, trial_total=LIMIT)
    if t.steps in STAGES:
        stage_eval(p, t, method, index)
    while t.steps < LIMIT:
        p.training(method, SEED, completed_steps=index*LIMIT, steps=t.steps, budget=LIMIT,
                   updates=t.updates, detail=f"{method} / 3 候補一括評価")
        elapsed = 0.
        minimum = 1e9
        losses, episodes = [], []
        prev = t.checkpoint_extra()
        encoded = t.buffer.encode_seconds
        for _ in range(20):
            minimum = min(minimum, guard(p, 256))
            start = perf_counter()
            done, metrics = t.advance(t.steps+500, progress=p)
            elapsed += perf_counter()-start
            episodes.extend(done)
            losses.extend(v for v in metrics if v is not None)
            p.update(detail=f"選択候補 {3*t.greedy.calls:,} ・ 教師候補 {3*64*t.updates:,} ・ 開発 {p.state['evaluated']}/700")
        guard(p, 384)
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
            save_model(folder/"models",method,step,SEED,t.config,t.online)
        verified_checkpoint(t,checkpoints,log)
        log["save_s"] = perf_counter()-before
        write_json(folder/f"log-{step}.json",log)
        p.update(checkpoint=str(checkpoints/f"step-{step:07d}.pt"))
        if step in STAGES:
            stage_eval(p,t,method,index)
    assert t.steps == LIMIT and t.updates+t.skipped == 47501
    write_json(folder/"finished.json", dict(steps=t.steps, updates=t.updates, end=time(),
                                            **t.checkpoint_extra()))
    p.update(done_trials=index+1)
    t.env.close()


def train(p):
    assert SEED not in SEEDS.values() and CHANNELS == PLAN["methods"]
    assert LIMIT == 200000 and STAGES == [0,10000,20000,50000,100000,150000,200000]
    p.stage("pilot",detail="初期値・個別推論と一括推論", total_transitions=2*LIMIT,
            total_trials=2,total_evaluations=700)
    metadata = dict(plan=PLAN, settings=[settings(m,SEED) for m in CHANNELS],
                    protocol=load_protocol().settings, device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), initial=check_initial())
    assert "3050" in metadata["device"]
    if (ROOT/"design.json").exists():
        assert read(ROOT/"design.json") == metadata
    else:
        write_json(ROOT/"design.json", metadata)
        write_json(ROOT/"start.json", dict(start=time()))
    for i,method in enumerate(CHANNELS):
        if not (ROOT/method/"finished.json").exists():
            guard(p, 600)
            train_one(p, method, i)
    p.stage("trained", detail="パイロット40万遷移 / 700件完了・復元と計測へ")


@torch.no_grad()
def audit_replay(t):
    """Cross-check stored transitions on both devices, oversampling food draws."""
    records = t.buffer.data
    indices = np.unique(np.concatenate((
        np.linspace(0,t.steps-1,512,dtype=int), np.flatnonzero(records[:,206]==1)[:128],
        np.flatnonzero(records[:,208])[:32])))
    checked = 0
    for start in range(0,len(indices),64):
        batch = torch.from_numpy(records[indices[start:start+64]])
        actual = t.buffer.tensors(batch.cuda())
        local = t.buffer.tensors(batch)
        torch.testing.assert_close(actual, local, check_device=False, rtol=0, atol=0)
        z, possible, rewards, endings = local
        for i, row in enumerate(batch.numpy()):
            if row[207]:
                continue
            obs = z[i].numpy().copy()
            apple = int(row[101]) + 256*int(row[102])
            if row[206] == 1:
                assert not obs[2].any()
            else:
                assert obs[2].flat[apple] == 1
            obs[2].flat[apple] = 1
            for a, branch in enumerate(candidates(obs, int(row[203])+256*int(row[204]))):
                np.testing.assert_array_equal(possible[i,a], branch.planes)
                assert (rewards[i,a].item(), endings[i,a].item()) == (branch.reward, branch.terminated)
                checked += 1
    return dict(rows=len(indices), candidates=checked)


def verify(p):
    for method in CHANNELS:
        p.stage("test", trial=method, detail="19万→20万・乱数と完全状態の再計算")
        guard(p, 600)
        folder = ROOT/method
        t = AfterTrainer(method, SEED)
        t.restore(folder/"checkpoints/step-0190000.pt")
        rows = []
        for _ in range(20):
            guard(p, 256)
            rows.extend(t.advance(t.steps+500)[0])
        assert rows == read(folder/"train-200000.json")
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/"recomputed.pt"
            t.save(path)
            same_state(load_state(path),load_state(folder/"checkpoints/step-0200000.pt"))
        other = AfterTrainer(method, SEED)
        other.restore(folder/"checkpoints/step-0200000.pt")
        np.testing.assert_array_equal(t.obs, other.obs)
        g, h = t.env.unwrapped._game, other.env.unwrapped._game
        assert (g.info(), g.snake, g.direction, g.rng.bit_generator.state) == (
            h.info(), h.snake, h.direction, h.rng.bit_generator.state)
        torch.testing.assert_close(t.online.state_dict(),load_state(model_path(method,LIMIT))["online"],
                                   rtol=0,atol=0,check_device=False)
        write_json(folder/"verified.json",dict(start=190000, step=t.steps, exact=True,
                                               replay=audit_replay(t)))
        print(method,"exact", flush=True)
        t.env.close()
        other.env.close()
        del t, other


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train","verify","profile","report","replay"])
    stage = parser.parse_args().stage
    with Progress(ROOT,"10.1",resume=(ROOT/"status.json").exists()) as p:
        guard(p, 1800)
        with configure("cuda",1):
            if stage == "train":
                train(p)
            elif stage == "verify":
                verify(p)
            elif stage == "profile":
                from .phase101_profile import profile
                profile(p)
            else:
                from .phase101_report import publish, replay
                (publish if stage=="report" else replay)(p)


if __name__ == "__main__":
    main()
