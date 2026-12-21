"""Isolated timing and diagnostic replays. Never write back to a pilot model."""
from time import perf_counter

import numpy as np
import torch

from .afterstate import (AfterTrainer, CHANNELS, OrderObservation, Scorer, candidates,
                         evaluate_branches, select_next, teacher, value_loss)
from .phase101 import ROOT, SEED, PLAN, STAGES, load, episode
from .phase100 import guard
from .protocol import load_protocol
from .training import resources, write_json
from .phase3 import read


def cpu_us(operation, n=300):
    for _ in range(5):
        operation()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(n):
        operation()
    torch.cuda.synchronize()
    return 1e6*(perf_counter()-start)/n


def graph_us(operation):
    """GPU event interval for warmed standalone Graph replays, not Python enqueue time."""
    n = PLAN["profile_iterations"]
    for _ in range(5):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = operation()
    for _ in range(5):
        graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(n):
        graph.replay()
    end.record()
    end.synchronize()
    del result
    return start.elapsed_time(end)*1000/n


def timed(method):
    t = AfterTrainer(method, SEED)
    t.restore(ROOT/method/"checkpoints/step-0200000.pt")
    buf = t.buffer
    sample = buf.sample(np.random.default_rng(SEED), 64, "cuda")
    decoded = buf.decode(sample)
    channels = t.channels
    z = decoded[0][:, :channels]
    x, r, done = buf.next_candidates(decoded, sample, channels)
    valid = sample[:, 207] == 0
    with torch.no_grad():
        online = t.online(x.flatten(0,1)).view(-1,3)
        chosen = select_next(r, done, online)
        selected = x.gather(1,chosen[:,:,None,None,None].expand(-1,1,channels,20,20)).squeeze(1)
        y = teacher(r, done, chosen, t.target(selected))
        forward_online = graph_us(lambda: t.online(x.flatten(0,1)))
        forward_target = graph_us(lambda: t.target(selected))
        decode = graph_us(lambda: buf.decode(sample))
        expansion = graph_us(lambda: buf.next_candidates(decoded, sample, channels))
    # Backward on one retained graph. Reuse no gradients in the saved optimizer.
    loss = value_loss(t.online(z), y, valid)
    def backward():
        t.optimizer.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        return torch.nn.utils.clip_grad_norm_(t.online.parameters(), 10.)
    back = graph_us(backward)
    forward_current = graph_us(lambda: t.online(z))
    # Benchmark a private Adam clone with fixed gradients. No learner counters or files change.
    params = [torch.nn.Parameter(p.detach().clone()) for p in t.online.parameters()]
    for copy, src in zip(params, t.online.parameters(), strict=True):
        copy.grad = src.grad.clone()
    scratch = torch.optim.Adam(params, lr=t.config["learning_rate"], fused=True, capturable=True)
    optimizer = graph_us(scratch.step)
    obs = t.obs
    hunger = t.env.unwrapped._game.steps_without_food
    bs = candidates(obs, hunger)
    scorer = Scorer(t.online, "cuda")
    generate = cpu_us(lambda: candidates(obs, hunger))
    infer = cpu_us(lambda: scorer.infer(bs))
    single = cpu_us(lambda: evaluate_branches(bs, scorer.infer(bs)))
    greedy = cpu_us(lambda: t.greedy(obs))
    small = torch.from_numpy(np.stack([b.planes[:channels] for b in bs])).cuda()
    with torch.no_grad():
        three = graph_us(lambda: t.online(small))
        batch = t.online(small)
        separate = torch.cat([t.online(z[None]) for z in small])
        torch.testing.assert_close(batch, separate, atol=1e-5, rtol=1e-5)
    t.env.close()
    return dict(method=method, generate=generate, infer_host=infer, infer_select=single, greedy=greedy,
                infer_gpu=three, decode=decode, expand=expansion, online192=forward_online,
                target64=forward_target, current64=forward_current, backward_clip=back,
                optimizer=optimizer, batch_error=float((batch-separate).abs().max()),
                bytes=buf.data.nbytes, **resources("cuda"))


@torch.no_grad()
def diagnostic(p, method, step):
    """Identical three-image forward shapes for real and altered inputs, action unchanged."""
    model = load(method, step)
    scorer = Scorer(model, "cuda")
    hidden = []
    hook = model[-2].register_forward_hook(lambda m, args, out: hidden.append(out))
    count = active = total = changed = available = 0
    delta = 0.
    rows = read(ROOT/method/f"dev-{step}.json")["rows"]
    with OrderObservation(load_protocol().make_env()) as env:
        for row in rows:
            guard(p)
            obs, _ = env.reset(seed=row["seed"])
            for i, a in enumerate(row["actions"]):
                if i % PLAN["probe_interval"] == 0:
                    bs = candidates(obs, env.unwrapped._game.steps_without_food)
                    u = scorer.infer(bs)
                    q = evaluate_branches(bs, u)
                    assert int(q.argmax()) == a
                    used = [j for j,b in enumerate(bs) if not b.terminated]
                    count += 1
                    active += int((hidden[-1][used] > 0).sum())
                    total += len(used)*128
                    if method == "AS2":
                        for b in bs:
                            b.planes[7].fill(0)
                        altered = scorer.infer(bs)
                        changed += int(evaluate_branches(bs, altered).argmax() != a)
                        delta += float(np.abs(u[used]-altered[used]).sum())
                        available += len(used)
                obs, _, _, _, info = env.step(a)
            assert info["food_eaten"] == row["food_eaten"] and info["end_reason"] == row["end_reason"]
    hook.remove()
    return dict(method=method, step=step, n=count, positive=active/total,
                order_norm=float(model[0].weight[:,7].norm()) if method=="AS2" else None,
                changed_zero=changed if available else None, fraction_zero=changed/count if available else None,
                u_mae=delta/available if available else None)


def profile(p):
    p.stage("aggregation",detail="独立 CUDA 計測・保存済み軌跡の診断")
    results, probes = [], []
    for method in CHANNELS:
        guard(p, 800)
        p.update(trial=method, detail=f"{method} 単独 GPU イベント測定")
        results.append(timed(method))
        print(results[-1], flush=True)
        for step in STAGES:
            p.update(detail=f"{method} {step:,} 活性率・入力診断")
            probes.append(diagnostic(p,method,step))
    write_json(ROOT/"profile.json",results)
    write_json(ROOT/"probes.json",probes)
    p.stage("evaluation",detail="参考値 U=0・開発50件を別集計")
    with OrderObservation(load_protocol().make_env()) as env:
        rows = []
        for seed in load_protocol().seeds("development"):
            guard(p)
            rows.append(episode(env, seed, None)[0])
    write_json(ROOT/"immediate.json", dict(rows=rows))
    p.wait("詳細計測・比較完了", "表・グラフと代表例へ")
