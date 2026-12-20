"""Read-only diagnostics. No auxiliary score enters the action-selection path."""
import gzip
import json
import os
from time import time

import numpy as np
import torch

from .diagnostics import COLLISIONS
from .phase3 import read
from .phase51_analysis import check_reference
from .phase63_media import Capture, record
from .phase902 import episode
from .phase903 import ROOT, END, NAMES, SEEDS, agent, available, weights
from .protocol import load_protocol
from .training import resources, write_json


@torch.no_grad()
def risks(model, values):
    hidden = torch.as_tensor(values, device=model.device)
    return torch.stack([layer(hidden) for layer in model.heads], dim=1).sigmoid().cpu().numpy()


def target(steps, end, horizon):
    if steps >= horizon or end in COLLISIONS or end == "board_filled":
        return int(end in COLLISIONS and steps <= horizon)
    return None


def development(p, model, index):
    name = model.name
    folder = weights(name, END).parents[1]
    expected = read(folder/f"development-{END}"/"episodes.json")
    seeds = list(load_protocol().seeds("development"))
    if [r["seed"] for r in expected] != seeds:
        raise ValueError("Wrong diagnostic population")
    chunks = []
    for j, ref in enumerate(expected):
        p.update(detail=f"通常状態を含む全手の診断 {index*50+j+1}/250")
        row, vectors = record(model, ref["seed"])
        check_reference(row, ref)
        pred = risks(model, vectors)
        actions = np.asarray(row["actions"])
        n = len(actions)
        q = np.asarray(row["q"])
        if not np.array_equal(q.argmax(1), actions):
            raise ValueError("Expected greedy development actions")
        choices = pred[np.arange(n), :, actions]
        chunks.append(np.column_stack((np.full(n, row["seed"]), np.arange(n, 0, -1),
                                       np.full(n, row["end_reason"] in COLLISIONS),
                                       np.full(n, row["won"]), actions, choices,
                                       q.max(1), pred.argmin(2) == actions[:, None])))
    np.savez_compressed(ROOT/"diagnostics"/f"{name}.npz", states=np.concatenate(chunks))


def branch(p, model, index, rows):
    name = model.name
    refs = [r for r in rows if r["condition"] == "P2" and r["policy"] == name and r["evaluation"] == "M0"]
    if [r["seed"] for r in refs] != list(load_protocol().seeds("comparison")):
        raise ValueError("Wrong branch seeds")
    path = ROOT/"branches"/f"{name}.jsonl.gz"
    tmp = path.with_suffix(".tmp")
    capture = model.greedy = Capture(model.online, model.device)
    points = hits = 0
    try:
        with model.wrapper(model.protocol.make_env()) as env, gzip.open(tmp, "wt", encoding="utf8") as f:
            for i, ref in enumerate(refs):
                count = index*100+i+1
                if not available(p):
                    return None
                capture.values.clear()
                ep = episode(model, env, ref)
                if ep["points"]:
                    hits += 1
                    vectors = np.stack([capture.values[r["steps"]] for r in ep["points"]])
                    last = model.online[-1]
                    q = vectors @ last.weight.cpu().numpy().T+last.bias.cpu().numpy()
                    np.testing.assert_allclose(q, [r["q"] for r in ep["points"]], atol=2e-5, rtol=1e-5)
                    for point, prob in zip(ep["points"], risks(model, vectors), strict=True):
                        point["risk"] = prob.tolist()
                        points += 1
                f.write(json.dumps(ep, separators=(",", ":"), allow_nan=False)+"\n")
                p.update(counterfactual=count, method=f"P2 反実仮想 {count}/500",
                         detail=f"{name} · 全行動の予測値と実際の生存を照合")
    finally:
        capture.handle.remove()
    os.replace(tmp, path)
    return dict(collisions=hits, decisions=points, branches=points*3)


def stream():
    for name in NAMES:
        with gzip.open(ROOT/"branches"/f"{name}.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                yield json.loads(line)


def analyze(p, mode):
    start = time()
    folder = ROOT/("branches" if mode == "branch" else "diagnostics")
    folder.mkdir(exist_ok=True)
    rows = read(ROOT/"episodes.json") if mode == "branch" else []
    usage = []
    for i, name in enumerate(NAMES):
        if not available(p):
            return
        p.stage("aggregation", trial=name, seed=SEEDS[name[-1]], method="P2 · 衝突確率の検証")
        model = agent(name, "cuda", END)
        if mode == "branch":
            result = branch(p, model, i, rows)
            if result is None:
                return
        else:
            development(p, model, i)
            result = dict(episodes=50)
        usage.append(dict(name=name, **result, **resources("cuda")))
        print(name, result, flush=True)
        del model
    write_json(folder/"summary.json", dict(seconds=time()-start, trials=usage))
    p.wait("衝突診断完了", "次の分析工程へ")
