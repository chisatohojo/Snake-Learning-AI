"""Frozen models. Replay-based spatial analysis and off-policy input probes."""
from collections import Counter, defaultdict
from time import time
from types import SimpleNamespace

import numpy as np
import torch

from .cnn import CNNInference, cnn_network
from .diagnostics import trace
from .observations import BoardObservation
from .order import OrderObservation, SEEDS, settings
from .phase3 import load_state, read
from .phase4 import config_for, model_path
from .phase43 import Decisions, MODES
from .phase52_analysis import describe, validate_rows
from .phase90_eval import archive
from .phase906_space import band, cell, static
from .phase100 import LIMIT, NAMES, ROOT, guard
from .protocol import load_protocol
from .training import write_json


def load(name, step=LIMIT, device="cuda"):
    order = name.startswith("Order-")
    source = ROOT/name/"models"/f"model-{step:07d}.pt" if order else model_path(name, step)
    state = load_state(source)
    cfg = settings() if order else config_for("C")
    assert (state["name"], state["transition"], state["seed"], state["config"]) == (
        name, step, SEEDS[name[-1]], cfg)
    model = cnn_network(cfg)
    model.load_state_dict(state["online"])
    model.to(device).eval().requires_grad_(False)
    return SimpleNamespace(name=name, device=device, steps=step, seed=state["seed"],
                           protocol=load_protocol(), online=model, greedy=CNNInference(model, device),
                           wrapper=OrderObservation if order else BoardObservation)


def play(agent, env, seed, mode):
    choices = Decisions(mode)
    # M1 must never receive the order plane, even when inferring with O2-Order.
    def select(obs, raw, q, game):
        return choices(obs[:7], raw, q, game)
    row = trace(agent, env, seed, decision=select)
    return dict(row, masks=choices.masks, counts=choices.counts, mode=mode)


def exposure(states, end, *, bucket=band):
    """Attribute losses to the first disconnected pre-action state, including growth."""
    by_length = defaultdict(Counter)
    hit = end.endswith("_collision")
    for i, state in enumerate(states):
        counts = by_length[bucket(state["length"])]
        lost = i > 0 and states[i-1]["tail"] and not state["tail"]
        ate = i > 0 and states[i-1]["length"] < state["length"]
        counts.update(steps=1, tail=int(state["tail"]), split=int(state["split"]),
                      free=state["free"], lost=int(lost), ate=int(ate),
                      eat_lost=int(ate and lost), eat_trap=int(ate and not state["safe"]))
        if lost:
            remaining = len(states)-i
            for h in (10, 50):
                counts[f"valid{h}"] += int(end != "no_food_limit" or remaining >= h)
                counts[f"hit{h}"] += int(hit and remaining <= h)
        if hit and i == len(states)-1:
            counts["avoidable" if state["safe"] else "forced"] += 1
            counts["recent_trap"] += int(not state["safe"] and state["hunger"] <= 5
                                         and state["length"] > 3)
    return by_length


def space(game, obs):
    body = tuple(map(cell, game.snake))
    point = static(body, game.direction, int(obs[2].argmax()))
    return dict(length=len(body), hunger=game.steps_without_food,
                **{k: point[k] for k in ("tail", "split", "free", "safe")})


def diagnose(row, env):
    obs, _ = env.reset(seed=row["seed"])
    game = env.unwrapped._game
    states, visited = [], set()
    loop = False
    for action in row["actions"]:
        state = (tuple(game.snake), game.direction, int(obs[2].argmax()))
        loop |= state in visited
        visited.add(state)
        states.append(space(game, obs))
        obs, _, _, _, info = env.step(action)
    assert info["end_reason"] == row["end_reason"] and info["food_eaten"] == row["food_eaten"]
    return loop, exposure(states, info["end_reason"])


@torch.inference_mode()
def ablate(agent, actions, p):
    """Read-only diagnostic after evaluation. No altered inputs in the trajectory generator."""
    counts = [Counter(), Counter()]
    original_agree = 0
    with OrderObservation(agent.protocol.make_env()) as env:
        for seed, moves in actions.items():
            guard(p)
            obs, _ = env.reset(seed=int(seed))
            batch = []
            for i, action in enumerate(moves):
                batch.append(obs)
                obs = env.step(action)[0]
                if len(batch) == 128 or i == len(moves)-1:
                    x = torch.from_numpy(np.stack(batch)).to(agent.device)
                    q = agent.online(x)
                    raw = q.argmax(1).tolist()
                    original_agree += sum(a == b for a, b in zip(raw, moves[i-len(batch)+1:i+1], strict=True))
                    for j, inputs in enumerate(variants(x)):
                        other = agent.online(inputs)
                        counts[j].update(n=len(batch), same=int((other.argmax(1) == q.argmax(1)).sum()),
                                         abs_total=float((other-q).abs().sum()))
                    batch.clear()
    return [dict(name=agent.name, variant=v, n=c["n"], same=c["same"], agreement=c["same"]/c["n"],
                 q_mae=c["abs_total"]/(3*c["n"]), batched_vs_online=original_agree/c["n"],
                 weight_norm=float(agent.online[0].weight[:, 7].norm()))
            for v, c in zip(("zero", "reverse"), counts, strict=True)]


def variants(x):
    z = x.clone()
    z[:, 7].zero_()
    yield z
    # Reverse the integer indices, then normalize once (avoid cancellation).
    rank = (400*x[:, 7]).round()
    length = rank.amax((1, 2), keepdim=True)
    r = x.clone()
    r[:, 7] = torch.where(rank > 0, length+1-rank, 0)/400
    yield r


def run_model(p, name, index, verify=False):
    base = name.startswith("Wide-")
    agent = load(name)
    seeds = list(agent.protocol.seeds("comparison"))
    assert seeds == list(range(2000000, 2000100))
    folder = ROOT/"fixed"/name
    folder.mkdir(exist_ok=True, parents=True)
    ref = archive(name, LIMIT, seeds) if base else read(folder/"episodes.json") if verify else None
    offset = 2500+index*300
    label = "旧結果と退路再生照合" if base else "固定再現" if verify else "固定評価"
    p.stage("test" if base or verify else "evaluation", evaluated=4000 if base or verify else offset,
            trial=name, seed=agent.seed, detail=f"{label} {name}")
    rows, bands, actions = [], [], {}
    started = time()
    with agent.wrapper(agent.protocol.make_env()) as env, BoardObservation(agent.protocol.make_env()) as replay:
        for seed in seeds:
            guard(p)
            for mode in MODES:
                row = play(agent, env, seed, mode)
                result = describe(row, "R0")
                if ref is not None:
                    saved = ref[len(rows)]
                    if any(saved[k] != v for k, v in result.items()):
                        raise ValueError((name, seed, mode, [k for k, v in result.items() if saved[k] != v]))
                if not verify:
                    loop, lengths = diagnose(row, replay)
                    result["loop"] = loop
                    assert sum(s["steps"] for s in lengths.values()) == row["steps"]
                    for length, values in lengths.items():
                        bands.append(dict(name=name, mode=mode, seed=seed, length=length, **values))
                    if mode == "M0":
                        actions[str(seed)] = row["actions"]
                rows.append(result)
                if not (base or verify):
                    p.evaluation(row["food_eaten"])
            n = len(rows)
            p.update(detail=f"開発 2500/2500・{label} {index*300+n}/1500",
                     remaining_s=(time()-started)/n*(1500-300*index-n))
    validate_rows(rows, name, seeds)
    if not verify:
        write_json(folder/"episodes.json", rows)
        write_json(folder/"length.json", bands)
        write_json(folder/"actions.json", actions)
    write_json(folder/("reproduced.json" if verify else "run.json"),
               dict(episodes=len(rows), seconds=time()-started, checked=ref is not None))
    print(label, name, len(rows), flush=True)


def fixed(p):
    for base, verify in ((False, False), (False, True), (True, False)):
        for index, trial in enumerate(NAMES):
            guard(p, 600)
            assert read(ROOT/trial/"verification.json")["exact"]
            name = "Wide-"+trial[-1] if base else trial
            marker = ROOT/"fixed"/name/("reproduced.json" if verify else "run.json")
            if not marker.exists():
                run_model(p, name, index, verify)
    p.stage("aggregation", evaluated=4000, detail="正式評価完了・入力改変診断")
    for name in NAMES:
        guard(p, 600)
        destination = ROOT/"fixed"/name
        p.update(trial=name, seed=NAMES[name], detail=f"{name} 固定M0再生・順序面診断")
        write_json(destination/"ablation.json", ablate(load(name), read(destination/"actions.json"), p))
    p.wait("固定評価・再現検証・入力診断完了", "集計へ")
