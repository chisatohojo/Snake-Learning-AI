"""Measured, transition-limited O1 GA experiments."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean
from time import perf_counter, time

import numpy as np
import torch

from .evolution import COUNT, GA, IDENTITY, N, PLAN, Evolution, atomic_save, policy
from .observations import BoardObservation, FeatureObservation
from .phase3 import configure, load_state, read
from .phase43 import Decisions, MODES
from .phase52_analysis import describe, validate_rows
from .phase62_analysis import analyze
from .diagnostics import trace
from .progress import Progress
from .protocol import load_protocol
from .training import resources, write_json

ROOT = Path("outputs/phase7_0")
PUBLIC = Path("docs/phase7_0-results")
SEEDS = GA["seeds"]
BUDGET = GA["budget"]
DEV = list(range(GA["development_interval"], BUDGET+1, GA["development_interval"]))
TRIALS = ["GA-"+key for key in SEEDS]
PROTOCOL = load_protocol()


class Individual:
    device = "cpu"
    wrapper = FeatureObservation

    def __init__(self, name, model):
        if model["identity"] != IDENTITY or SEEDS[name[-1]] != model["training_seed"]:
            raise ValueError("Unmatched individual")
        self.online = policy(model["genes"])
        self.name = name
        self.protocol = PROTOCOL

    def greedy(self, obs):
        return int(self.online(torch.from_numpy(obs)).argmax())


def play(agent, env, seed, mode):
    # M1 needs the board, not the 11-vector. Never pass the body order to M1.
    decide = Decisions(mode)
    board_view = BoardObservation(env.unwrapped) if mode == 'M1' else None
    def select(obs, raw, values, game):
        board = None
        if mode == "M1":
            board = board_view.observation(dict(board=game.board, direction=game.direction))
        return decide(board, raw, values, game)
    row = trace(agent, env, seed, decision=select)
    return dict(row, masks=decide.masks, counts=decide.counts, mode=mode)


def checkpoint_dir(name):
    return ROOT/name/"checkpoints"


def model_path(name, step):
    return ROOT/name/"models"/f"model-{step:07d}.pt"


def check_model(expected, stored):
    if expected.keys() != stored.keys() or any(
            expected[k] != stored[k] for k in expected if k != "genes"):
        raise ValueError("Generation metadata mismatch")
    if torch.is_tensor(expected["genes"]):
        torch.testing.assert_close(expected["genes"], stored["genes"], rtol=0, atol=0)
    elif expected["genes"] != stored["genes"]:
        raise ValueError("Structural genome mismatch")


def summary(model):
    return {k: v for k, v in model.items() if k not in ("genes", "origin", "identity")}


def available():
    return resources("cpu")["commit_free_mib"]


def pilot(p):
    results = []
    for device in ("cpu", "cuda"):
        p.stage("pilot", detail=f"O1 / {device} / 速度と乱数・復元を検証")
        run = Evolution(GA["pilot_seed"], device)
        run.advance(2000)
        start = perf_counter()
        actions = []
        run.advance(26000, trace=actions)
        elapsed = perf_counter()-start
        result = dict(device=device, seconds=elapsed, speed=len(actions)/elapsed, **resources(device))
        if device == "cpu":
            ref = actions
            location = run.save(ROOT/"pilot")
            resumed = Evolution(run.seed)
            resumed.restore(location)
            a, b = [], []
            run.advance(48000, trace=a)
            resumed.advance(48000, trace=b)
            if (a != b or run.metadata() != resumed.metadata() or run.rng_states() != resumed.rng_states()
                    or not torch.equal(run.genes, resumed.genes)):
                raise ValueError("Pilot resume mismatch")
            resumed.env.close()
        else:
            result["prefix_action_mismatches"] = sum(x != y for x, y in zip(actions, ref, strict=True))
        results.append(result)
        run.env.close()
        print(result, flush=True)
    if results[0]["speed"] < results[1]["speed"]:
        raise ValueError("Review GPU parity before adopting acceleration")
    write_json(ROOT/"pilot.json", dict(identity=IDENTITY, plan=PLAN, device="cpu", results=results))
    p.wait("速度・復元確認済み", "正式 GA 5 試行へ")


@torch.inference_mode()
def develop(p, run, name, trial_index, *, root=None, agent_factory=Individual):
    root = root or ROOT
    budget = run.steps
    selected = run.winner(budget)
    path = root/name/"models"/f"model-{budget:07d}.pt"
    if path.exists():
        saved = load_state(path)
        check_model(selected, saved)
    else:
        atomic_save(path, selected)
    agent = agent_factory(name, selected)
    seeds = list(PROTOCOL.seeds("development"))
    journal = root/name/f"development-{budget}.json"
    rows = read(journal) if journal.exists() else []
    if [r["seed"] for r in rows] != seeds[:len(rows)]:
        raise ValueError("Invalid development cursor")
    offset = (trial_index*len(DEV)+DEV.index(budget))*len(seeds)
    p.stage("evaluation", detail=f"{name} / 開発 M0 / {budget:,}", evaluated=offset+len(rows))
    with FeatureObservation(PROTOCOL.make_env()) as env:
        for seed in seeds[len(rows):]:
            obs, _ = env.reset(seed=seed)
            while True:
                obs, _, done, truncated, info = env.step(agent.greedy(obs))
                if done or truncated:
                    break
            rows.append(info)
            write_json(journal, rows)
            p.evaluation(info["food_eaten"])
    record = dict(**summary(selected), score=mean(r["food_eaten"] for r in rows), episodes=len(rows))
    run.development.append(record)
    p.update(score=record["score"], evaluated=offset+len(rows))
    print(name, budget, selected["generation"], selected["steps"], record["score"], flush=True)


def display(run):
    scores = [r["fitness"] for r in run.rows]
    last = run.history[-1] if run.history else None
    latest = scores[-1] if scores else (last["rows"][-1]["fitness"] if last else None)
    top, avg = ((max(scores), mean(scores)) if scores else
                (last["fitness"], last["mean"]) if last else (None, None))
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    label = "暫定" if scores else "前世代"
    return dict(generation=run.generation, individual=len(scores)+1, population=N,
                fitness=latest, max_fitness=top, mean_fitness=avg,
                method=f"GA 第{run.generation}世代 · 個体 {len(scores)+1}/{N} · 直近 Fitness {fmt(latest)}",
                detail=f"{label} 最高 {fmt(top)} / 平均 {fmt(avg)} · 個体内 {len(run.scores)+1}/{COUNT} 話")


def train_trial(p, name, index, *, root=ROOT, engine=Evolution, agent_factory=Individual,
                telemetry=display, identity=IDENTITY):
    folder = root/name
    folder.mkdir(exist_ok=True)
    run = engine(SEEDS[name[-1]])
    directory = folder/"checkpoints"
    saves = sorted(directory.glob("step-*.pt"))
    if saves:
        run.restore(saves[-1])
        p.stage("saving", detail=f"{name} 保存点から復元 {run.steps:,}", checkpoint=str(saves[-1]))
    else:
        initial = run.genes[0]
        atomic_save(folder/"models"/"model-0000000.pt", dict(
            training_seed=run.seed, budget=0, identity=identity, generation=0, steps=0, id=0,
            origin=run.members[0], fitness=None, genes=initial.clone() if torch.is_tensor(initial) else initial))
    marks = folder/"resources.json"
    records = read(marks) if marks.exists() else []
    records = [r for r in records if r["steps"] <= run.steps]
    start, base = perf_counter(), run.steps
    offset = index*BUDGET
    p.update(done_trials=index, unit="遷移", trial=name, seed=run.seed, trial_total=BUDGET,
             evaluated=(index*len(DEV)+len(run.development))*50, updates=None)
    def save():
        p.stage("saving", detail=f"{name} / 第{run.generation}世代 / {run.steps:,} 遷移")
        path = run.save(directory)
        p.update(checkpoint=str(path))
    try:
        if not saves:
            save()
        notified = 0
        minimum = available()
        while True:
            if run.steps in DEV and len(run.development) == DEV.index(run.steps):
                develop(p, run, name, index, root=root, agent_factory=agent_factory)
                save()
            if run.steps == BUDGET:
                break
            now = perf_counter()
            free = available()
            minimum = min(free, minimum)
            if free < GA["commit_reserve_mib"]+256:
                save()
                p.wait("Windows コミット残量低下・保存済み", "4 GiB と保存用余裕を確保して train を再開")
                return False
            speed = (run.steps-base)/(now-start) if run.steps > base else None
            values = dict(**telemetry(run), trial_steps=run.steps, transitions=offset+run.steps, speed=speed,
                          remaining_s=(len(SEEDS)*BUDGET-offset-run.steps)/speed if speed else None)
            if p.state["stage"] != "training":
                p.stage("training", **values)
            elif now-notified >= 1:
                p.update(**values)
                p.flush()
                notified = now
            gen = run.generation
            interval = GA["checkpoint_interval"]
            boundary = (run.steps//interval+1)*interval
            run.advance(min(run.steps+2000, boundary, BUDGET), stop_at_generation=True)
            p.update(transitions=offset+run.steps, trial_steps=run.steps)
            if run.generation != gen or run.steps == boundary or run.steps == BUDGET:
                save()
            if run.steps == boundary:
                elapsed = perf_counter()-start
                records.append(dict(steps=run.steps, seconds=elapsed, base=base, speed=(run.steps-base)/elapsed,
                                    min_commit_mib=minimum, **resources("cpu")))
                write_json(marks, records)
        if len(run.development) != len(DEV):
            raise ValueError("Incomplete development series")
        write_json(folder/"history.json", run.history)
        write_json(folder/"finished.json", dict(steps=run.steps, generation=run.generation,
                   first_food=run.first_food, incomplete_steps=run.steps-run.gen_start,
                   development=run.development, end=time()))
        return True
    finally:
        run.env.close()


def train(p, *, trials=TRIALS, root=ROOT, identity=IDENTITY, **kwargs):
    if not (root/"training.json").exists():
        write_json(root/"training.json", dict(start=time(), identity=identity))
    for i, name in enumerate(trials):
        final = root/name/"finished.json"
        if not final.exists() and not train_trial(p, name, i, root=root, identity=identity, **kwargs):
            return
        if read(final)["steps"] != BUDGET:
            raise ValueError("Missing training transitions")
        p.update(done_trials=i+1)
    p.stage("trained", transitions=BUDGET*len(trials), evaluated=5000)
    p.wait("全試行と開発評価完了", "固定比較と再現性検証へ")


def verify_models(name, *, root=ROOT, engine=Evolution):
    paths = sorted((root/name/"checkpoints").glob("step-*.pt"))
    if len(paths) != 2:
        raise ValueError("Invalid checkpoint rotation")
    run = engine(SEEDS[name[-1]])
    run.restore(paths[-1])
    if (run.steps != BUDGET or run.history != read(root/name/"history.json")
            or len(run.development) != len(DEV)):
        raise ValueError("Incomplete evolution experiment")
    for step in DEV:
        check_model(run.winner(step), load_state(root/name/"models"/f"model-{step:07d}.pt"))
    run.env.close()


def fixed(p, verify, *, trials=TRIALS, root=ROOT, engine=Evolution, agent_factory=Individual):
    count = 0
    start = time()
    seeds = list(PROTOCOL.seeds("comparison"))
    for name in trials:
        if verify:
            verify_models(name, root=root, engine=engine)
        family = name.split("-")[0]
        for step in GA["fixed"]:
            model = load_state(root/name/"models"/f"model-{step:07d}.pt")
            agent = agent_factory(name, model)
            path = root/name/f"fixed-{step}.json"
            expected = read(path) if path.exists() else None
            if verify and not expected:
                raise ValueError("Missing evaluation")
            p.stage("test" if verify else "evaluation", trial=name, seed=SEEDS[name[-1]],
                    generation=model["generation"], method=f"{family} {step:,} · 個体 ID {model['id']}",
                    evaluated=8000 if verify else 5000+count,
                    detail=("再現性検証" if verify else "固定評価") + f" M0・M1・M2 / {count} 件済み")
            records = []
            with FeatureObservation(PROTOCOL.make_env()) as env:
                for seed in seeds:
                    for mode in MODES:
                        row = play(agent, env, seed, mode)
                        result = describe(row, f"{family}-{step}", seeds=SEEDS)
                        if family == "NEAT":
                            result["preference_digest"] = hashlib.sha256(np.asarray(row["q"], "<f8").tobytes()).hexdigest()
                        result.update(analyze(row, dict(move=0., revisit=0.)))
                        result.update(budget=step, selection_steps=model["steps"],
                                      generation=model["generation"], individual=model["id"], fitness=model["fitness"])
                        if expected is not None and result != expected[len(records)]:
                            raise ValueError(f"Replay mismatch at {name}/{step}/{mode}/{seed}")
                        records.append(result)
                        if not verify:
                            p.evaluation(result["food_eaten"])
                        count += 1
            validate_rows(records, name, seeds)
            if expected is None:
                write_json(path, records)
            elif records != expected:
                raise ValueError("Unmatched records")
            print(name, step, count, flush=True)
    if count != 3000:
        raise ValueError("Incomplete matrix")
    write_json(root/("verified.json" if verify else "evaluated.json"), dict(episodes=count, seconds=time()-start))
    p.wait("再現確認済み" if verify else "固定評価完了", "再現検証・集計・Git 反映")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "verify", "report", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "7.0", resume=(ROOT/"status.json").exists(), total_trials=len(TRIALS),
                  total_transitions=BUDGET*len(TRIALS), total_evaluations=8000) as p, configure(
                      "cuda" if mode == "pilot" else "cpu", 1):
        if available() < GA["commit_reserve_mib"]+512:
            p.wait("Windows コミット残量低下", "空き容量確保後に再開")
            return
        if mode == "pilot":
            return pilot(p)
        if read(ROOT/"pilot.json")["identity"] != IDENTITY:
            raise ValueError("Frozen settings changed")
        if mode == "train":
            return train(p)
        if any(read(ROOT/n/"finished.json")["steps"] != BUDGET for n in TRIALS):
            raise ValueError("Unfinished training")
        if mode in ("compare", "verify"):
            return fixed(p, mode == "verify")
        if read(ROOT/"verified.json")["episodes"] != 3000:
            raise ValueError("Missing verification")
        if mode == "report":
            from .phase70_report import publish
        else:
            from .phase70_media import publish
        publish(p)


if __name__ == "__main__":
    main()
