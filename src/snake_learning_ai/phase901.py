"""Phase 9.0.1 continuation and Phase 9.0.2 decision analysis."""
import argparse
from pathlib import Path
from time import time

import torch

from . import phase90 as prior
from .comparison import write_table
from .phase3 import Agent, configure, read
from .phase4 import SEEDS, config_for
from .phase43 import MODES
from .phase52_analysis import CachedInference, play, validate_rows
from .phase63_probe import bank_id, load_banks
from .phase90 import NAMES, PROBES, RESERVE, Extension, fingerprint
from .phase90_eval import restore, summarize_trace
from .progress import Progress
from .protocol import load_protocol
from .training import memory, write_json

ROOT = Path("outputs/phase9_0_1")
PUBLIC = Path("docs/phase9_0_1-results")
START, END = prior.END, 5_000_000
FIXED = (*prior.FIXED, END)
DEV_COUNT, NEW_FIXED = 2500, 1500
LAGS = (0, 1, 3, 5, 10, 20, 30)
HORIZONS = (5, 10, 20, 50, 100)


def source(name):
    return prior.ROOT/name/"checkpoints"/f"step-{START}.pt"


def weights(name, step):
    if step <= START:
        return prior.weights(name, step)
    return ROOT/name/"models"/f"model-{step}.pt"


def agent(name, device, step):
    model = Agent(weights(name, step), device)
    if (model.name, model.seed, model.steps, model.config) != (name, SEEDS[name[-1]], step, config_for("C")):
        raise ValueError("Mismatched Wide evaluation model")
    return model


def plan(bank):
    old = read(prior.ROOT/"design.json")
    if (old != prior.plan(bank) or old["until"] != START
            or read(prior.ROOT/"verified.json")["total"] != 6000
            or any(not read(prior.ROOT/"restored.json")[name]["exact"] for name in NAMES)):
        raise ValueError("Phase 9.0 archive mismatch")
    return dict(base="01484a186791421bec2fcb208c9474e052e8bc2d", start=START, until=END,
                config=config_for("C"), protocol=load_protocol().settings, seeds=SEEDS,
                fixed=list(FIXED), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                lags=list(LAGS), horizons=list(HORIZONS), bank=bank_id(bank),
                sources={name: fingerprint(source(name)) for name in NAMES},
                archived=fingerprint(prior.ROOT/"episodes.json"))


RUN = Extension(ROOT, START, END, source, weights, agent, plan, margin=768)


def available(p, extra=0):
    if memory()["commit_free_mib"] < RESERVE+RUN.margin+extra:
        p.wait("コミット残量の低下", "4 GiB と処理余裕を確保して同じ工程を再開")
        return False
    return True


def archived():
    data = read(prior.ROOT/"episodes.json")
    seeds = load_protocol().seeds("comparison")
    if len(data) != 6000:
        raise ValueError("Missing historical rows")
    for name in NAMES:
        for step in prior.FIXED:
            rows = [r for r in data if r["policy"] == name and r["transition"] == step]
            validate_rows(rows, name, seeds)
            if any(r["train_seed"] != SEEDS[name[-1]] or r["training"] != "R0" for r in rows):
                raise ValueError("Unexpected archived training condition")
    return data


def fixed(p, verify):
    seeds = list(load_protocol().seeds("comparison"))
    if seeds != list(range(2000000, 2000100)):
        raise ValueError("Invalid fixed seeds")
    start = time()
    rows = archived()
    folder = ROOT/"fixed"
    folder.mkdir(exist_ok=True)
    p.update(evaluated=DEV_COUNT+(NEW_FIXED if verify else 0))
    for name in NAMES:
        if not available(p):
            return
        p.stage("test" if verify else "evaluation", trial=name, seed=SEEDS[name[-1]],
                method="Wide DDQN · 累計 5,000,000", cumulative=END,
                detail=("キャッシュなし再現" if verify else "固定比較")+" M0・M1・M2")
        path = folder/f"{name}.json"
        reference = read(path) if path.exists() else []
        if reference:
            validate_rows(reference, name, seeds)
        if verify and not reference:
            raise ValueError("Missing new fixed evaluation")
        trial = []
        if verify or not reference:
            model = agent(name, "cuda", END)
            if not verify:
                model.greedy = CachedInference(model.online, "cuda")
            with model.wrapper(model.protocol.make_env()) as env:
                for seed in seeds:
                    if not available(p):
                        return
                    if not verify:
                        model.greedy.cache.clear()
                    for mode in MODES:
                        item = summarize_trace(play(model, env, seed, mode), END)
                        if verify:
                            if item != reference[len(trial)]:
                                raise ValueError(f"Fixed replay mismatch {name}/{seed}/{mode}")
                        else:
                            p.evaluation(item["food_eaten"])
                        trial.append(item)
                    if verify:
                        p.update(detail=f"キャッシュなし再現 {len(rows)-6000+len(trial):,} / 1,500")
            del model
            validate_rows(trial, name, seeds)
            if not verify:
                write_json(path, trial)
        else:
            trial = reference
            for item in trial:
                p.evaluation(item["food_eaten"])
        rows.extend(trial)
        print(name, len(rows)-6000, flush=True)
    if len(rows) != 7500:
        raise ValueError("Invalid fixed matrix")
    if verify:
        if rows != read(ROOT/"episodes.json"):
            raise ValueError("Merged evaluation mismatch")
    else:
        write_table(ROOT/"episodes", rows)
    write_json(ROOT/("verified.json" if verify else "evaluated.json"),
               dict(episodes=NEW_FIXED, archived=6000, total=len(rows), seconds=time()-start))
    p.wait("再現検証完了" if verify else "固定評価完了", "次の工程へ")


def execute(p, mode):
    if not available(p, 1280):
        return
    bank = load_banks(PROBES, "cuda")
    if mode == "pilot":
        return prior.pilot(p, bank, RUN)
    if plan(bank) != read(ROOT/"design.json") or read(ROOT/"pilot.json")["speed"] <= 0:
        raise ValueError("Source, design or pilot mismatch")
    if mode == "train":
        return prior.train(p, bank, RUN)
    for name in NAMES:
        final = read(ROOT/name/"finished.json")
        if final["steps"] != END or final["updates"] != 1247501:
            raise ValueError("Unfinished training")
    if mode == "restore":
        return restore(p, RUN)
    if len(read(ROOT/"restored.json")) != len(NAMES):
        raise ValueError("Incomplete recomputation")
    if mode in ("compare", "verify"):
        return fixed(p, mode == "verify")
    if read(ROOT/"verified.json")["episodes"] != NEW_FIXED:
        raise ValueError("Unverified fixed evaluation")
    if mode == "branch":
        from .phase902 import analyze
        return analyze(p)
    if mode == "report":
        from .phase901_report import publish
    elif mode == "aggregate":
        from .phase902_report import publish
    else:
        from .phase901_media import publish
    publish(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "restore", "compare", "verify",
                                         "branch", "report", "aggregate", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "9.0.1", resume=(ROOT/"status.json").exists(), total_trials=len(NAMES),
                  total_transitions=RUN.extra*len(NAMES), total_evaluations=DEV_COUNT+NEW_FIXED) as p, configure("cuda", 1):
        execute(p, mode)
    if p.state.get("waiting_reason") and any(k in p.state["waiting_reason"] for k in ("コミット", "起動余裕", "空き低下")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
