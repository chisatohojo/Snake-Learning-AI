"""P2 branches directly from the five P0 checkpoints. The DDQN target stays Q-only."""
import argparse
from pathlib import Path
from time import perf_counter, time
import shutil

import numpy as np
import torch

from . import phase90 as prior, phase901 as standard
from .collision_risk import COEFFICIENT, HORIZONS, METRICS, SCHEMA, RiskTrainer, heads
from .comparison import write_table
from .phase3 import configure, load_state, read
from .phase4 import SEEDS
from .phase43 import MODES
from .phase52_analysis import CachedInference, play, validate_rows
from .phase63_probe import load_banks
from .phase90 import NAMES, PROBES, Extension, fingerprint, recovered, same_state
from .phase90_eval import restore, summarize_trace
from .phase901 import START, END, DEV_COUNT, NEW_FIXED, source, available
from .progress import Progress
from .protocol import load_protocol
from .training import resources, write_json

ROOT = Path("outputs/phase9_0_3")
PUBLIC = Path("docs/phase9_0_3-results")
THRESHOLD = 0.5


def weights(name, step):
    if step <= START:
        return prior.weights(name, step)
    return ROOT/name/"models"/f"model-{step}.pt"


def agent(name, device, step):
    model = prior.Agent(weights(name, step), device)
    state = load_state(weights(name, step))
    if ((model.name, model.seed, model.steps, model.config) !=
            (name, SEEDS[name[-1]], step, prior.config_for("C"))
            or state["schema"] != SCHEMA or state["coefficient"] != COEFFICIENT):
        raise ValueError("Wrong P2 model")
    model.heads = heads(model.seed, device)
    model.heads.load_state_dict(state["heads"])
    model.heads.requires_grad_(False).eval()
    return model


def plan(bank):
    archive = read(standard.ROOT/"design.json")
    if archive != standard.plan(bank) or read(standard.ROOT/"verified.json")["total"] != 7500:
        raise ValueError("P1 archive mismatch")
    return dict(base="86998dbde7fd87c76b2a1afa8951a25ff532bf52", parent=archive,
                start=START, until=END, schema=SCHEMA, heads=[128, 3], horizons=list(HORIZONS),
                head_seed_offset=9030000, coefficient=COEFFICIENT, weighted=False, threshold=THRESHOLD,
                diagnostic="all pre-action states of the 50 development M0 episodes per final model",
                calibration="10 equal-width bins", pr_auc="average precision, tied scores grouped",
                archive=fingerprint(standard.ROOT/"episodes.json"), lags=list(standard.LAGS), limit=100)


RUN = Extension(ROOT, START, END, source, weights, agent, plan, margin=768,
                trainer_type=RiskTrainer, metrics=METRICS)


def original(state):
    fields = {k: v for k, v in state.items() if k not in ("heads", "risk", "schema", "coefficient")}
    opt = fields["optimizer"]
    group = opt["param_groups"][0]
    fields["optimizer"] = dict(param_groups=[group], state={k: opt["state"][k] for k in group["params"]})
    return fields


def pilot(p, bank):
    folder = ROOT/"pilot"
    folder.mkdir(exist_ok=True)
    design = plan(bank)
    write_json(ROOT/"design.json", design)
    checks = {}
    for name in NAMES:
        if not available(p):
            return
        p.stage("pilot", trial=name, seed=SEEDS[name[-1]], detail="P0 の全状態・Q値・追加ラベルを検証")
        with recovered(name, source(name), START, RUN) as t:
            t.save(folder/"initial.pt")
            same_state(load_state(source(name)), original(load_state(folder/"initial.pt")))
            with torch.random.fork_rng(devices=[0]), torch.no_grad():
                ref = prior.agent(name, "cuda", START)
                torch.testing.assert_close(t.online(bank[:64]), ref.online(bank[:64]), rtol=0, atol=0)
                torch.testing.assert_close(t.online.state_dict(), ref.online.state_dict(), rtol=0, atol=0)
                del ref
            labels = t.buffer.labels
            checks[name] = dict(steps=t.steps, updates=t.updates, episode_seed=t.episode_seed,
                                actions=len(t.actions), completed=t.completed_episodes,
                                counts=labels.sum(0).tolist(), pending=len(t.buffer.pending))
            print(name, checks[name], flush=True)
        del t
    write_json(folder/"recovery.json", checks)
    name = NAMES[0]
    p.stage("pilot", trial=name, seed=SEEDS["A"], detail="係数ゼロで従来 DDQN と CUDA 更新一致を確認")
    with recovered(name, source(name), START) as t:
        t.advance(START+512)
        t.save(folder/"baseline.pt")
    del t
    with recovered(name, source(name), START, RUN) as t:
        t.coefficient = 0.
        t.advance(START+512)
        t.save(folder/"zero.pt")
        same_state(load_state(folder/"baseline.pt"), original(load_state(folder/"zero.pt")))
    del t
    p.stage("pilot", detail="実測速度・診断非干渉・CUDA Graph 再開一致を確認")
    samples = []
    with recovered(name, source(name), START, RUN) as t:
        t.advance(START+500)
        begin = perf_counter()
        for i in range(8):
            if not available(p):
                return
            _, metrics = t.advance(t.steps+500)
            samples.append(resources("cuda"))
            if i == 3:
                t.save(folder/"mid.pt")
        speed = 4000/(perf_counter()-begin)
        if t._graph is None or not np.isfinite(metrics).all():
            raise ValueError("Graph or finite update check failed")
        t.save(folder/"straight.pt")
    del t
    with recovered(name, folder/"mid.pt", START+2500, RUN) as t:
        previous = {k: x.clone() for k, x in t.online.state_dict().items()}
        t.advance(t.steps+1000)
        write_json(folder/"probe.json", prior.diagnose(t, bank, START+2500, previous, metrics))
        t.advance(t.steps+1000)
        t.save(folder/"resumed.pt")
        same_state(load_state(folder/"straight.pt"), load_state(folder/"resumed.pt"))
    result = dict(speed=speed, train_estimate_s=RUN.extra*len(NAMES)/speed,
                  disk_gib=shutil.disk_usage(ROOT).free/2**30,
                  min_commit_mib=min(r["commit_free_mib"] for r in samples),
                  **{k: max(r[k] for r in samples) for k in ("rss_mib", "vram_used_mib", "peak_reserved_mib")})
    write_json(folder/"resources.json", samples)
    write_json(ROOT/"pilot.json", result)
    print(result, flush=True)
    p.wait("全試行復元・診断・再開検証済み", "P2 追加500万遷移へ")


def archived():
    data = read(standard.ROOT/"episodes.json")
    seeds = load_protocol().seeds("comparison")
    rows = []
    for step, condition in ((START, "P0"), (END, "P1")):
        for name in NAMES:
            group = [r for r in data if r["policy"] == name and r["transition"] == step]
            validate_rows(group, name, seeds)
            if any(r["train_seed"] != SEEDS[name[-1]] or r["training"] != "R0" for r in group):
                raise ValueError("Archive training mismatch")
            rows.extend(dict(r, condition=condition) for r in group)
    return rows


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
                        item["condition"] = "P2"
                        if verify:
                            if item != reference[len(trial)]:
                                raise ValueError(f"Fixed replay mismatch {name}/{seed}/{mode}")
                        else:
                            p.evaluation(item["food_eaten"])
                        trial.append(item)
                    if verify:
                        p.update(detail=f"キャッシュなし再現 {len(rows)-3000+len(trial):,} / 1,500")
            del model
            validate_rows(trial, name, seeds)
            if not verify:
                write_json(path, trial)
        else:
            trial = reference
            for item in trial:
                p.evaluation(item["food_eaten"])
        rows.extend(trial)
        print(name, len(rows)-3000, flush=True)
    if len(rows) != 4500:
        raise ValueError("Invalid fixed matrix")
    if verify:
        if rows != read(ROOT/"episodes.json"):
            raise ValueError("Merged evaluation mismatch")
    else:
        write_table(ROOT/"episodes", rows)
    write_json(ROOT/("verified.json" if verify else "evaluated.json"),
               dict(episodes=NEW_FIXED, archived=3000, total=len(rows), seconds=time()-start))
    p.wait("再現検証完了" if verify else "固定評価完了", "次の工程へ")


def execute(p, mode):
    if not available(p, 1280):
        return
    bank = load_banks(PROBES, "cuda")
    if mode == "pilot":
        return pilot(p, bank)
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
    if mode in ("branch", "diagnose"):
        from .phase903_eval import analyze
        return analyze(p, mode)
    if mode == "audit":
        from .phase903_audit import audit
        return audit(p)
    if mode == "report":
        from .phase903_report import publish
    else:
        from .phase903_media import publish
    publish(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "restore", "compare", "verify",
                                         "branch", "report", "diagnose", "audit", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "9.0.3", resume=(ROOT/"status.json").exists(), total_trials=len(NAMES),
                  total_transitions=RUN.extra*len(NAMES), total_evaluations=DEV_COUNT+NEW_FIXED) as p, configure("cuda", 1):
        execute(p, mode)
    if p.state.get("waiting_reason") and any(k in p.state["waiting_reason"] for k in ("コミット", "起動余裕", "空き低下")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
