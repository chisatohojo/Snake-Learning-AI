"""Archived comparisons and exact replay of all newly evaluated endpoints."""
from bisect import bisect_right
from collections import Counter
import gzip
import json
from time import time

import torch

from .comparison import write_table
from .phase3 import load_state, read
from .phase43 import MODES
from .phase52_analysis import CachedInference, describe, play, validate_rows
from .phase62 import ROOT as ARCHIVE
from .phase62_analysis import analyze
from .phase90 import (ROOT, NAMES, START, END, FIXED, SEEDS, INTERVAL, RESERVE, old, agent,
                      recovered, same_state, validate_count, weights)
from .protocol import load_protocol
from .training import memory, write_json

BANDS = (3, 10, 20, 30, 40, 50, 60, 70, 80, 100, 150, 200, 300)
MILLION = 1_000_000


def restore(p, run=None):
    from .phase90 import DEFAULT
    run = run or DEFAULT
    end = run.end
    start = time()
    results = {}
    for name in NAMES:
        folder = run.root/name
        paths = sorted((folder/"checkpoints").glob("step-*.pt"))
        if [f.stem for f in paths] != [f"step-{end-INTERVAL}", f"step-{end}"]:
            raise ValueError("Checkpoint rotation mismatch")
        p.stage("test", trial=name, seed=SEEDS[name[-1]], detail=f"{name} / {(end-INTERVAL)//10000}万から{end//10000}万まで復元再計算")
        with recovered(name, paths[0], end-INTERVAL, run) as t:
            for _ in range(INTERVAL//500):
                if memory()["commit_free_mib"] < RESERVE+run.margin:
                    p.wait("コミット残量低下", "空き確保後に restore を再開")
                    return
                t.advance(t.steps+500)
            run.validate(t.steps, t.updates)
            check = run.root/"recomputed.pt"
            t.save(check)
            same_state(load_state(paths[1]), load_state(check))
            torch.testing.assert_close(t.online.state_dict(), load_state(run.weights(name, end))["online"],
                                       check_device=False, rtol=0, atol=0)
            if hasattr(t, "heads"):
                torch.testing.assert_close(t.heads.state_dict(), load_state(run.weights(name, end))["heads"],
                                           check_device=False, rtol=0, atol=0)
            results[name] = dict(steps=t.steps, updates=t.updates, exact=True)
            print(name, results[name], flush=True)
        del t
    write_json(run.root/"restored.json", results)
    p.wait(f"全試行で完全一致・{time()-start:.1f} 秒", "固定評価へ")


def length_counts(scores):
    # Charge the transition to the body length before the action, including collisions.
    bands = [0]*len(BANDS)
    score = 0
    for result in scores:
        bands[bisect_right(BANDS, score+3)-1] += 1
        score = result
    return bands


def summarize_trace(row, step):
    result = describe(row, "R0")
    result.update(analyze(row, dict(move=0., revisit=0.)))
    counts = length_counts(row["scores"])
    if counts[:6]+[sum(counts[6:])] != [result[f"steps_band_{i}"] for i in range(7)]:
        raise ValueError("Length exposure disagreement")
    return dict(result, **{f"band_{k}": n for k, n in zip(BANDS, counts)}, transition=step)


def archive(name, step, seeds):
    if step not in (MILLION, START):
        raise ValueError("Not an archived endpoint")
    # Validate identity against the original standalone models, manifests and M0 files.
    model = agent(name, "cpu", step)
    ref = read(weights(name, step).parents[1]/f"comparison-{step}"/"episodes.json")
    if [(r["policy"], r["policy_seed"], r["seed"]) for r in ref] != [(name, model.seed, s) for s in seeds]:
        raise ValueError("Invalid archived split")
    if step == MILLION:
        if (read(ARCHIVE/"verified.json")["episodes"] != 4500 or
                read(ARCHIVE/"training.json")["settings"]["protocol"] != model.protocol.settings):
            raise ValueError("Old evaluation protocol changed")
        rows = read(ARCHIVE/"fixed"/name/"episodes.json")
        validate_rows(rows, name, seeds)
        for r in rows:
            if r["training"] != "R0" or r["length"] >= 70 or r["train_seed"] != model.seed:
                raise ValueError("Incompatible archived lengths or conditions")
            r.update({f"band_{k}": r[f"steps_band_{i}"] if i < 7 else 0 for i, k in enumerate(BANDS)})
            r["transition"] = step
    else:
        rows = []
        with gzip.open(old.ROOT/name/"fixed-traces.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                forced = bool(row["windows"] and not row["windows"][0]["safe"])
                counts = Counter(forced=int(forced), avoidable=int(bool(row["windows"]) and not forced))
                row.update(mode="M0", masks=[7]*row["steps"], counts=counts)
                rows.append(summarize_trace(row, step))
    for saved, reference in zip((r for r in rows if r["evaluation"] == "M0"), ref, strict=True):
        if any(reference[k] != saved[k] for k in reference.keys() & saved.keys()):
            raise ValueError("Archived M0 mismatch")
    return rows


def fixed(p, verify):
    seeds = list(load_protocol().seeds("comparison"))
    if seeds != list(range(2000000, 2000100)):
        raise ValueError("Invalid comparison seeds")
    if len(read(ROOT/"restored.json")) != 5:
        raise ValueError("Restore verification missing")
    start = time()
    count = 0
    total = []
    p.update(evaluated=11000 if verify else 5000)
    folder = ROOT/"fixed"
    folder.mkdir(exist_ok=True)
    for step in FIXED:
        for name in NAMES:
            if memory()["commit_free_mib"] < RESERVE+384:
                p.wait("コミット残量低下", "空き確保後に固定評価・検証を再開")
                return
            p.stage("test" if verify else "evaluation", method=f"Wide DDQN · 累計 {step:,}",
                    trial=name, seed=SEEDS[name[-1]], cumulative=step,
                    detail=("新規固定評価の再現 " if verify else "固定比較・旧結果の照合 ") + f"{count:,} / 4,000")
            path = folder/f"{name}-{step}.json"
            if verify and not path.exists():
                raise ValueError("Missing fixed results")
            prior = read(path) if path.exists() else []
            if prior:
                validate_rows(prior, name, seeds)
            archived = archive(name, step, seeds) if step <= START and not verify else []
            reused = {(r["seed"], r["evaluation"]): r for r in archived}
            modes = () if step == MILLION else MODES[1:] if step == START else MODES
            current = agent(name, "cuda", step)
            if not verify:
                current.greedy = CachedInference(current.online, "cuda")
            rows = []
            with current.wrapper(current.protocol.make_env()) as env:
                for seed in seeds:
                    if not verify:
                        current.greedy.cache.clear()
                    for mode in MODES:
                        i = len(rows)
                        if mode not in modes:
                            item = prior[i] if verify else reused[seed, mode]
                        else:
                            if not verify and prior:
                                item = prior[i]
                            else:
                                row = play(current, env, seed, mode)
                                item = summarize_trace(row, step)
                            count += 1
                        if prior and item != prior[i]:
                            raise ValueError(f"Mismatch {name}/{step}/{mode}/{seed}")
                        if not verify:
                            p.evaluation(item["food_eaten"])
                        rows.append(item)
            validate_rows(rows, name, seeds)
            if not prior:
                write_json(path, rows)
            total.extend(rows)
            print(name, step, count, flush=True)
    if count != 4000 or len(total) != 6000:
        raise ValueError("Incorrect fixed evaluation count")
    if not verify:
        write_table(ROOT/"episodes", total)
    elif total != read(ROOT/"episodes.json"):
        raise ValueError("Combined evaluation mismatch")
    write_json(ROOT/("verified.json" if verify else "evaluated.json"),
               dict(episodes=count, archived=2000, total=len(total), seconds=time()-start))
    p.wait("再現性検証完了" if verify else "固定評価完了", "集計・再生素材・検証へ" if verify else "モデル再読込検証へ")


def run(p, mode):
    if mode == "restore":
        return restore(p)
    return fixed(p, mode == "verify")
