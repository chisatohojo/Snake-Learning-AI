"""Development summaries, diagnostic charts and extrapolation for the pilot only."""
from collections import Counter
from math import sqrt
from statistics import mean

import numpy as np
from matplotlib.figure import Figure

from .comparison import write_table
from .game import DIRECTIONS, FOOD
from .phase101 import (CHANNELS, LIMIT, PLAN, PUBLIC, ROOT, STAGES, OrderObservation,
                       Scorer, episode, guard, load, model_path, read, write_json)
from .phase90_media import viewer
from .protocol import load_protocol
from .replay import Replay
from .training_report import style


def opportunities(rows):
    """Count adjacent-food decisions once per ordered spatial state within an episode."""
    unique = taken = missed = looped = 0
    with load_protocol().make_env() as env:
        for row in rows:
            env.reset(seed=row["seed"])
            game = env.unwrapped._game
            seen = set()
            raw = accepted = 0
            for action in row["actions"]:
                x, y = game.snake[0]
                for turn in (0, -1, 1):
                    dx, dy = DIRECTIONS[(game.direction+turn) % 4]
                    if (0 <= x+dx < 20 and 0 <= y+dy < 20 and game.board[y+dy,x+dx] == FOOD):
                        raw += 1
                        key = (tuple(game.snake),game.direction,x+dx,y+dy)
                        if key not in seen:
                            seen.add(key)
                            unique += 1
                            taken += int((0,-1,1)[action] == turn)
                        break
                _, reward, _, _, _ = env.step(action)
                accepted += int(reward == 1)
            assert raw == row["counts"]["food_available"] and accepted == row["food_eaten"]
            missed += int(raw>accepted)
            looped += int(raw>accepted and row["loop"])
    return dict(unique_chances=unique, unique_taken=taken, episodes_declined=missed,
                declined_and_loop=looped)


def describe(method, step, data):
    rows = data["rows"]
    assert [r["seed"] for r in rows] == list(range(1000000,1000050))
    n = len(rows)
    scores = [r["food_eaten"] for r in rows]
    actions = Counter(a for r in rows for a in r["actions"])
    terminal = Counter(r["end_reason"] for r in rows)
    totals = Counter()
    for row in rows:
        totals.update(row["counts"])
    steps = sum(actions.values())
    cost = [r["steps"]/r["food_eaten"] for r in rows if r["food_eaten"]]
    food_options = totals["food_available"]
    assert sum(scores) <= food_options
    result = dict(method=method, step=step, episodes=n, seconds=data.get("seconds"),
                  score=mean(scores), maximum=max(scores), steps=steps,
                  survival=mean(r["survival_steps"] for r in rows),
                  steps_per_food=mean(cost) if cost else None, positive=len(cost),
                  loop=sum(r["loop"] for r in rows)/n,
                  self_collision=terminal["self_collision"]/n,
                  wall=terminal["wall_collision"]/n, timeout=terminal["no_food_limit"]/n,
                  won=terminal["board_filled"]/n, length=mean(r["length"] for r in rows),
                  straight=actions[0], left=actions[1], right=actions[2],
                  food_chances=food_options, accepted=sum(scores),
                  accept_rate=sum(scores)/food_options if food_options else None,
                  avoidable=totals["avoidable"], forced=totals["forced"],
                  immediate_changes=totals["changed"], tie_changes=totals["tie_changed"],
                  sacrifices=totals["sacrifices"], change_rate=totals["changed"]/steps,
                  chosen_q=totals["selected_q"]/steps, u_n=totals["n_u"])
    for k, denominator in (("q",3*steps), ("u",totals["n_u"])):
        avg = totals[k+"_sum"]/denominator
        result[k+"_mean"] = avg
        result[k+"_sd"] = sqrt(max(0,totals[k+"_sq"]/denominator-avg**2))
    assert result["immediate_changes"] == result["tie_changes"]+result["sacrifices"]
    result.update(opportunities(rows))
    return result


def forecast(method, logs, perf, dev):
    """Keep observed start cost. Change only the expected exploit share for later steps."""
    tail = logs[-10:]
    learned = sum(b["greedy"] for b in tail)/100000
    cost = sum(b["seconds"] for b in tail)/100000
    extra = perf["greedy"]/1e6
    checkpoint = mean(b["save_s"] for b in logs[-3:])
    per_eval = sum(r["seconds"] for r in dev)/sum(r["steps"] for r in dev)
    model_size = model_path(method,LIMIT).stat().st_size
    checkpoint_size = (ROOT/method/"checkpoints/step-0200000.pt").stat().st_size
    for budget in (1000000,2000000,4000000):
        # Integral of 1-epsilon(t) from 200k to 500k, then constant 0.95.
        exploit = (300000*(.38+.95)/2 + (budget-500000)*.95)/(budget-LIMIT)
        seconds = sum(b["seconds"] for b in logs)+(budget-LIMIT)*(cost+(exploit-learned)*extra)
        saves = checkpoint*budget/10000
        count = 50*budget//100000
        # Reserve the two full checkpoints and a transient third, plus all 100k models.
        mib = (checkpoint_size*2+model_size*(1+budget//100000))/2**20
        for length in (400,600,1000):
            evaluate = per_eval*count*length
            yield dict(method=method, budget=budget, trials=5, eval_length=length,
                       seen_exploit=learned, future_exploit=exploit, eval_steps_per_s=1/per_eval,
                       train_h=5*seconds/3600, checkpoint_h=5*saves/3600, dev_h=5*evaluate/3600,
                       total_h=5*(seconds+saves+evaluate)/3600,
                       fixed100_h=5*100*length*per_eval/3600,
                       five_trial_mib=5*mib, scratch_mib=checkpoint_size/2**20)


def figures(metrics, logs, profile, probes):
    fig = Figure(figsize=(12,9),layout="constrained")
    for ax, (key,title) in zip(fig.subplots(3,2).flat, [
        ("score","Mean food / 50 development seeds"),("survival","Mean survival steps"),
        ("loop","Spatial recurrence rate"),("change_rate","Choice differs from immediate reward"),
        ("loss","Mean TD loss (10k blocks)"),("positive","Active hidden fraction (sampled candidates)")]):
        for method, color in zip(CHANNELS, ("#275783","#bb5122")):
            data = logs if key=="loss" else probes if key=="positive" else metrics
            subset = [r for r in data if r["method"]==method]
            ax.plot([r["step"]/1000 for r in subset],[r[key] for r in subset],label=method,color=color,
                    marker="o" if method=="AS1" else "x", lw=1.9)
        if key in ("score","survival","loop"):
            ax.axhline(metrics[0][key],color="#667280",ls="--",label="U=0")
        ax.set_xlabel("Environment transitions (thousands)")
        style(ax,title)
        ax.legend(frameon=False,fontsize=9)
    fig.savefig(PUBLIC/"pilot.png",dpi=150)
    fig = Figure(figsize=(12,5),layout="constrained")
    axes = fig.subplots(1,2)
    for ax, keys, title in [
        (axes[0],["generate","infer_host","greedy","encode"],"Online choice & storage / host µs"),
        (axes[1],["decode","expand","online192","target64","current64","backward_clip","optimizer"],
         "Isolated CUDA Graph / GPU µs")]:
        for i, data in enumerate(profile):
            ax.barh(np.arange(len(keys))+(i-.5)*.38,[data[k] for k in keys],height=.38,
                    color=("#275783","#bb5122")[i],label=data["method"])
        ax.set_yticks(range(len(keys)),keys)
        ax.invert_yaxis()
        style(ax,title)
        ax.legend(frameon=False)
    fig.savefig(PUBLIC/"timing.png",dpi=150)


def publish(p):
    p.stage("aggregation",detail="700件と U=0 参考値・学習時間および容量の試算")
    guard(p,256)
    PUBLIC.mkdir(exist_ok=True,parents=True)
    metrics, rows, hist, logs, forecasts = [], [], [], [], []
    profile = read(ROOT/"profile.json")
    probes = read(ROOT/"probes.json")
    def add(method,step,data):
        result = describe(method,step,data)
        metrics.append(result)
        lengths = Counter()
        for r in data["rows"]:
            lengths[r["length"]] += 1
            rows.append(dict(method=method, step=step, **{k:v for k,v in r.items() if k not in ("counts","actions")}))
        for length, n in sorted(lengths.items()):
            hist.append(dict(method=method, step=step, length=length, count=n, total=50))
    add("U0",0,read(ROOT/"immediate.json"))
    for method, perf in zip(CHANNELS,profile,strict=True):
        folder = ROOT/method
        assert read(folder/"verified.json")["exact"]
        for step in STAGES:
            add(method,step,read(folder/f"dev-{step}.json"))
        sample = [read(folder/f"log-{k}.json") for k in range(10000,LIMIT+1,10000)]
        for row in sample:
            row["terminal_fraction"] = 1-row["valid"]/(row["attempts"]*64)
        perf["encode"] = mean(r["encode_us"] for r in sample)
        perf["checkpoint_s"] = mean(r["save_s"] for r in sample)
        perf["train_s"] = sum(r["seconds"] for r in sample)
        perf["dev_s"] = sum(r["seconds"] for r in metrics if r["method"]==method)
        perf["valid"] = sum(r["valid"] for r in sample)
        perf["terminal_fraction"] = 1-perf["valid"]/(64*sum(r["attempts"] for r in sample))
        perf["max_rss"] = max(r["rss_mib"] for r in sample)
        perf["max_vram"] = max(r["vram_used_mib"] for r in sample)
        perf["min_commit"] = min(min(r["min_commit_mib"],r["commit_free_mib"]) for r in sample)
        logs.extend(sample)
        forecasts.extend(forecast(method,sample,perf,[r for r in metrics if r["method"]==method]))
    write_json(PUBLIC/"design.json", read(ROOT/"design.json"))
    for stem, data in (("comparison",metrics),("episodes",rows),("length",hist),("training",logs),
                       ("profile",profile),("probes",probes),("forecast",forecasts)):
        write_table(PUBLIC/stem,data)
    figures(metrics,logs,profile,probes)
    p.wait("集計完了","代表例の保存へ")


def replay(p):
    p.stage("replay",detail="現在盤面と抽選前3候補の再生照合")
    seed = PLAN["trace_seed"]
    with viewer(PUBLIC) as add:
        for method in CHANNELS:
            for step in STAGES:
                guard(p,256)
                p.update(detail=f"{method} {step:,} / 開発 seed {seed}")
                model = load(method,step)
                with OrderObservation(load_protocol().make_env()) as env:
                    row, frames = episode(env,seed,Scorer(model,"cuda"),capture=True)
                assert row == next(r for r in read(ROOT/method/f"dev-{step}.json")["rows"] if r["seed"]==seed)
                file = f"replays/{method}-{step}.json"
                saved = Replay(seed,load_protocol().config,tuple(row["actions"]))
                saved.save(PUBLIC/file)
                assert Replay.load(PUBLIC/file) == saved
                add(dict(condition="Afterstate", trial=method, transition=step, seed=seed,
                         file=file, steps=row["steps"], end=row["end_reason"],
                         score=row["food_eaten"], frames=frames))
    p.wait("14例の動作照合完了","追加テスト・報告書へ")
