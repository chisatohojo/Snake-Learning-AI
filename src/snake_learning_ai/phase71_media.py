"""Render the same development split as Phase 7.0 with node-level NEAT traces."""
import numpy as np
from matplotlib.figure import Figure

from .neat import INPUTS, OUTPUTS, order
from .phase3 import load_state, read
from .phase4_media import export
from .phase52_media import archive
from .phase70_media import capture
from .phase71 import Agent, IDENTITY, PUBLIC, ROOT, TRIALS, ga
from .replay import Replay


def layout(genes):
    # Disabled edges also run left-to-right. This is not active-path depth.
    levels = dict.fromkeys(INPUTS, 0)
    for j in order(genes):
        if j not in OUTPUTS:
            levels[j] = 1+max((levels[i] for i, k, _, _ in genes["edges"].values() if k == j), default=0)
    last = max(levels.values())+1
    levels.update(dict.fromkeys(OUTPUTS, last))
    coords = {}
    for k in range(last+1):
        column = sorted(i for i, level in levels.items() if level == k)
        for index, node in enumerate(column):
            coords[node] = [k/last, (index+0.5)/len(column)]
    return coords


def diagram(first, last):
    fig = Figure(figsize=(13, 6), layout="constrained")
    for ax, clip in zip(fig.subplots(1, 2), (first, last)):
        genome = clip["topology"]
        xy = clip["coords"]
        for i, j, weight, enabled in genome["edges"].values():
            ax.plot(*zip(xy[i], xy[j]), color=("#08786f" if weight > 0 else "#cb5c29") if enabled else "#8699a3",
                    lw=min(3, .5+abs(weight)*.65), alpha=.68, ls="-" if enabled else "--")
        for node, (x, y) in xy.items():
            ax.text(x, y, str(node), ha="center", va="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.32", fc="#1e4058" if node < 14 else "#684995", ec="white"))
        ax.set_title(f"{clip['trial']}   G{clip['generation']}   /   {len(genome['nodes'])-3} hidden")
        ax.set(xlim=(-.1, 1.1), ylim=(1, 0))
        ax.axis("off")
    fig.suptitle("Inputs 0–10  →  tanh  →  linear 11–13     ·     teal +    orange −    dashed disabled")
    fig.savefig(PUBLIC/"network.png", dpi=140)


def record(library, name, model, step, mode, seed, sample, expected=None):
    agent = Agent(name, model)
    clip = capture(library, agent, step, mode, seed, model=model, sample=sample, expected=expected)
    genes = model["genes"]
    clip.update(family="NEAT", topology=genes, coords=layout(genes))
    for frame in clip["frames"]:
        values = agent.online.values(np.asarray(frame[11]))
        if any(abs(values[j]-v) > 1e-5 for j, v in zip(OUTPUTS, frame[6:9])):
            raise ValueError("Replay preference mismatch")
        frame.append([round(values[j], 7) for j in sorted(genes["nodes"])])
    return clip


def publish(p):
    seed = ga.GA["replay_seed"]
    library = ROOT/"video"
    full, featured = [], []

    def add(clip, public):
        full.append(clip)
        if public:
            featured.append(clip)
            Replay.load(library/clip["file"]).save(PUBLIC/clip["file"])

    for name in TRIALS:
        key = name[-1]
        p.stage("replay", trial=name, seed=ga.SEEDS[key], method="NEAT / GA / O1-DDQN",
                detail=f"{name} 世代別ネットワークとノード出力の検証")
        state = load_state(sorted((ROOT/name/"checkpoints").glob("step-*.pt"))[-1])
        history = read(ROOT/name/"history.json")
        for step in [1000000, 0]+[t for t in ga.DEV if t != 1000000]:
            model = load_state(ROOT/name/"models"/f"model-{step:07d}.pt")
            rows = read(ROOT/name/f"development-{step}.json") if step else []
            for mode in ga.MODES:
                clip = record(library, name, model, step, mode, seed, "budget" if step else "initial",
                              next((r for r in rows if r["seed"] == seed and mode == "M0"), None))
                if step == 0 and mode == "M0":
                    clip["trend"] = [[r["steps"], r["fitness"], r["mean"]] for r in history]
                    initial = clip
                if step == ga.BUDGET and mode == "M0" and name == TRIALS[0]:
                    diagram(initial, clip)
                add(clip, step in (0, 100000, 500000, 1000000, 1500000, 2000000))
            if step == ga.BUDGET:
                for kind, choose in (("best", max), ("worst", min)):
                    example = choose(rows, key=lambda r: r["food_eaten"])
                    add(record(library, name, model, step, "M0", example["seed"], kind, example), True)
        examples = {1, len(history), max(history, key=lambda r: r["hidden"])["generation"]}
        for row, genes in zip(history, state["winners"], strict=True):
            model = dict(row, training_seed=ga.SEEDS[key], identity=IDENTITY, genes=genes)
            add(record(library, name, model, row["steps"], "M0", seed, "generation"),
                row["generation"] in examples)
        print(name, len(full), flush=True)
    export(PUBLIC, featured+archive(ga.PUBLIC, PUBLIC, public=PUBLIC))
    export(library, full+archive(ga.ROOT/"video", library, public=PUBLIC))
    p.wait("公開版と全世代版の作成完了", "全テストと Git 反映")
