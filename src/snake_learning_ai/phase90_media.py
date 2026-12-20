"""Four fixed training budgets, common development replay and labeled fixed examples."""
from contextlib import contextmanager
from importlib.resources import files
import json
from statistics import median

from .phase3 import read
from .phase4_media import save_clip
from .phase43 import MODES
from .phase51_analysis import check_reference
from .phase52_analysis import describe
from .phase52_media import annotate
from .phase62_analysis import analyze
from .phase63_media import encode, record
from .phase90 import END, FIXED, NAMES, PERIOD, PUBLIC, ROOT, SEEDS, agent, weights
from .replay import Replay
from .training_report import write_csv


def examples(rows):
    ordinary = [r for r in rows if r["transition"] == END and r["evaluation"] == "M0"]
    typical = median(r["food_eaten"] for r in ordinary)
    failures = [r for r in ordinary if r["end_reason"] == "self_collision"]
    return {
        "固定最高点": max(rows, key=lambda r: r["food_eaten"]),
        "固定最長生存": max(rows, key=lambda r: r["survival_steps"]),
        "400万 M0 最高点": max(ordinary, key=lambda r: r["food_eaten"]),
        "400万 M0 典型的な自己衝突": min(failures, key=lambda r: abs(r["food_eaten"]-typical)),
    }


def make_clip(library, model, seed, mode, label, saved):
    row, values = record(model, seed, mode)
    if saved:
        check_reference(row, saved)
        if "digest" in saved and describe(row, "R0")["digest"] != saved["digest"]:
            raise ValueError("Replay diverged from fixed evaluation")
    clip = save_clip(library, row, "wide-"+mode+"-"+str(seed), model.steps)
    annotate(clip, row, "R0")
    events = analyze(row, dict(move=0., revisit=0.), clip["frames"])
    for frame, vector in zip(clip["frames"], values, strict=True):
        frame.extend([encode(vector), int((vector > 0).sum()), 0])
    clip.update(series="activation-wide", example=label, group="wide", reward="R0",
                activation="ReLU", training_seed=model.seed, revisits=events["o2_revisits"],
                period=events["cycle_period"])
    return clip


@contextmanager
def viewer(folder):
    """Stream the full set so hundreds of activation sequences do not coexist in RAM."""
    folder.mkdir(exist_ok=True, parents=True)
    template = files("snake_learning_ai").joinpath("viewer.html").read_text(encoding="utf-8")
    start, end = template.split("__CLIPS__")
    metadata = []
    temporary = folder/"viewer.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(start+"[")
        def add(clip):
            if metadata:
                stream.write(",")
            stream.write(json.dumps(clip, separators=(",", ":"), allow_nan=False))
            metadata.append({k: v for k, v in clip.items() if k not in ("frames", "windows", "counterfactual")})
        yield add
        stream.write("]"+end)
    write_csv(folder/"clips.csv", metadata)
    temporary.replace(folder/"viewer.html")


def publish(p):
    seed = 1000000
    library = ROOT/"video"
    rows = read(ROOT/"episodes.json")
    featured = examples(rows)
    fixed = {(r["policy"], r["transition"], r["seed"], r["evaluation"]): r for r in rows}
    with viewer(library) as full, viewer(PUBLIC) as public:
        def add(clip, show):
            full(clip)
            if show:
                Replay.load(library/clip["file"]).save(PUBLIC/clip["file"])
                public(clip)
        for name in NAMES:
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], method="Wide DDQN / 10万刻み",
                    detail=f"{name} 開発 seed 共通リプレイ・最終隠れ層の照合")
            for step in range(END, 0, -PERIOD):
                model = agent(name, "cuda", step)
                development = weights(name, step).parents[1]/f"development-{step}"/"episodes.json"
                expected = next(r for r in read(development) if r["seed"] == seed)
                for mode in MODES:
                    clip = make_clip(library, model, seed, mode, "共通盤面", expected if mode == "M0" else None)
                    add(clip, step in FIXED or (name == NAMES[0] and mode == "M0"))
            print(name, flush=True)
        for label, example in featured.items():
            name, step, seed = example["policy"], example["transition"], example["seed"]
            p.stage("replay", trial=name, seed=SEEDS[name[-1]], detail=f"{label} / {name} / {step:,}")
            model = agent(name, "cuda", step)
            for mode in MODES:
                clip = make_clip(library, model, seed, mode, label, fixed[name, step, seed, mode])
                add(clip, True)
    write_csv(PUBLIC/"examples.csv", [dict(example=k, **v) for k, v in featured.items()])
    p.wait("リプレイ全時点と代表例の作成完了", "検証・Git 反映へ")
