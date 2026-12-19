"""Development-only GA and DDQN comparisons with exact O1 inputs."""
from .evolution import IDENTITY
from .phase3 import Agent, load_state, read
from .phase4 import model_path as historical
from .phase4_media import export, save_clip
from .phase51_analysis import check_reference
from .phase52_media import annotate
from .phase70 import (BUDGET, DEV, GA, MODES, PROTOCOL, PUBLIC, ROOT, SEEDS, TRIALS,
                      FeatureObservation, Individual, checkpoint_dir, model_path, play)
from .phase70_report import dev_control
from .replay import Replay


class Capture(FeatureObservation):
    def __init__(self):
        super().__init__(PROTOCOL.make_env())
        self.inputs = []

    def observation(self, observation):
        vector = super().observation(observation)
        self.inputs.append(vector.tolist())
        return vector


def capture(folder, agent, step, mode, seed, *, model=None, sample="budget", expected=None):
    if seed not in PROTOCOL.seeds("development"):
        raise ValueError("Development episodes only")
    with Capture() as env:
        row = play(agent, env, seed, mode)
    if expected:
        check_reference(row, expected)
    clip = save_clip(folder, row, f"evo-{sample}-{mode}-{seed}", step)
    annotate(clip, row, "O1")
    for frame, obs in zip(clip["frames"], env.inputs[:-1], strict=True):
        frame.append(obs)
    ga = model is not None
    title = {"budget": "予算", "initial": "初期", "best": "好例", "worst": "低得点",
             "generation": "世代"}[sample]
    generation = model["generation"] if ga else None
    clip.update(series="evolution", family="GA" if ga else "DDQN", sample=sample,
                training_seed=SEEDS[agent.name[-1]], generation=generation,
                individual=model["id"] if ga else None, fitness=model["fitness"] if ga else None,
                selected=model["steps"] if ga else step, origin=model["origin"] if ga else None,
                trend=None, example=f"{title} G{generation}" if ga else "O1 比較")
    return clip


def publish(p):
    seed = GA["replay_seed"]
    library = ROOT/"video"
    full, featured = [], []

    def add(clip, public):
        full.append(clip)
        if public:
            featured.append(clip)
            Replay.load(library/clip["file"]).save(PUBLIC/clip["file"])

    for name in TRIALS:
        key = name[-1]
        p.stage("replay", trial=name, seed=SEEDS[key], method="GA / O1-DDQN",
                detail=f"{name} 同一開発 seed・初期個体・世代別の比較")
        state = load_state(sorted(checkpoint_dir(name).glob("step-*.pt"))[-1])
        history = read(ROOT/name/"history.json")
        for step in [1000000, 0]+[t for t in DEV if t != 1000000]:
            model = load_state(model_path(name, step))
            agent = Individual(name, model)
            public = step in (0, 100000, 500000, 1000000, 1500000, 2000000)
            rows = read(ROOT/name/f"development-{step}.json") if step else []
            for mode in MODES:
                clip = capture(library, agent, step, mode, seed, model=model,
                               sample="budget" if step else "initial",
                               expected=next((r for r in rows if r["seed"] == seed and mode == "M0"), None))
                if step == 0 and mode == "M0":
                    clip["trend"] = [[r["steps"], r["fitness"], r["mean"]] for r in history]
                add(clip, public)
            if step == BUDGET:
                for kind, choose in (("best", max), ("worst", min)):
                    example = choose(rows, key=lambda r: r["food_eaten"])
                    add(capture(library, agent, step, "M0", example["seed"], model=model,
                                sample=kind, expected=example), True)
            if 0 < step <= 1000000:
                reference = Agent(historical("DDQN-"+key, step), "cpu")
                for mode in MODES:
                    expected = next(r for r in dev_control(key, step) if r["seed"] == seed) if mode == "M0" else None
                    add(capture(library, reference, step, mode, seed, expected=expected), public)
        for row, genes in zip(history, state["winners"], strict=True):
            model = dict(row, training_seed=SEEDS[key], identity=IDENTITY, genes=genes)
            add(capture(library, Individual(name, model), row["steps"], "M0", seed,
                        model=model, sample="generation"), False)
        print(name, len(full), flush=True)
    export(PUBLIC, featured)
    export(library, full)
    p.wait("進化リプレイの作成完了", "テストと Git 反映")
