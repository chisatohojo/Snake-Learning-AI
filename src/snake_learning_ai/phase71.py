"""Phase 7.1. Preserve the GA action cursor and use NEAT only at reproduction."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from . import phase70 as ga
from .diagnostics import records
from .evolution import COUNT, GA, N, PLAN as GA_PLAN, Evolution, atomic_save, ranking_key
from .neat import CFG, Innovations, Network, allocate, distances, initial, reproduce, speciate
from .observations import FeatureObservation
from .phase3 import configure, load_state, read
from .progress import Progress
from .training import resources, write_json

ROOT = Path("outputs/phase7_1")
PUBLIC = Path("docs/phase7_1-results")
TRIALS = ["NEAT-"+k for k in ga.SEEDS]
PLAN = dict(neat=CFG, reference=GA_PLAN)
IDENTITY = hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest()


def make_bank():
    bank = []
    with FeatureObservation(ga.PROTOCOL.make_env()) as env:
        for seed, row in zip(ga.PROTOCOL.seeds("development"), records("Wide-A", "development"), strict=True):
            if row["seed"] != seed:
                raise ValueError("Diagnostic split changed")
            obs, _ = env.reset(seed=seed)
            positions = np.linspace(0, len(row["actions"])-1, 10, dtype=int)
            for i, a in enumerate(row["actions"]):
                if i in positions:
                    bank.append(obs)
                obs = env.step(a)[0]
    data = np.stack(bank)
    if data.shape != (500, 11) or data.dtype != np.float32:
        raise ValueError("Diagnostic bank shape")
    path = ROOT/"bank.npy"
    if path.exists():
        np.testing.assert_array_equal(data, np.load(path))
    else:
        np.save(path, data)
    return data


def disagreement(actions):
    """Mean over observation and unordered pairs, weighted equally."""
    a = np.asarray(actions)
    if a.ndim != 2 or len(a) != N or not np.isin(a, [0, 1, 2]).all():
        raise ValueError("Unexpected action bank")
    equal = sum((a == k).sum(0)*((a == k).sum(0)-1) for k in range(3))
    return float(1-equal.mean()/(N*(N-1)))


class Agent(ga.Individual):
    def __init__(self, name, model):
        if model["identity"] != IDENTITY or ga.SEEDS[name[-1]] != model["training_seed"]:
            raise ValueError("Invalid NEAT individual")
        self.online = Network(model["genes"])
        self.name, self.protocol = name, ga.PROTOCOL

    def greedy(self, obs):
        return self.online.action(obs)


class Run(Evolution):
    def __init__(self, seed, bank=None):
        self.env = FeatureObservation(ga.PROTOCOL.make_env())
        self.seed, self.steps, self.generation, self.next_id = seed, 0, 1, N
        self.bank = np.load(ROOT/"bank.npy") if bank is None else bank
        self.draw, self.selection, self.variation, init = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
        self.book = Innovations()
        self.genes = [initial(self.book, init) for _ in range(N)]
        self.members = [dict(id=i, parents=[], age=0, mutations={}, parent_species=None) for i in range(N)]
        self.species, self.next_species = speciate(self.genes, {}, 1, 1)
        self.history, self.champions, self.development = [], [], []
        self.first_food = None
        self.profile = []
        self._begin()

    def _begin(self):
        for sid, s in self.species.items():
            for i in s["members"]:
                self.members[i]["species"] = sid
        self.networks = [Network(g) for g in self.genes]
        super()._begin()

    def _network(self, genome):
        return self.networks[len(self.rows)]

    def _action(self):
        return self.net.action(self.obs)

    def _complete(self):
        ranks, quota = allocate(self.species, self.rows, self.generation)
        membership = [o["species"] for o in self.members]
        scores = [r["fitness"] for r in self.rows]
        choices = []
        for row, net in zip(self.rows, self.networks, strict=True):
            row.update(net.stats)
            start = perf_counter()
            choices.append([net.action(x) for x in self.bank])
            self.profile.append(dict(generation=self.generation, id=row["id"], **net.stats,
                                     inputs=len(self.bank), seconds=perf_counter()-start))
        index = min(range(N), key=lambda j: ranking_key(self.rows[j]))
        top = self.rows[index]
        detail = []
        for sid, s in self.species.items():
            leader = self.rows[ranks[sid][0]]
            detail.append(dict(species=sid, size=len(s["members"]), born=s["born"],
                               age=self.generation-s["born"]+1, fitness=leader["fitness"], best=s["best"],
                               improved=s["improved"], quota=quota.get(sid, 0), extinct=sid not in quota,
                               champion=leader["id"], shared=sum(self.rows[i]["shared"] for i in s["members"])))
        changes = [o["mutations"] for o in self.members if not o["age"]]
        counts = {k: sum(len(m.get(k, [])) for m in changes) for k in (
            "nodes_added", "nodes_deleted", "edges_added", "edges_deleted", "toggled", "disabled_split")}
        item = dict(generation=self.generation, steps=self.steps, cost=self.steps-self.gen_start,
                    seeds=self.seeds, id=top["id"], origin=top["origin"], fitness=top["fitness"],
                    mean=mean(scores), median=median(scores), species=len(detail),
                    created=sum(s["age"] == 1 for s in detail), extinct=sum(s["extinct"] for s in detail),
                    species_stats=detail, disagreement=disagreement(choices), rows=self.rows,
                    **self.networks[index].stats, **distances(self.genes, membership), **counts)
        for key in self.networks[index].stats:
            item["mean_"+key] = mean(r[key] for r in self.rows)
        self.history.append(item)
        self.champions.append(self.genes[index])
        self.genes, self.members, self.next_id = reproduce(
            self.genes, self.rows, ranks, quota, self.next_id, self.book, self.selection, self.variation)
        self.generation += 1
        self.species, self.next_species = speciate(self.genes, self.species, self.generation, self.next_species)
        self._begin()

    def winner(self, budget):
        return dict(super().winner(budget), identity=IDENTITY)

    def save(self, folder):
        path = folder/f"step-{self.steps:07d}.pt"
        atomic_save(path, dict(identity=IDENTITY, plan=PLAN, seed=self.seed, genomes=self.genes,
                               winners=self.champions, metadata=json.dumps(self.metadata(), allow_nan=False),
                               profile=json.dumps(self.profile), random=self.rng_states(),
                               species=self.species, next_species=self.next_species,
                               links=self.book.links, splits=self.book.splits,
                               bank=hashlib.sha256(self.bank.tobytes()).hexdigest(),
                               observation=torch.from_numpy(self.obs)))
        for older in sorted(folder.glob("step-*.pt"))[:-2]:
            older.unlink()
        return path

    def restore(self, path):
        state = load_state(path)
        if ((state["identity"], state["plan"], state["seed"]) != (IDENTITY, PLAN, self.seed)
                or state["bank"] != hashlib.sha256(self.bank.tobytes()).hexdigest()):
            raise ValueError("NEAT checkpoint identity mismatch")
        self.genes, self.champions = state["genomes"], state["winners"]
        self.book.links, self.book.splits = state["links"], state["splits"]
        self.species, self.next_species = state["species"], state["next_species"]
        self.profile = json.loads(state["profile"])
        for key, value in json.loads(state["metadata"]).items():
            setattr(self, key, value)
        for g, saved in zip((self.draw, self.selection, self.variation), state["random"], strict=True):
            g.bit_generator.state = saved
        self.networks = [Network(g) for g in self.genes]
        self.net = self.networks[len(self.rows)]
        self._reset()
        for action in self.actions:
            self.obs, _, done, truncated, _ = self.env.step(action)
            if done or truncated:
                raise ValueError("Ended recovery prefix")
        np.testing.assert_array_equal(self.obs, state["observation"].numpy())
        if len(self.history) != len(self.champions) or self.generation != len(self.history)+1:
            raise ValueError("Invalid history")


def display(run):
    fields = ga.display(run)
    if run.rows:
        index = min(range(len(run.rows)), key=lambda i: ranking_key(run.rows[i]))
        best = run.networks[index].stats
    else:
        best = run.history[-1] if run.history else run.networks[0].stats
    fields.update(species=len(run.species), hidden=best["hidden"], enabled=best["enabled"],
                  method=f"NEAT 第{run.generation}世代 · {len(run.species)}種 · 個体 {len(run.rows)+1}/{N}",
                  detail=fields["detail"].split(" · ")[0]+f"　首位 隠れ {best['hidden']} / 有効接続 {best['enabled']}")
    return fields


def pilot(p):
    p.stage("pilot", method="NEAT / CPU", detail="共通 O1 観測の固定・世代途中の再現検証")
    bank = make_bank()
    design = dict(identity=IDENTITY, plan=PLAN, bank=hashlib.sha256(bank.tobytes()).hexdigest())
    if (ROOT/"design.json").exists() and read(ROOT/"design.json") != design:
        raise ValueError("Frozen design changed")
    write_json(ROOT/"design.json", design)
    run = Run(CFG["pilot_seed"])
    run.advance(2000)
    start = perf_counter()
    run.advance(52000)
    elapsed = perf_counter()-start
    result = dict(**design, speed=50000/elapsed, seconds=elapsed, generations=len(run.history), **resources("cpu"))
    path = run.save(ROOT/"pilot")
    restored = Run(run.seed)
    restored.restore(path)
    a, b = [], []
    run.advance(125000, trace=a, stop_at_generation=True)
    restored.advance(125000, trace=b, stop_at_generation=True)
    if (a != b or run.metadata() != restored.metadata() or run.rng_states() != restored.rng_states()
            or run.genes != restored.genes or run.species != restored.species
            or vars(run.book) != vars(restored.book) or run.generation <= result["generations"]+1):
        raise ValueError("Pilot resume mismatch")
    for instance in (run, restored):
        instance.env.close()
    write_json(ROOT/"pilot.json", result)
    print({k: v for k, v in result.items() if k != "plan"}, flush=True)
    p.wait("パイロットと復元検証済み", "NEAT 5 試行へ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "compare", "verify", "report", "replay"])
    mode = parser.parse_args().mode
    with Progress(ROOT, "7.1", resume=(ROOT/"status.json").exists(), total_trials=len(TRIALS),
                  total_transitions=ga.BUDGET*len(TRIALS), total_evaluations=8000) as p, configure("cpu", 1):
        if ga.available() < GA["commit_reserve_mib"]+512:
            p.wait("Windows コミット残量低下", "空き容量確保後に再開")
            return
        if mode == "pilot":
            return pilot(p)
        design = read(ROOT/"design.json")
        if (design != dict(identity=IDENTITY, plan=PLAN, bank=hashlib.sha256(np.load(ROOT/"bank.npy").tobytes()).hexdigest())
                or read(ROOT/"pilot.json")["identity"] != IDENTITY):
            raise ValueError("Frozen configuration mismatch")
        shared = dict(trials=TRIALS, root=ROOT, engine=Run, agent_factory=Agent)
        if mode == "train":
            return ga.train(p, **shared, telemetry=display, identity=IDENTITY)
        if any(read(ROOT/n/"finished.json")["steps"] != ga.BUDGET for n in TRIALS):
            raise ValueError("Unfinished NEAT trials")
        if mode in ("compare", "verify"):
            return ga.fixed(p, mode == "verify", **shared)
        if read(ROOT/"verified.json")["episodes"] != 3000:
            raise ValueError("Missing verification")
        if mode == "report":
            from .phase71_report import publish
        else:
            from .phase71_media import publish
        publish(p)


if __name__ == "__main__":
    main()
