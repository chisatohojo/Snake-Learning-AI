"""Transition-exact neuroevolution on the original O1 environment."""
import hashlib
import json
import math
import os
from importlib.resources import files

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .dqn import network, settings
from .observations import FeatureObservation
from .phase3 import load_state
from .protocol import load_protocol

GA = json.loads(files("snake_learning_ai").joinpath("configs", "phase70.json").read_text(encoding="utf-8"))
PLAN = dict(ga=GA, protocol=load_protocol().settings)
IDENTITY = hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest()
N = GA["population"]
COUNT = GA["episodes"]
WIDTHS = GA["architecture"]


def population(seed):
    if WIDTHS != settings()["architecture"]:
        raise ValueError("Expected the original O1 MLP")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        return torch.stack([parameters_to_vector(network(GA).parameters()) for _ in range(N)])


def policy(genes, device="cpu"):
    if genes.shape != (GA["parameters"],) or genes.dtype != torch.float32:
        raise ValueError("Invalid genome")
    with torch.random.fork_rng(devices=[]):
        net = network(GA).eval().requires_grad_(False)
    vector_to_parameters(genes.clone(), net.parameters())
    return net.to(device)


def layers(vector):
    offset = 0
    for fan, out in zip(WIDTHS, WIDTHS[1:]):
        end = offset + fan*out
        yield vector[offset:end].reshape(out, fan), vector[end:end+out]
        offset = end+out


def crossover(left, right, rng):
    child = left.copy()
    for (weights, bias), (other, other_bias) in zip(layers(child), layers(right)):
        take = rng.random(len(bias)) < .5
        weights[take] = other[take]
        bias[take] = other_bias[take]
    return child


def mutate(child, rng):
    changes = 0
    for weights, bias in layers(child):
        sigma = GA["sigma_numerator"]/math.sqrt(weights.shape[1])
        for array in (weights, bias):
            mask = rng.random(array.shape) < GA["mutation"]
            count = int(mask.sum())
            array[mask] += rng.normal(0, sigma, count)
            changes += count
    return changes


def ranking_key(row):
    return -row["fitness"], -row["positive"], row["timeouts"], row["id"]


def tournament(rows, rng):
    candidates = rng.choice(len(rows), size=GA["tournament"], replace=False)
    return min(map(int, candidates), key=lambda i: ranking_key(rows[i]))


def breed(genes, rows, next_id, selection, variation):
    if len(rows) != N or any(len(r["scores"]) != COUNT for r in rows):
        raise ValueError("Cannot rank an incomplete generation")
    order = sorted(range(N), key=lambda i: ranking_key(rows[i]))
    children = torch.empty_like(genes)
    info = []
    for pos, i in enumerate(order[:GA["elites"]]):
        children[pos].copy_(genes[i])
        info.append(dict(rows[i]["origin"], age=rows[i]["origin"]["age"]+1))
    source = genes.numpy()
    while len(info) < N:
        a = tournament(rows, selection)
        parents = [a]
        crossed = bool(variation.random() < GA["crossover"])
        if crossed:
            b = tournament(rows, selection)
            parents.append(b)
            child = crossover(source[a], source[b], variation)
        else:
            child = source[a].copy()
        changed = mutate(child, variation)
        children[len(info)].copy_(torch.from_numpy(child))
        info.append(dict(id=next_id, parents=[rows[i]["id"] for i in parents],
                         parent_fitness=[rows[i]["fitness"] for i in parents],
                         crossed=crossed, mutations=changed, age=0))
        next_id += 1
    return children, info, next_id


def diversity(genes):
    distances = torch.pdist(genes)
    return dict(mean_distance=float(distances.mean()), min_distance=float(distances.min()),
                max_distance=float(distances.max()), gene_sd=float(genes.std(0, unbiased=False).mean()))


def atomic_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    check = load_state(temp)
    for k, value in data.items():
        if isinstance(value, torch.Tensor):
            if not torch.equal(value, check[k]):
                raise ValueError("Genome verification failed")
        elif value != check[k]:
            raise ValueError("Metadata verification failed")
    os.replace(temp, path)


class Evolution:
    """Only fitness episodes advance steps. A cursor always points to the next action."""

    def __init__(self, seed, device="cpu"):
        self.device = device
        self.env = FeatureObservation(load_protocol().make_env())
        self.genes = population(seed)
        self.draw, self.selection, self.variation = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
        self.seed, self.steps, self.generation, self.next_id = seed, 0, 1, N
        self.members = [dict(id=i, parents=[], parent_fitness=[], crossed=False, mutations=0, age=0)
                        for i in range(N)]
        self.history, self.champions, self.development = [], [], []
        self.first_food = None
        self._begin()

    def _begin(self):
        self.rows, self.scores, self.endings, self.actions = [], [], [], []
        training = load_protocol().seeds("training")
        self.seeds = (self.draw.choice(len(training), COUNT, replace=False) + training.start).tolist()
        self.gen_start = self.steps
        self._reset()

    def _network(self, genome):
        return policy(genome, self.device)

    def _action(self):
        return int(self.net(torch.from_numpy(self.obs).to(self.device)).argmax())

    def _reset(self):
        self.obs, _ = self.env.reset(seed=self.seeds[len(self.scores)])
        if not self.scores:
            self.net = self._network(self.genes[len(self.rows)])

    def _complete(self):
        scores = np.array([r["fitness"] for r in self.rows])
        i = min(range(N), key=lambda j: ranking_key(self.rows[j]))
        top = self.rows[i]
        result = dict(generation=self.generation, steps=self.steps, cost=self.steps-self.gen_start,
                      seeds=self.seeds, id=top["id"], origin=top["origin"], fitness=top["fitness"],
                      mean=float(scores.mean()), median=float(np.median(scores)), sd=float(scores.std()),
                      **diversity(self.genes))
        self.history.append(dict(result, rows=self.rows))
        self.champions.append(self.genes[i].clone())
        self.genes, self.members, self.next_id = breed(
            self.genes, self.rows, self.next_id, self.selection, self.variation)
        self.generation += 1
        self._begin()

    @torch.no_grad()
    def advance(self, limit, *, stop_at_generation=False, trace=None):
        if not self.steps <= limit <= GA["budget"]:
            raise ValueError("Invalid transition boundary")
        while self.steps < limit:
            action = self._action()
            if trace is not None:
                trace.append(action)
            self.actions.append(action)
            self.obs, reward, ended, truncated, info = self.env.step(action)
            self.steps += 1
            if reward > 0 and self.first_food is None:
                self.first_food = self.steps
            if not (ended or truncated):
                continue
            self.actions = []
            self.scores.append(info["food_eaten"])
            self.endings.append(info["end_reason"])
            if len(self.scores) == COUNT:
                origin = self.members[len(self.rows)]
                self.rows.append(dict(origin=origin, id=origin["id"], scores=self.scores, endings=self.endings,
                                      fitness=sum(self.scores)/COUNT, positive=sum(v > 0 for v in self.scores),
                                      timeouts=self.endings.count("no_food_limit")))
                self.scores, self.endings = [], []
            if len(self.rows) == N:
                self._complete()
                if stop_at_generation:
                    break
            else:
                self._reset()

    def winner(self, budget):
        for i in reversed(range(len(self.history))):
            row = self.history[i]
            if row["steps"] <= budget:
                return dict(identity=IDENTITY, training_seed=self.seed, budget=budget, genes=self.champions[i],
                            **{k: row[k] for k in ("generation", "steps", "id", "fitness", "origin")})
        raise ValueError("No completed generation at budget")

    def metadata(self):
        fields = ("steps", "generation", "next_id", "members", "history", "development", "first_food",
                  "seeds", "gen_start", "rows", "scores", "endings", "actions")
        return {k: getattr(self, k) for k in fields}

    def rng_states(self):
        return [g.bit_generator.state for g in (self.draw, self.selection, self.variation)]

    def save(self, folder):
        path = folder/f"step-{self.steps:07d}.pt"
        winners = torch.stack(self.champions) if self.champions else self.genes[:0].clone()
        atomic_save(path, dict(identity=IDENTITY, plan=PLAN, seed=self.seed, genomes=self.genes,
                               winners=winners, metadata=json.dumps(self.metadata(), allow_nan=False),
                               random=self.rng_states(), observation=torch.from_numpy(self.obs)))
        for older in sorted(folder.glob("step-*.pt"))[:-2]:
            older.unlink()
        return path

    def restore(self, path):
        state = load_state(path)
        if (state["identity"], state["plan"], state["seed"]) != (IDENTITY, PLAN, self.seed):
            raise ValueError("GA checkpoint identity mismatch")
        self.genes = state["genomes"]
        self.champions = list(state["winners"].unbind())
        for key, value in json.loads(state["metadata"]).items():
            setattr(self, key, value)
        for g, saved in zip((self.draw, self.selection, self.variation), state["random"], strict=True):
            g.bit_generator.state = saved
        self.net = policy(self.genes[len(self.rows)], self.device)
        self._reset()
        for action in self.actions:
            self.obs, _, done, truncated, _ = self.env.step(action)
            if done or truncated:
                raise ValueError("Ended episode in recovery prefix")
        np.testing.assert_array_equal(self.obs, state["observation"].numpy())
        if len(self.history) != len(self.champions) or self.generation != len(self.history)+1:
            raise ValueError("Invalid generation history")
