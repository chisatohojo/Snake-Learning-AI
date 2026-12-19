"""Feed-forward NEAT with permanent link/split markers and explicit species quotas."""
from copy import deepcopy
from importlib.resources import files
from itertools import combinations
import json
import math
from statistics import mean

import torch

from .evolution import N, ranking_key

CFG = json.loads(files("snake_learning_ai").joinpath("configs", "phase71.json").read_text(encoding="utf8"))
INPUTS = tuple(range(CFG["inputs"]))
OUTPUTS = tuple(range(len(INPUTS), len(INPUTS)+CFG["outputs"]))


class Innovations:
    def __init__(self):
        self.links = {}
        self.splits = {}

    def link(self, source, dest):
        return self.links.setdefault((source, dest), len(self.links))

    def split(self, marker):
        return self.splits.setdefault(marker, len(INPUTS)+len(OUTPUTS)+len(self.splits))


def random_value(rng):
    return float(rng.normal(0., CFG["initial_std"]))


def initial(book, rng):
    return dict(nodes={j: random_value(rng) for j in OUTPUTS},
                edges={book.link(i, j): [i, j, random_value(rng), True] for i in INPUTS for j in OUTPUTS})


def order(g):
    """Include disabled edges in the DAG invariant so reactivation is always legal."""
    pending = {node: set() for node in g["nodes"]}
    for i, j, _, _ in g["edges"].values():
        if i in OUTPUTS or j not in pending or (i not in INPUTS and i not in pending):
            raise ValueError("Invalid endpoint")
        if i not in INPUTS:
            pending[j].add(i)
    result = []
    while pending:
        ready = sorted(k for k, sources in pending.items() if not sources)
        if not ready:
            raise ValueError("Cyclic genome")
        result.extend(ready)
        for k in ready:
            del pending[k]
        for sources in pending.values():
            sources.difference_update(ready)
    return result


class Network:
    def __init__(self, g):
        self.nodes = []
        depth = dict.fromkeys(INPUTS, 0)
        links = {j: [] for j in g["nodes"]}
        for _, (i, j, w, enabled) in sorted(g["edges"].items()):
            if enabled:
                links[j].append((i, w))
        for node in order(g):
            self.nodes.append((node, g["nodes"][node], links[node], node not in OUTPUTS))
            depth[node] = 1+max((depth[i] for i, _ in links[node]), default=0)
        self.stats = dict(hidden=len(links)-len(OUTPUTS), nodes=len(links)+len(INPUTS),
                          edges=len(g["edges"]), enabled=sum(map(len, links.values())),
                          depth=max(depth[j] for j in OUTPUTS))

    def values(self, obs):
        x = dict(enumerate(obs.tolist()))
        for j, bias, inputs, hidden in self.nodes:
            v = bias
            for i, w in inputs:
                v += w*x[i]
            x[j] = math.tanh(v) if hidden else v
        return x

    def action(self, obs):
        x = self.values(obs)
        return max(OUTPUTS, key=x.__getitem__)-OUTPUTS[0]

    def __call__(self, tensor):
        x = self.values(tensor)
        return torch.tensor([x[j] for j in OUTPUTS], dtype=torch.float64)


def add_connection(g, book, i, j, weight):
    if any((a, b) == (i, j) for a, b, _, _ in g["edges"].values()):
        return False
    # Check the proposed graph before assigning an innovation.
    trial = dict(g, edges={**g["edges"], -1: [i, j, weight, True]})
    try:
        order(trial)
    except ValueError:
        return False
    g["edges"][book.link(i, j)] = [i, j, weight, True]
    return True


def split(g, book, marker):
    edge = g["edges"][marker]
    if not edge[3] or book.splits.get(marker) in g["nodes"]:
        return False
    i, j, weight, _ = edge
    node = book.split(marker)
    edge[3] = False
    g["nodes"][node] = 0.
    g["edges"][book.link(i, node)] = [i, node, 1., True]
    g["edges"][book.link(node, j)] = [node, j, weight, True]
    return True


def remove_node(g, node):
    if node in OUTPUTS or node not in g["nodes"]:
        raise ValueError("Only hidden nodes can be deleted")
    del g["nodes"][node]
    g["edges"] = {k: e for k, e in g["edges"].items() if node not in e[:2]}


def cross(fitter, other, rng):
    child = deepcopy(fitter)
    for node in sorted(child["nodes"].keys() & other["nodes"].keys()):
        if rng.random() < .5:
            child["nodes"][node] = other["nodes"][node]
    for marker in sorted(child["edges"].keys() & other["edges"].keys()):
        a, b = child["edges"][marker], other["edges"][marker]
        if a[:2] != b[:2]:
            raise ValueError("Conflicting innovation")
        if rng.random() < .5:
            a[2] = b[2]
        if not (a[3] and b[3]):
            a[3] = bool(rng.random() >= CFG["disable_if_either"])
    return child


def mutate(g, book, rng, cfg=CFG):
    changes = dict(weight_change=[], weight_reset=[], bias_change=[], bias_reset=[], toggled=[],
                   nodes_added=[], nodes_deleted=[], edges_added=[], edges_deleted=[], disabled_split=[])
    def scalar(kind, key, value):
        u = rng.random()
        if u < cfg[kind+"_change"]:
            changes[kind+"_change"].append(key)
            value += float(rng.normal(0., cfg[kind+"_sigma"]))
        elif u < cfg[kind+"_change"]+cfg[kind+"_reset"]:
            changes[kind+"_reset"].append(key)
            value = random_value(rng)
        return max(-cfg["clip"], min(value, cfg["clip"]))

    for key, edge in g["edges"].items():
        edge[2] = scalar("weight", key, edge[2])
        if rng.random() < cfg["toggle"]:
            changes["toggled"].append(key)
            edge[3] = not edge[3]
    for key, value in g["nodes"].items():
        g["nodes"][key] = scalar("bias", key, value)

    def pick(items):
        return items[int(rng.integers(len(items)))]

    if rng.random() < cfg["add_node"]:
        candidates = [k for k, e in g["edges"].items() if e[3] and book.splits.get(k) not in g["nodes"]]
        if candidates:
            key = pick(candidates)
            split(g, book, key)
            changes["nodes_added"].append(book.splits[key])
            changes["disabled_split"].append(key)
            changes["edges_added"].extend(list(g["edges"])[-2:])
    hidden = sorted(g["nodes"].keys()-set(OUTPUTS))
    if rng.random() < cfg["delete_node"] and hidden:
        node = pick(hidden)
        changes["nodes_deleted"].append(node)
        changes["edges_deleted"].extend(k for k, e in g["edges"].items() if node in e[:2])
        remove_node(g, node)
        hidden.remove(node)
    if rng.random() < cfg["add_edge"]:
        occupied = {(i, j) for i, j, _, _ in g["edges"].values()}
        options = [(i, j) for i in [*INPUTS, *hidden] for j in g["nodes"] if i != j and (i, j) not in occupied]
        rng.shuffle(options)
        for i, j in options:
            if add_connection(g, book, i, j, random_value(rng)):
                changes["edges_added"].append(book.link(i, j))
                break
    if rng.random() < cfg["delete_edge"] and g["edges"]:
        marker = pick(list(g["edges"]))
        del g["edges"][marker]
        changes["edges_deleted"].append(marker)
    return changes


def distance(a, b):
    total = 0.
    for group in ("nodes", "edges"):
        x, y = a[group], b[group]
        difference = CFG["disjoint"]*len(x.keys() ^ y.keys())
        for key in sorted(x.keys() & y.keys()):
            if group == "nodes":
                difference += CFG["weight_difference"]*abs(x[key]-y[key])
            else:
                i, j = x[key], y[key]
                difference += CFG["weight_difference"]*abs(i[2]-j[2])
                difference += CFG["enabled_mismatch"]*(i[3] != j[3])
        total += difference/max(len(x), len(y), 1)
    return total


def speciate(genes, species, generation, next_id, threshold=CFG["threshold"]):
    """Anchor surviving species to the nearest descendant of their previous representative."""
    active = {}
    incoming = set(range(len(genes)))
    for sid in sorted(species):
        s = species[sid]
        candidates = [i for i in incoming if genes[i]["lineage"] == sid]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda i: (distance(genes[i], s["rep"]), i))
        incoming.remove(nearest)
        active[sid] = dict(s, rep=genes[nearest], members=[nearest])
    for i in sorted(incoming):
        dist, sid = min(((distance(genes[i], s["rep"]), k) for k, s in active.items()),
                        default=(math.inf, -1))
        if dist < threshold:
            active[sid]["members"].append(i)
        else:
            active[next_id] = dict(rep=genes[i], members=[i], born=generation, best=-1.,
                                   improved=generation, history=[])
            next_id += 1
    return active, next_id


def allocate(species, rows, generation):
    ranks = {}
    for sid, s in species.items():
        indices = sorted(s["members"], key=lambda i: ranking_key(rows[i]))
        ranks[sid] = indices
        for i in indices:
            rows[i]["shared"] = rows[i]["fitness"]/len(indices)
        top = rows[indices[0]]["fitness"]
        s["history"].append(top)
        if top > s["best"]:
            s.update(best=top, improved=generation)
    order_ids = sorted(species, key=lambda k: ranking_key(rows[ranks[k][0]]))
    alive = [k for k in order_ids if k in order_ids[:CFG["protect"]]
             or generation-species[k]["improved"] < CFG["stagnation"]]
    if not alive or len(alive) > N:
        raise ValueError("Invalid survivor count, refusing to reset the trial")
    weights = {k: sum(rows[i]["shared"] for i in ranks[k]) for k in alive}
    if not sum(weights.values()):
        weights = dict.fromkeys(alive, 1.)
    extra = N-len(alive)*CFG["elite"]
    shares = {k: extra*w/sum(weights.values()) for k, w in weights.items()}
    quota = {k: CFG["elite"]+math.floor(v) for k, v in shares.items()}
    for k in sorted(alive, key=lambda k: -(shares[k] % 1))[:N-sum(quota.values())]:
        quota[k] += 1
    return ranks, quota


def reproduce(genes, rows, ranks, quota, next_id, book, selection, variation):
    offspring, origins = [], []
    for sid, count in quota.items():
        ranked = ranks[sid]
        best = ranked[0]
        offspring.append(dict(genes[best], lineage=sid))
        origins.append(dict(rows[best]["origin"], age=rows[best]["origin"]["age"]+1))
        pool = ranked[:math.ceil(len(ranked)*CFG["survival"])]
        for _ in range(count-1):
            a, b = sorted(selection.choice(pool, 2, replace=True).tolist(), key=lambda i: ranking_key(rows[i]))
            child = cross(genes[a], genes[b], variation)
            child["lineage"] = sid
            mutations = mutate(child, book, variation)
            offspring.append(child)
            origins.append(dict(id=next_id, parents=[rows[a]["id"], rows[b]["id"]], age=0,
                                parent_species=sid, mutations=mutations))
            next_id += 1
    if len(offspring) != N:
        raise ValueError("Population drift")
    return offspring, origins, next_id


def distances(genes, membership):
    intra, inter = [], []
    for i, j in combinations(range(len(genes)), 2):
        target = intra if membership[i] == membership[j] else inter
        target.append(distance(genes[i], genes[j]))
    return dict(within=mean(intra) if intra else None, between=mean(inter) if inter else None,
                overall=mean(intra+inter))
