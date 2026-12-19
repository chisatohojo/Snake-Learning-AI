from copy import deepcopy
from itertools import product

import numpy as np
import pytest
import torch

from snake_learning_ai.evolution import population, policy
from snake_learning_ai.neat import (
    CFG, INPUTS, OUTPUTS, Innovations, Network, add_connection, allocate, cross, distance,
    initial, mutate, order, remove_node, speciate, split,
)
from snake_learning_ai.phase71 import Run, disagreement, ga
from snake_learning_ai.phase71_control import actions

BANK = np.random.default_rng(101).normal(size=(12, 11)).astype(np.float32)


def test_minimal_topology_and_linear_preference():
    book = Innovations()
    rng = np.random.default_rng(1)
    a, b = initial(book, rng), initial(book, rng)
    assert list(book.links) == list(product(INPUTS, OUTPUTS))
    assert a != b and len(a["nodes"]) == 3 and len(a["edges"]) == 33
    assert list(a["edges"]) == list(b["edges"]) and all(e[3] for e in a["edges"].values())
    x = BANK[0]
    v = Network(a).values(x)
    for k in OUTPUTS:
        assert v[k] == pytest.approx(a["nodes"][k]+sum(float(x[i])*w for i, j, w, _ in a["edges"].values() if j == k))
    assert Network(dict(nodes=dict.fromkeys(OUTPUTS, 1.), edges={})).action(x) == 0


def test_innovation_split_alignment_delete_and_readd():
    book = Innovations()
    a = initial(book, np.random.default_rng(3))
    b = deepcopy(a)
    for g in (a, b):
        assert split(g, book, 1)
        assert not split(g, book, 1) and not g["edges"][1][3]
    assert a == b and book.splits[1] == 14 and len(book.links) == 35
    assert Network(a).stats == dict(nodes=15, hidden=1, edges=35, enabled=34, depth=2)
    assert Network(a).values(BANK[0])[14] == pytest.approx(np.tanh(float(BANK[0, 0])))
    remove_node(a, 14)
    assert len(a["edges"]) == 33
    a["edges"][1][3] = True
    assert split(a, book, 1) and a == b
    with pytest.raises(ValueError):
        remove_node(a, 11)


def test_disabled_edges_cannot_form_cycles():
    book = Innovations()
    g = initial(book, np.random.default_rng(5))
    split(g, book, 0)
    split(g, book, 3)
    assert add_connection(g, book, 14, 15, 1.)
    g["edges"][book.link(14, 15)][3] = False
    for i, j in ((15, 14), (14, 14), (11, 14), (14, 0), (14, 15)):
        assert not add_connection(g, book, i, j, 1)
    g["edges"][99] = [15, 14, 0., True]
    with pytest.raises(ValueError):
        order(g)


def test_mutation_draws_and_inheritance_are_independent():
    rng = np.random.default_rng(7)
    book = Innovations()
    a, b = initial(book, rng), initial(book, rng)
    split(a, book, 3)
    split(b, book, 11)
    old = deepcopy((a, b))
    child = cross(a, b, rng)
    assert child["nodes"].keys() == a["nodes"].keys() and child["edges"].keys() == a["edges"].keys()
    for key in a["edges"].keys() & b["edges"].keys():
        assert child["edges"][key][2] in (a["edges"][key][2], b["edges"][key][2])
    changes = mutate(child, book, rng, dict(CFG, weight_change=0, weight_reset=1, bias_change=1,
                                            toggle=1, delete_node=1, delete_edge=1, add_node=1, add_edge=1))
    assert len(changes["weight_reset"]) == 35 and len(changes["bias_change"]) == 4
    assert len(changes["toggled"]) == 35 and changes["nodes_deleted"] and changes["edges_deleted"]
    assert (a, b) == old
    order(child)


def test_distance_and_speciation():
    rng = np.random.default_rng(11)
    book = Innovations()
    a = initial(book, rng)
    b = deepcopy(a)
    assert distance(a, b) == 0
    b["nodes"][11] += 24
    assert distance(a, b) == distance(b, a) == 4
    groups, serial = speciate([a, b, a], {}, 1, 1)
    assert serial == 3 and groups[1]["members"] == [0, 2]
    assert groups[2]["members"] == [1]
    a["lineage"] = 1
    b["lineage"] = 2
    again, _ = speciate([b, a], groups, 2, serial)
    assert again[2]["members"] == [0] and again[1]["members"] == [1]


@pytest.mark.parametrize("zero", [False, True])
def test_sharing_and_protected_species(zero):
    groups = {i: dict(members=[i*2, i*2+1], best=10., improved=1, history=[]) for i in range(4)}
    rows = [dict(id=i, fitness=0 if zero else i, positive=0, timeouts=0) for i in range(8)]
    _, quotas = allocate(groups, rows, 20)
    assert len(quotas) == 4 and sum(quotas.values()) == 32
    assert all(r["shared"] == r["fitness"]/2 for r in rows)
    _, quotas = allocate(groups, rows, 21)
    assert set(quotas) == ({0, 1} if zero else {2, 3}) and sum(quotas.values()) == 32
    with pytest.raises(ValueError):
        allocate({}, [], 1)


@pytest.mark.parametrize("extra", [0, 377])
def test_resume_and_complete_generation_cut(tmp_path, extra):
    engine = Run(1729, BANK)
    draw = np.random.default_rng(np.random.SeedSequence(1729).spawn(3)[0])
    assert engine.seeds == draw.choice(1000000, 4, replace=False).tolist()
    engine.advance(100000, stop_at_generation=True)
    first = engine.steps
    assert engine.generation == 2 and engine.seeds == draw.choice(1000000, 4, replace=False).tolist()
    assert len(engine.genes) == 32 and sum(len(s["members"]) for s in engine.species.values()) == 32
    with pytest.raises(ValueError):
        engine.winner(first-1)
    engine.advance(first+extra)
    if extra:
        assert engine.actions
    assert engine.winner(engine.steps)["steps"] == first
    path = engine.save(tmp_path)
    restored = Run(1729, BANK)
    restored.restore(path)
    assert engine.metadata() == restored.metadata()
    a, b = [], []
    for run, log in ((engine, a), (restored, b)):
        run.advance(180000, trace=log, stop_at_generation=True)
        run.advance(run.steps+41, trace=log)
    assert a == b and engine.metadata() == restored.metadata()
    assert engine.genes == restored.genes and engine.members == restored.members
    assert engine.champions == restored.champions and engine.species == restored.species
    assert vars(engine.book) == vars(restored.book) and engine.rng_states() == restored.rng_states()
    engine.save(tmp_path)
    engine.advance(engine.steps+1)
    engine.save(tmp_path)
    assert len(list(tmp_path.glob("*.pt"))) == 2
    with pytest.raises(ValueError):
        engine.advance(ga.BUDGET+1)
    for run in (engine, restored):
        run.env.close()


def test_diagnostics_use_same_decisions_and_no_selection_rng():
    torch.set_num_threads(1)
    genome = population(2718)[0]
    model = policy(genome)
    xs = list(torch.from_numpy(BANK))
    assert actions(genome, xs) == [int(model(x).argmax()) for x in xs]
    assert disagreement(np.zeros((32, 10), dtype=int)) == 0
    assert disagreement([[0]]*16+[[1]]*16) == pytest.approx(256/496)
    first, second = Run(3141, BANK), Run(3141, BANK[::-1].copy())
    for run in (first, second):
        run.advance(100000, stop_at_generation=True)
        run.env.close()
    assert first.genes == second.genes and first.rng_states() == second.rng_states()
