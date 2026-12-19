from copy import deepcopy

import numpy as np
import pytest
import torch

from snake_learning_ai.dqn import network, settings
from snake_learning_ai.evolution import (COUNT, GA, N, Evolution, breed, crossover, diversity,
                                         layers, mutate, policy, population, ranking_key, tournament)
from snake_learning_ai.phase3 import load_state
from snake_learning_ai.phase70 import check_model, display, play
from snake_learning_ai.observations import FeatureObservation
from snake_learning_ai.protocol import load_protocol


def test_population_reference_and_independence():
    rng = torch.get_rng_state()
    pop = population(1729)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(pop, population(1729)) and not torch.equal(pop, population(2718))
    assert pop.shape == (32, 18435)
    torch.manual_seed(1729)
    reference = network(settings())
    net = policy(pop[0])
    torch.testing.assert_close(reference.state_dict(), net.state_dict(), rtol=0, atol=0)
    assert all(not x.requires_grad for x in net.parameters())
    sample = torch.randn(11)
    assert torch.equal(reference(sample), net(sample))
    pop[0].zero_()
    assert torch.equal(reference(sample), net(sample))
    assert policy(pop[0])(sample).argmax().item() == 0


def rows():
    return [dict(id=i, fitness=i, positive=1, timeouts=0, scores=[i]*COUNT,
                 origin=dict(id=i, parents=[], parent_fitness=[], age=0, crossed=False, mutations=0))
            for i in range(N)]


def test_ranking_and_tournament():
    data = rows()
    for i in range(4):
        data[i].update(fitness=1, positive=2 if i else 1, timeouts=int(i == 1))
    assert [d["id"] for d in sorted(data[:4], key=ranking_key)] == [2, 3, 1, 0]
    rng = np.random.default_rng(91)
    sample = np.random.default_rng(91).choice(N, size=3, replace=False)
    assert tournament(data, rng) == min(sample, key=lambda i: ranking_key(data[i]))


def test_whole_output_neurons_and_mutation_scale():
    a = np.zeros(GA["parameters"], dtype=np.float32)
    b = np.ones_like(a)
    child = crossover(a, b, np.random.default_rng(1))
    for w, bias in layers(child):
        assert np.all(w == bias[:, None])
    assert 0 < child.sum() < len(child)
    assert a.sum() == 0 and np.all(b == 1)
    rng = np.random.default_rng(2)
    total = sum(mutate(a, rng) for _ in range(100))
    assert total/(len(a)*100) == pytest.approx(.1, abs=.001)
    for weights, bias in layers(a):
        assert weights.std() == pytest.approx(np.sqrt(10)*.1/np.sqrt(weights.shape[1]), rel=.14)
        assert np.any(bias != 0)


def test_elites_ancestry_and_no_aliasing():
    pop = population(3141)
    original = pop.clone()
    rng = np.random.default_rng
    children, info, next_id = breed(pop, rows(), N, rng(1), rng(2))
    assert [r["id"] for r in info[:4]] == [31, 30, 29, 28]
    assert torch.equal(children[:4], pop[[31, 30, 29, 28]])
    assert next_id == 60 and len(set(r["id"] for r in info)) == N
    assert {len(r["parents"]) for r in info[4:]} == {1, 2}
    for r in info[4:]:
        assert r["crossed"] == (len(r["parents"]) == 2)
        assert r["mutations"] > 0 and r["age"] == 0
    children.zero_()
    assert torch.equal(pop, original)
    assert diversity(children)["mean_distance"] == 0
    with pytest.raises(ValueError):
        breed(pop, rows()[:-1], N, rng(1), rng(2))


def short_run():
    torch.set_num_threads(1)
    run = Evolution(5772)
    # All initial policies go straight. This also exercises ID-only tie breaking.
    run.genes.zero_()
    run._reset()
    return run


def test_budget_cut_and_shared_seed_boundaries():
    run = short_run()
    seeds = list(run.seeds)
    run.advance(100000, stop_at_generation=True)
    first = run.steps
    assert len(run.history) == 1 and run.history[0]["seeds"] == seeds
    assert len(set(seeds)) == COUNT and all(0 <= s < 1000000 for s in seeds)
    assert run.seeds != seeds and all(len(r["scores"]) == COUNT for r in run.history[0]["rows"])
    with pytest.raises(ValueError):
        run.winner(first-1)
    run.advance(first+3)
    assert run.winner(first+3)["steps"] == first and run.steps == first+3 and len(run.actions) == 3
    assert display(run)["individual"] == 1 and display(run)["generation"] == 2
    with pytest.raises(ValueError):
        run.advance(GA["budget"]+1)
    run.env.close()


@pytest.mark.parametrize("after_boundary", [0, 57])
def test_generation_and_partial_episode_restore(tmp_path, after_boundary):
    run = short_run()
    run.advance(100000, stop_at_generation=True)
    run.development.append({"cursor": 50})
    run.advance(run.steps+after_boundary)
    path = run.save(tmp_path)
    other = Evolution(5772)
    other.restore(path)
    assert run.metadata() == other.metadata() and run.rng_states() == other.rng_states()
    assert torch.equal(run.genes, other.genes)
    a, b = [], []
    for engine, actions in ((run, a), (other, b)):
        engine.advance(100000, stop_at_generation=True, trace=actions)
        engine.advance(engine.steps+29, trace=actions)
    assert a == b and run.generation == other.generation == 3
    assert run.metadata() == other.metadata() and run.rng_states() == other.rng_states()
    assert torch.equal(run.genes, other.genes)
    expected = run.winner(run.steps)
    check_model(expected, other.winner(other.steps))
    with pytest.raises(ValueError):
        check_model(expected, dict(expected, identity="altered"))
    other.save(tmp_path)
    other.advance(other.steps+1)
    latest = other.save(tmp_path)
    assert len(list(tmp_path.glob("*.pt"))) == 2 and load_state(latest)["plan"]["ga"] == GA
    with pytest.raises(ValueError):
        Evolution(1729).restore(latest)
    run.env.close()
    other.env.close()


@pytest.mark.parametrize("mode", ["M0", "M1", "M2"])
def test_evaluation_independent_of_ga_rng(mode):
    engine = short_run()
    engine.name = "GA-D"
    engine.online = engine.net
    engine.greedy = lambda obs: int(engine.online(torch.from_numpy(obs)).argmax())
    saved = deepcopy(engine.rng_states())
    before = engine.obs.copy()
    protocol = load_protocol()
    with FeatureObservation(protocol.make_env()) as env:
        row = play(engine, env, protocol.seeds("development")[0], mode)
        assert row == play(engine, env, protocol.seeds("development")[0], mode)
    assert saved == engine.rng_states() and np.array_equal(before, engine.obs)
    assert row["actions"][0] == 0
    if mode == "M0":
        assert row["steps"] == 10 and row["end_reason"] == "wall_collision"
    else:
        assert row["counts"]["changed"] > 0
    engine.env.close()


def test_development_resume_does_not_recount_or_select(tmp_path, monkeypatch):
    from snake_learning_ai import phase70

    run = short_run()
    run.advance(100000, stop_at_generation=True)
    path = run.save(tmp_path/"checkpoints")
    monkeypatch.setattr(phase70, "ROOT", tmp_path)
    monkeypatch.setattr(phase70, "DEV", [run.steps])

    class Reporter:
        def stage(self, stage, **fields):
            self.count = fields["evaluated"]

        def evaluation(self, score):
            self.count += 1
            if self.count == 4:
                raise InterruptedError

        def update(self, **fields):
            assert self.count == fields["evaluated"] == 50

    p = Reporter()
    with pytest.raises(InterruptedError):
        phase70.develop(p, run, "GA-D", 0)
    restored = Evolution(5772)
    restored.restore(path)
    phase70.develop(p, restored, "GA-D", 0)
    assert restored.development[0]["episodes"] == 50
    assert restored.rng_states() == run.rng_states()
    assert torch.equal(run.genes, restored.genes)
    assert run.steps == restored.steps
    run.env.close()
    restored.env.close()


def test_ga_lineage_retained_comparison():
    from snake_learning_ai.phase70_report import lineage
    history = [dict(generation=2, steps=5000, seeds=[0, 1, 2, 3], rows=[
        dict(id=0, origin=dict(id=0, parents=[], age=1, crossed=False), fitness=.5,
             scores=[0, 1, 0, 1], endings=[], positive=2, timeouts=0),
        dict(id=32, origin=dict(id=32, parents=[0], age=0, crossed=False, parent_fitness=[2.]),
             fitness=.75, scores=[0, 1, 1, 1], endings=[], positive=3, timeouts=0)])]
    parent, child = lineage("GA-A", history)
    assert parent["kind"] == "elite" and parent["vs_retained"] is None
    assert child["vs_retained"] == .25 and child["vs_previous"] == -1.25
