from copy import deepcopy

import numpy as np
import pytest

from snake_learning_ai.phase905 import gap, states_for, thresholds
from snake_learning_ai.phase905_stats import Outcome, choices, equal_weight, pairs, strata
from snake_learning_ai.protocol import load_protocol
from snake_learning_ai.observations import BoardObservation


def point():
    return dict(q=[1., .99, .1], risk=[[.7, .4, .1], [.2, .8, .1]], length=9, previous=False,
                branches=[dict(action=i, immediate=False, y10=int(i == 0), y50=int(i != 1),
                               survival=n, food=i) for i, n in enumerate([4, 50, 15])])


def test_all_rules_and_safe_reranking():
    s = point()
    assert choices(s, "three") == dict(A=0, B=2, C=2, D=1, E=0)
    s["branches"][0]["immediate"] = True
    assert choices(s, "safe") == dict(A=1, B=2, C=2, D=2, E=2)
    s["branches"][1]["immediate"] = True
    assert choices(s, "safe") is None and choices(s, "three")["A"] == 0


def test_exact_ties_and_missing_pairs():
    s = point()
    s.update(q=[1., 1., 1.], risk=[[.5]*3]*2)
    assert set(choices(s, "three").values()) == {0}
    assert pairs(s, "three", 10, True) == (1, .5, .5)
    assert pairs(s, "three", 10, False) == (2, 1., 1.)
    s["branches"][0]["y10"] = None
    assert pairs(s, "three", 10, False) == (0, 0, 0)


def test_previous_and_new_are_disjoint_with_boundaries():
    t = dict(name="Wide-B", **thresholds([0., .5, 1.], .73))
    assert (t["fixed"], t["p20"], t["p50"]) == (.73, .2, .5)
    assert gap([0, 2, 1]) == 1
    s = point()
    keys = set(strata(t, s, .2))
    assert ("p20", "new", "all") in keys and ("p10", "combined", "all") not in keys
    assert ("fixed", "combined", "3") in keys
    assert ("fixed", "previous", "all") not in keys
    s["previous"] = True
    assert ("fixed", "previous", "all") in set(strata(t, s, .73))


def test_pairwise_denominators_and_observed_outcomes():
    a, b, _ = point()["branches"]
    obj = Outcome()
    obj.update(0, a, b, 10)
    obj.update(0, a, a, 10)
    obj.update(1, dict(a, y10=None), b, 10)
    row = obj.row()
    assert row["better"] == 1 and row["paired"] == 2 and row["net_rate"] == .5
    assert row["episodes"] == 2 and row["event_episodes"] == 1
    assert row["change_rate"] == row["food_delta"] == 2/3
    assert row["survival_delta"] == 92/3
    assert row["collision"] == 1/3
    obj.update(0, b, a, 10)
    assert obj.row()["net"] == 0
    assert Outcome().row()["net_rate"] is None


def test_seed_means_are_not_board_weighted():
    summary = equal_weight([{"x": .25, "n": 4}, {"x": -.25, "n": 400}], ["x"])
    assert summary["x"] == 0 and summary["x_sd"] == pytest.approx(np.sqrt(.125))


def test_cached_policy_matches_direct_and_preserves_trace():
    class Direct:
        @staticmethod
        def greedy(obs):
            return 0
    t = dict(name="Wide-A", seed=1000001, previous=[0], q=[[1., 1., 0.]]*10,
             risk=[[[0.]*3]*2]*10, actions=[0]*10)
    before = deepcopy(t)
    with BoardObservation(load_protocol().make_env()) as env:
        direct = states_for(Direct(), env, t, 0, lambda _: None, cache=False)
        cached = states_for(Direct(), env, t, 0, lambda _: None)
        assert direct == cached and t == before
        assert sum(p["previous"] for p in direct["points"]) == 1
        assert direct["points"][-1]["branches"][0]["immediate"]
        with pytest.raises(ValueError, match="Non-M0"):
            states_for(Direct(), env, dict(t, q=[[0., 1., 0.]]*10), 0, lambda _: None)


def test_bootstrap_resamples_paired_episodes_together():
    from snake_learning_ai.phase905_report import bootstrap, NAMES
    events = [dict(name=name, seed=seed, h=h, method=m, pool=pool, net=2, paired=10)
              for name in NAMES for seed in range(1000000, 1000050)
              for h in (10, 50) for m in "BCDE" for pool in ("safe", "three")]
    rows = list(bootstrap(events, draws=100))
    assert len(rows) == 16 and all(r["valid"] == 100 for r in rows)
    for r in rows:
        assert (r["effect"], r["lower"], r["upper"]) == pytest.approx((.2, .2, .2))
