from collections import deque
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from snake_learning_ai import phase901 as phase
from snake_learning_ai.game import Action, BODY, HEAD, FOOD, GameConfig, SnakeGame
from snake_learning_ai.phase901_media import parallel
from snake_learning_ai.phase901_report import high_length
from snake_learning_ai.phase902 import examine, order, rollout, signature, space, survived
from snake_learning_ai.phase902_report import longer, nearest, point_metrics, summarize
from snake_learning_ai.progress import Progress, read_status
from snake_learning_ai.replay import Replay


def test_readonly_inputs_and_extension_counters():
    assert phase.RUN.start == phase.prior.END == 4000000
    assert phase.RUN.extra*len(phase.NAMES) == 5000000
    assert phase.FIXED == (1000000, 2000000, 3000000, 4000000, 5000000)
    for name in phase.NAMES:
        assert phase.source(name).is_relative_to(phase.prior.ROOT)
        assert phase.weights(name, phase.START) == phase.prior.weights(name, phase.START)
        assert phase.weights(name, phase.END).is_relative_to(phase.ROOT)
    for n, updates in ((4000000, 997501), (4990000, 1245001), (5000000, 1247501)):
        phase.RUN.validate(n, updates)
        with pytest.raises(ValueError):
            phase.RUN.validate(n, updates-1)
    with pytest.raises(ValueError):
        phase.RUN.validate(5000004, 1247502)


def test_progress_handoff(tmp_path):
    folder = tmp_path/"phase9_0_1"
    t = SimpleNamespace(seed=7919, steps=4990000, updates=1245001)
    with Progress(folder, "9.0.1", outputs=tmp_path, total_transitions=5000000) as p:
        phase.prior.AddedProgress(p, 4, t, phase.RUN).tick(4990500, 1245126)
        p.flush()
        row = read_status(folder)
        assert (row["transitions"], row["trial_steps"], row["cumulative"]) == (4990500, 990500, 4990500)
    with Progress(folder, "9.0.1", outputs=tmp_path, resume=True) as p:
        assert p.state["trial"] == "Wide-E"
        p.stage("aggregation", counterfactual=123)
        assert p.state["ended"] is None and p.state["counterfactual"] == 123


def test_length_pooling_without_averaging_rates():
    rows = [dict(lower=n, steps=s, wall=w, body=0) for n, s, w in [(70, 1000, 2), (80, 10, 1)]]
    low, mid, high = high_length(rows)
    assert low["per_1000"] is mid["per_1000"] is None
    assert high["per_1000"] == pytest.approx(3000/1010)


def game(seed=17):
    return SnakeGame(GameConfig(), np.random.default_rng(seed))


def place(g, apple):
    g.board[g.board == FOOD] = 0
    g.board[apple[1], apple[0]] = FOOD
    return g


def test_clone_random_food_and_action_order():
    g = place(game(), (11, 10))
    start = signature(g)
    a, ga = rollout(g, 0, lambda _: 0)
    b, gb = rollout(g, 0, lambda _: 0)
    assert a == b and signature(ga) == signature(gb)
    assert a["food"] >= 1 and ga.rng.bit_generator.state != g.rng.bit_generator.state
    assert signature(g) == start and g.steps == 0
    assert order([.125, .125, -.5]) == [0, 1, 2]


def test_timeout_horizon_and_repeated_body_are_distinct():
    g = place(game(), (0, 0))
    r, _ = rollout(g, 2, lambda _: 2)
    path = deepcopy(g)
    poses = [tuple(path.snake)]
    for _ in range(5):
        path.advance(Action.RIGHT)
        poses.append(tuple(path.snake))
    assert poses[0][0] == poses[4][0] and poses[0] != poses[4]
    assert poses[1] == poses[5]
    assert (r["repeat"], r["period"], r["steps"]) == (5, 4, 100)
    assert r["alive_100"] and r["censored"] and not r["won"]
    g.steps_without_food = 390
    r, _ = rollout(g, 2, lambda _: 2)
    assert r["alive_5"] and not r["alive_10"] and not r["censored"]
    assert not r["immediate"] and r["end"] == "no_food_limit"
    assert not survived(10, "self_collision", 10)
    assert survived(11, "self_collision", 10)
    assert not longer(r, 0, 10)


def test_flood_fill_tail_is_not_a_corridor():
    g = place(game(), (0, 0))
    g.snake = deque([(11, 0)] + [(10, y) for y in range(20)])
    g.board.fill(0)
    g.board[:, 10] = BODY
    g.board[0, 11] = HEAD
    g.board[0, 0] = FOOD
    s = space(g)
    assert s == dict(tail=True, food=False, split=True, free=179, blocked=200)


def test_clear_is_not_censoring_or_timeout():
    g = game()
    path = [(x, y) for y in range(20) for x in (range(20) if y % 2 == 0 else reversed(range(20)))]
    g.snake = deque(path[1:])
    g.direction = 3
    g.board.fill(BODY)
    g.board[0, 1] = HEAD
    g.board[0, 0] = FOOD
    r, _ = rollout(g, 0, lambda _: 0)
    assert r["won"] and r["food"] == 1 and not r["censored"] and r["after"]["food"] is None


def impact(lag):
    g = game()
    for _ in range(9-lag):
        g.advance(Action.STRAIGHT)
    end = deepcopy(g)
    for _ in range(lag+1):
        end.advance(Action.STRAIGHT)
    return g, signature(end)


def test_original_suffix_and_mismatch_guards():
    g, final = impact(3)
    start = signature(g)
    p = examine(g, 3, [2., 1., 0.], [0]*4, final, lambda _: 0)
    assert p["branches"][0]["delta"] == 0 and p["branches"][0]["survival"] == 3
    assert signature(g) == start and p["safe"] == 3
    with pytest.raises(ValueError, match="reproduce"):
        examine(g, 3, [2., 1., 0.], [0, 1, 0, 0], final, lambda _: 0)
    with pytest.raises(ValueError, match="reproduce"):
        examine(g, 3, [2., 1., 0.], [0]*4, start, lambda _: 0)


def test_collision_is_lag_zero_and_nearest_not_first_in_stream():
    g, end = impact(0)
    p = examine(g, 0, [2., 1., 0.], [0], end, lambda _: 0)
    assert p["safe"] == 2 and p["branches"][0]["after"] is None
    assert point_metrics(p)["avoid_hit"] and point_metrics(p)["escape"]
    assert nearest({10: {"ok": True}, 1: {"ok": True}, 0: {"ok": False}}, "ok") == 1
    assert nearest({}, "ok") is None
    item = dict(name="Wide-A", step=phase.END, seed=17, length=p["length"], end="wall_collision", points=[p])
    data = summarize([item, dict(item, seed=18, end="no_food_limit", points=[])])
    assert data["nearest"][1]["escape"] is None
    assert sum(r["n"] for r in data["ranks"]) == 3
    video = parallel(Replay(17, GameConfig(), (0,)*10), json.loads(json.dumps(item)), (0, 2))
    options = video["points"][0]["options"]
    assert len(options[0]["frames"]) == 2 and options[0]["frames"][-1]["end"] == "wall_collision"
    assert options[1]["frames"][0] == options[0]["frames"][0]
