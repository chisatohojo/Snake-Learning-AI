import numpy as np
import pytest

from snake_learning_ai.game import GameConfig, SnakeGame, FOOD
from snake_learning_ai.phase902 import signature, snapshot
from snake_learning_ai.phase904 import fork, intervene, offset, rebuild
from snake_learning_ai.phase904_stats import band, compare, decisions, measure
from snake_learning_ai.phase904_report import attribution


def game():
    g = SnakeGame(GameConfig(), np.random.default_rng(42))
    g.board[g.board == FOOD] = 0
    g.board[10, 11] = FOOD
    return g


def test_offset_is_local_and_deterministic():
    np.random.seed(4)
    expected = np.random.random()
    np.random.seed(4)
    values = [offset("Wide-C", n) for n in range(1000000, 1000050)]
    assert values == [offset("Wide-C", n) for n in range(1000000, 1000050)]
    assert values != [offset("Wide-B", n) for n in range(1000000, 1000050)]
    assert all(0 <= v < 20 for v in values)
    assert np.random.random() == expected


def test_exact_fork_with_growth_rng_and_timeout():
    g = game()
    saved = signature(g)
    assert signature(rebuild(snapshot(g))) == saved
    branches = intervene(g, [0]*10, lambda _: 0)
    assert branches[0]["collision"] == 10 and branches[0]["y10"] == 1
    assert branches[0]["food"] >= 1 and branches[0]["survival"] == 9
    assert signature(g) == saved
    with pytest.raises(ValueError, match="sequence"):
        intervene(g, [0]*10, lambda _: 2)
    g.steps_without_food = 390
    timeout, _ = fork(g, 2, lambda _: 2)
    assert timeout["steps"] == 10 and timeout["end"] == "no_food_limit"
    assert timeout["y10"] == 0 and timeout["y50"] is None


def test_cap_includes_first_action():
    result, _ = fork(game(), 2, lambda _: 2)
    assert result["steps"] == result["survival"] == 50
    assert result["y10"] == result["y50"] == 0 and result["collision"] is None


def state():
    return [dict(action=i, q=q, p10=risk, immediate=hit, y10=y, chosen=i == 0, food=food, survival=n)
            for i, (q, risk, hit, y, food, n) in enumerate([
                (4., .7, False, 1, 0, 5), (4., .1, False, 0, 1, 50), (-1., .9, True, 1, 0, 0)])]


def test_first_action_filter_and_ties():
    rows = state()
    result = decisions(rows, 10)
    assert result["pairs"] == 1 and result["right_q"] == .5 and result["right_p"] == 1
    assert result["better"] and result["survival"] == 45 and result["food"] == 1
    rows[0]["p10"] = .1
    assert decisions(rows, 10)["right_p"] == .5
    rows[1]["immediate"] = True
    assert decisions(rows, 10) is None


def test_missing_outcomes_excluded_and_three_action_comparison():
    rows = state()
    rows[2]["p10"] = 0.
    assert decisions(rows, 10, only_safe=False)["survival"] == -5
    rows[0]["y10"] = None
    stats = compare([rows], 10)
    assert stats["q_accuracy"] is None and stats["missing"] == 1
    assert stats["worse"] == stats["better"] == 0
    assert compare([], 10)["agreement"] is None


def test_auc_decomposition_and_rank_only_baseline():
    rows = state()
    rows[0]["chosen"] = False
    parts = attribution([rows], 10)
    assert parts["immediate_fraction"] == .5 and parts["oracle_auc"] == .75
    scores, _ = measure(rows, 10)
    assert scores[1]["roc_auc"] == .75 and scores[2]["roc_auc"] == .5
    assert scores[3]["brier"] is scores[3]["recall"] is None
    assert scores[3]["roc_auc"] == .75
    assert measure([], 10)[0][0]["roc_auc"] is None
    assert measure(rows[:1], 10)[0][0]["pr_auc"] is None


def test_bands_and_no_cross_board_pairs():
    assert [band(n) for n in (3, 9, 10, 29, 30, 49, 50, 400)] == [3, 3, 10, 20, 30, 40, 50, 50]
    first, second = state(), state()
    first[0]["y10"] = 0
    second[1]["y10"] = 1
    assert compare([first, second], 10)["pairs"] == 0
