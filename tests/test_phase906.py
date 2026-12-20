from copy import deepcopy

import numpy as np

from snake_learning_ai.game import Action, GameConfig, SnakeGame
from snake_learning_ai.phase902 import signature, space
from snake_learning_ai.phase906 import after, cycle, step_state, target_points
from snake_learning_ai.phase906_analysis import Aliases, artificial, loop_record, reasons, widest
from snake_learning_ai.phase906_space import BANDS, band, keys, neighbors, BITS, options, static, timed


def test_wall_edges_and_length_bins():
    assert not neighbors(BITS[19]) & BITS[20]
    assert not neighbors(BITS[20]) & BITS[19]
    assert [band(k) for k in (3, 10, 29, 30, 45, 59, 400)] == list(BANDS)


def test_static_and_post_against_original_flood():
    g = SnakeGame(GameConfig(), np.random.default_rng(17))
    for move in [0, 1, 0, 0, 2, 2, 1]:
        r = step_state(g, [1, 0, 0], 0)
        check = space(g)
        for key in ("free", "food", "split", "tail"):
            assert r[key] == check[key]
        assert sum(r["sizes"]) == 400-r["length"]
        old = signature(g)
        assert r["safe"] == sum(after(g, a) is not None for a in range(3))
        assert signature(g) == old
        g.advance(Action(move))


def test_release_time_and_tail_swap():
    a, b = artificial()
    assert keys(a["body"], 3, 105)[0] == keys(b["body"], 3, 105)[0]
    assert a["mask"] != b["mask"]
    assert a["body"][-1] != b["body"][-1]
    assert not a["mask"] & 2 and b["mask"] & 2
    assert timed(a["body"], 3, 105, masks=True)[10] != timed(b["body"], 3, 105, masks=True)[10]


def test_forced_pocket_cannot_wait_for_release():
    body = (0, 1, 21, 20, 40)
    s = static(body, 3, 200)
    assert s["safe"] == s["free"] == 0 and not s["tail"]
    assert timed(body, 3, 200)["reach50"] == 0
    assert options(body[:-1], 3) == 2
    assert timed(body[:-1], 3, 200)["reach10"] > 0


def test_spatial_loop_keeps_hunger_and_full_state_separate():
    game = SnakeGame(GameConfig(), np.random.default_rng(14))
    rows = []
    for i in range(12):
        rows.append(step_state(game, [0, 0, 1], 2))
        game.advance(Action.RIGHT)
    ep = dict(rows=rows, steps=12, end="no_food_limit", **cycle(rows))
    assert ep["space_first"][1] == 4 and ep["full_first"] is None
    assert ep["o2_revisits"] == ep["space_revisits"]
    assert loop_record(ep)["area"] == 4
    assert target_points(ep, {}) == {ep["space_first"][0]: ["loop"]}


def test_o2_counts_distinct_keys_not_pairs():
    a, b = artificial()
    seen = Aliases()
    for j, r in enumerate([a, b, b]):
        seen.visit(dict(name="Wide-D", condition="P2", seed=1000000), dict(r, i=j, hunger=j))
    stats = seen.summary()
    assert stats["extra"] == 2 and stats["distinct"] == 1
    assert stats["order"] == stats["tail"] == stats["hunger"] == stats["mask"] == 1


def test_area_tie_break_no_colliding_candidates():
    rows = [dict(action=a, post=dict(free=n)) for a, n in enumerate([6, 8, 8])]
    pt = dict(branches=rows, q=[4, 2, 3])
    assert widest(pt)["action"] == 2
    for b in rows:
        b["post"] = None
    assert widest(pt) is None


def test_overlapping_reasons_and_lost_exit():
    r = dict(tail=False, safe=0, event="move", wall=True, split=True, lost=False, length=30)
    rows = [deepcopy(r) for _ in range(7)]
    rows[-4].update(lost=True)
    rows[-5].update(event="food")
    rows[-1].update(event="collision")
    tags = reasons(dict(rows=rows, end="self_collision", space_first=None))
    assert all(tags[k] for k in ("forced", "food_trap", "self_hit", "edge_trap", "lost3", "lost10"))
    assert not tags["avoidable"]


def test_entry_supplement_only_adds_missing_points():
    from snake_learning_ai.phase906 import merge
    import pytest
    meta = dict(name="Wide-A", condition="P1", seed=1000002)
    ep = dict(**meta, rows=[dict(length=30, lost=v) for v in (False, True, False, True)],
              points=[dict(steps=0, tags=["impact"])])
    with pytest.raises(ValueError):
        merge(ep, dict(**meta, points=[dict(steps=0)]))
    added = dict(**meta, points=[dict(steps=2, tags=["entry"])])
    rows = merge(ep, added)["points"]
    assert rows[0]["tags"] == ["impact", "entry"] and len(rows) == 2
