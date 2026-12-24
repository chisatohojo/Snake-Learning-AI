"""No model training. Compare planning to the real game and independent Phase 11.2."""

import numpy as np
import pytest

from snake_learning_ai.phase108_branch import snapshot
from snake_learning_ai.phase112 import run,search,successors
from snake_learning_ai.phase113 import SPLITS,DEV,play,plan
from snake_learning_ai.phase113_search import (START,anticipate,beam,diverse,exact,
    guarantee,spaces,spatial,moves)
from snake_learning_ai.game import GameConfig,SnakeGame


def cycle():
    route=[0]+[20*y+x for y in range(20) for x in (range(1,20) if y%2==0 else range(19,0,-1))]
    route.extend(range(380,0,-20))
    return tuple(route)


def test_stable_head_priority():
    nodes=[((i,),j) for j,i in enumerate((2,2,1,3,1))]
    ranked=[((0,0,0),s) for s in nodes]
    assert diverse(ranked,4)==[nodes[i] for i in (0,2,3,1)]
    assert diverse(ranked,2)==[nodes[0],nodes[2]]


def test_no_randomness_or_side_effects(monkeypatch):
    g=SnakeGame(GameConfig(),np.random.default_rng(1000003))
    before=snapshot(g)
    f=int(g.board.argmax())
    def forbid(*a,**kw):
        raise AssertionError("No environment or randomness in search")
    monkeypatch.setattr(SnakeGame,"advance",forbid)
    monkeypatch.setattr(SnakeGame,"_place_food",forbid)
    monkeypatch.setattr(np.random,"default_rng",forbid)
    for m in ("B0","B1","B2","B3","B4","B5","B6"):
        assert plan(m,START,1,f,[])
    assert beam(START,1,f)[0]
    assert snapshot(g)==before


def test_post_move_exact_spatial():
    b=(21,41,42,22)
    free=spaces(b)
    for food in (1,20,2):
        r,targets,_,d2,_,paths=successors(b,0,food,free)
        options=list(moves(b,0,free,food))
        assert len(options)==3
        for a,x,face,left,eat in options:
            new=(x,)+(b if eat else b[:-1])
            assert spaces(new)==left
            assert spatial(x,new[-1],left,food)==(d2[a],paths[a])
            assert x==targets[a] and eat==r[a]


def test_beam_success_deadline_and_alignment():
    assert not beam(START,1,213,steps=2)[0]
    assert beam(START,1,213,steps=3)[0]==[0,0,0]
    g=SnakeGame(GameConfig(),np.random.default_rng(1000005))
    food=int(g.board.argmax())
    seq,*_=beam(START,1,food)
    for i,a in enumerate(seq):
        assert g.advance(a)==("food" if i==len(seq)-1 else "move")


@pytest.mark.parametrize("hunger,food",[(399,40),(399,20),(398,20),(0,20)])
def test_exact_matches_old(hunger,food):
    b=cycle()[:-2][::-1]
    prev=search(b,0,food,hunger)
    route,status,n=exact(b,0,food,hunger)
    assert route==prev["plan"] and status==prev["status"] and n==prev["expanded"]


@pytest.mark.parametrize("empty",[3,4])
def test_guarantee_requires_all_placements(empty):
    b=cycle()[:-empty][::-1]
    route,info=guarantee(b,0,empty*20)
    assert route==[0] and info["status"]=="guaranteed"
    assert len(info["meals"][-1]["outcomes"])==empty-1
    assert all(v in ("solved","guaranteed") for v in info["meals"][-1]["outcomes"])


def test_limits_not_exhaustion():
    b=cycle()[:-3][::-1]
    assert guarantee(b,0,20,node_limit=1)[1]["status"]=="limit"
    assert exact(cycle()[:-2][::-1],0,40,limit=1)[1]=="limit"


def test_baseline_and_hamiltonian():
    seed=DEV.start
    r=play("B0",seed)
    t,end,*_=run("E",seed)
    assert r["actions"]=="".join(map(str,t["action"]))
    assert all(r[k]==v for k,v in end.items())
    assert play("HC",seed)["food_eaten"]==397


def test_seeds_and_reset():
    assert len(set().union(*SPLITS.values(),DEV))==310
    assert max(max(x) for x in SPLITS.values())<3000000
    assert anticipate(START,1,211)==([0],"safe")


def test_one_configuration_is_not_a_guarantee(monkeypatch):
    from snake_learning_ai import phase113_search as search_module

    # Exactly one of the two placements succeeds for every candidate meal.
    def one_only(body, direction, food, **kwargs):
        if food == min(search_module.cells(spaces(body))):
            return [0], "solved", 1
        return [], "exhausted", 1

    monkeypatch.setattr(search_module, "exact", one_only)
    route, result = guarantee(cycle()[:-3][::-1], 0, 60, node_limit=1)
    assert not route and result["partial"]
    assert result["status"] in ("partial", "limit")
    assert result["meals"][0]["outcomes"] == ["solved", "exhausted"]


def test_four_cell_cap_falls_back_to_b2(monkeypatch):
    from snake_learning_ai import phase113_search as search_module

    body = cycle()[:-4][::-1]
    events = []
    monkeypatch.setitem(search_module.FOUR, "calls", 0)
    assert plan("B5", body, 0, 80, events) == plan("B2", body, 0, 80, [])
    assert events[0]["status"] == "limit"
    assert events[0]["stop"] == "calls"


def test_paired_resampling_preserves_environment():
    from snake_learning_ai.phase113_analysis import paired

    rows = [dict(seed=1, food_eaten=397, won=True), dict(seed=2, food_eaten=360, won=False)]
    base = [dict(seed=1, food_eaten=395, won=False), dict(seed=2, food_eaten=358, won=False)]
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    result = paired("dev", "B2", "B0", rows, base, draws)
    assert result["food_eaten_lo"] == result["food_eaten_hi"] == 2
    assert result["won"] == 0.5
    with pytest.raises(AssertionError):
        paired("dev", "B2", "B0", rows, base[::-1], draws)
