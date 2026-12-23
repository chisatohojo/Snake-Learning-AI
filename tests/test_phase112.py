"""Independent checks of the factorial controls and high-occupancy search."""
from collections import deque
from copy import deepcopy

import numpy as np
import pytest

from snake_learning_ai.game import BODY, FOOD, HEAD, GameConfig, SnakeGame
from snake_learning_ai.phase112 import (INF, NEW, ORDER, PILOT, SEEDS, jobs, ranking,
                                        resolve, run, search)
from snake_learning_ai.phase111 import Timing, run as previous
from snake_learning_ai.phase108_branch import snapshot


def test_orders_and_accounting():
    assert ["".join(map(str,x)) for x in ORDER.values()]==["012","021","102","201","120","210"]
    assert len(jobs())==42 and sum(flag for *_,flag in jobs())==18
    assert not set(NEW).intersection((*SEEDS,*PILOT,*range(2100000,2100100)))
    assert max(NEW)<3000000


@pytest.mark.parametrize("mode,tie,blocked",[("H10",1,0),("H01",0,1),("H11",1,1),("P0",0,0)])
def test_factor_isolation(mode,tie,blocked):
    for distances,expected in [([2,2,4],tie),([INF]*3,blocked)]:
        r=[0]*3
        paths=[True]*3
        action,reason=ranking(mode,r,paths,distances,True,False,7)
        ref=resolve(mode,reason,1,0,r,paths,distances,[0,1,2])
        assert ref==expected and (action is None or action==ref)


def test_forced_fallback_shortcut_requires_tail():
    args=("H01",[0,0,-1],[False,True,False],[INF]*3)
    assert ranking(*args,True,False,9)[0]==1
    assert ranking(*args,False,False,9)[0] is None
    assert ranking("H01",[0,-1,-1],[False]*3,[INF]*3,True,False,9)[0] is None


def test_override_priorities():
    for mode in (*ORDER,"H10","H01","H11"):
        args=(mode,[0,1,0],[True,False,True],[1,0,3],True)
        assert ranking(*args,True,21)==(1,2)
        assert ranking(*args,False,399)==(1,1)
        assert ranking(*args,False,30)==(0,7)
    for mode,order in ORDER.items():
        assert ranking(mode,[0]*3,[True]*3,[2]*3,True,False,10)[0]==order[0]
        assert ranking(mode,[0]*3,[False]*3,[INF]*3,True,False,10)[0]==order[0]
        assert ranking(mode,[-1]*3,[False]*3,[INF]*3,False,False,10)[0]==0


def near_full(food):
    game=SnakeGame(GameConfig(),np.random.default_rng(7))
    route=[0]+[20*y+x for y in range(20) for x in (range(1,20) if y%2==0 else range(19,0,-1))]
    route.extend(range(380,0,-20))
    body=tuple(reversed(route[:398]))
    game.snake=deque((i%20,i//20) for i in body)
    game.board.fill(BODY)
    game.board.flat[body[0]]=HEAD
    game.board.flat[route[-2:]]=0
    game.board.flat[food]=FOOD
    game.direction=0
    return game,body


@pytest.mark.parametrize("food,hunger,status",[(40,399,"solved"),(20,398,"solved"),(20,399,"exhausted")])
def test_exact_endgame(food,hunger,status):
    g,body=near_full(food)
    g.steps_without_food=hunger
    before=snapshot(g)
    result=search(body,g.direction,food,hunger)
    assert snapshot(g)==before and result["status"]==status
    actual=deepcopy(g)
    for a in result["plan"]:
        actual.advance(a)
    if status=="solved":
        assert actual.end_reason=="board_filled" and result["distance"]==(2 if food==40 else 3)
    else:
        assert not result["plan"]


def test_limit_and_unknown_next_apple():
    g,body=near_full(40)
    assert search(body,g.direction,40,0,limit=1)["status"]=="limit"
    with pytest.raises(ValueError):
        search(body[:-1],g.direction,40,0)


def test_reference_and_skip():
    class Dummy:
        def infer(self,bs):
            return np.array([-8.,-2.,.1],np.float32)
    net=Dummy()
    for m,ref,scorer in [("H11","G3",net),("P0","G4",None)]:
        t,info,*_=run(m,PILOT.start,scorer)
        v,end=previous(PILOT.start,ref,scorer,Timing())
        assert info==end and np.array_equal(t["action"],v["action"])
    for mode in ("H10","H01"):
        t,end,n,_=run(mode,PILOT.start,net,notify=lambda _:None)
        full,other,total,_=run(mode,PILOT.start,net,full=True)
        assert n<total and end==other and np.array_equal(t["action"],full["action"])

def test_geometry_matches_static_board_and_turn_count():
    from snake_learning_ai.phase112_analysis import geometry, heads, parity, exposure
    from snake_learning_ai.phase906_space import static

    t,info,*_=run("P2",1000003)
    bends,counts,largest=geometry(t)
    game=SnakeGame(GameConfig(),np.random.default_rng(1000003))
    cells=heads(t)
    for i,action in enumerate(t["action"]):
        if i%53==0 or i==len(t)-1:
            body=tuple(y*20+x for x,y in game.snake)
            assert cells[i+2]==body[0] and cells[i+3-len(body)]==body[-1]
            assert np.count_nonzero(np.diff(body,2))==bends[i]
            s=static(body,game.direction,int(t["food"][i]))
            assert counts[i]==s["components"] and largest[i]==max(s["sizes"])
        game.advance(int(action))
    v=exposure(t)
    assert v["eaten"].sum()==info["food_eaten"]
    assert v["steps"].sum()==len(t)
    p=parity(t,dict(mode="P2",trial="rule",**info))
    assert p["empty0"]+p["empty1"]==400-p["length"]


def test_interaction_and_separate_bootstraps():
    from snake_learning_ai.phase112_analysis import effects
    x=np.ones((5,100))
    rows=effects(dict(P0=x[:1],H10=x*4,H01=x*5,H11=x*10))
    assert [r["estimate"] for r in rows[:5]]==[3,4,5,6,2]
    assert rows[4]["env_lo"]==rows[4]["model_hi"]==2

def test_chance_branches_and_replanning():
    from snake_learning_ai.phase112_feasibility import advance_path, chance
    _,b=near_full(40)
    start=b[1:]
    new,d,free=advance_path(start,0,60,[0])
    assert new==b and d==0 and free==(1<<40)|(1<<20)
    result=chance(start,0,60)
    assert result["guaranteed"] and result["calls"]==3 and result["unknown"]==0
