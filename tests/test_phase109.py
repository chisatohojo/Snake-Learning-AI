"""Phase 10.9 protocol and recovery checks with independent graph search."""
from collections import deque
from itertools import product

import numpy as np
import pytest

from snake_learning_ai import phase105, phase106, phase108, phase109
from snake_learning_ai.game import SnakeGame, GameConfig, WEST, BODY, HEAD, FOOD
from snake_learning_ai.phase109_eval import location, records
from snake_learning_ai.phase109_analysis import source
from snake_learning_ai.phase109_branch import positions, preserve
from snake_learning_ai.phase109_recovery import events, HORIZONS


def test_identity():
    run=phase109.RUN
    assert run.previous is phase108 and run.channels==8 and run.parameters==244385
    assert run.steps==range(3100000,4000001,100000)
    assert run.counters(4,4000000)["transitions"]==5000000
    for name in run.names:
        assert run.checkpoint(name,3000000)==phase108.RUN.checkpoint(name,3000000)
    with pytest.raises(ValueError):
        run.checkpoint("AS1-B",3000000)


def test_trial_paths():
    assert location(3,"AS2-A").is_relative_to(phase108.ROOT)
    assert location(4,"AS1-E").is_relative_to(phase106.ROOT)
    assert location(4,"AS2-E").is_relative_to(phase109.ROOT)
    assert source("AS1",3100000)==phase105.ROOT
    assert source("AS2",3000000)==phase108.ROOT
    with pytest.raises(ValueError):
        records(4,"AS2-A",1000000)


def trace(tail):
    t=np.zeros(len(tail),dtype=phase106.TRACE)
    t["tail"]=tail
    t["length"]=60
    return t


def reference_path(body):
    blocked=set(list(body)[1:-1])
    q=deque([body[0]])
    while q:
        u,v=q.popleft()
        if (u,v)==body[-1]:
            return True
        if (u,v) in blocked:
            continue
        blocked.add((u,v))
        for x,y in [(u,v-1),(u,v+1),(u-1,v),(u+1,v)]:
            if 0<=x<20 and 0<=y<20:
                q.append((x,y))
    return False


@pytest.mark.parametrize("food,expected",[(False,"recovered"),(True,"collision")])
def test_moving_tail_corner(food,expected):
    game=SnakeGame(GameConfig(),np.random.default_rng(10))
    game.direction=WEST
    game.snake=deque([(0,2),(1,2),(1,1),(1,0),(2,0),(3,0)])
    game.board.fill(0)
    for i,(x,y) in enumerate(game.snake):
        game.board[y,x]=BODY if i else HEAD
    game.board[0,0 if food else 10]=FOOD
    tail=[]
    for a in (2,0,0):
        body=tuple(y*20+x for x,y in game.snake)
        flag=phase106.space(body)[1]
        assert flag==reference_path(game.snake)
        tail.append(flag)
        game.advance(a)
    assert tail==[True,False,not food]
    t=trace(tail)
    t["reward"][1,0]=int(food)
    event,=events(t,game.end_reason)
    assert event["outcome"]==expected and event["food"]==food
    assert event["after1"]==("open" if food else "recovered")


@pytest.mark.parametrize("reason",["wall_collision","self_collision","no_food_limit"])
def test_independent_window_reference(reason):
    for flags in product((False,True),repeat=8):
        for h in HORIZONS:
            wanted=[]
            active=False
            for i,connected in enumerate(flags):
                if i and flags[i-1] and not connected:
                    active=True
                    start=i
                if active and (connected or i-start==h):
                    wanted.append((start,"recovered" if connected else "open"))
                    active=False
            if active:
                wanted.append((start,"timeout" if reason=="no_food_limit" else "collision"))
            actual=[(r["start"],r[f"after{h}"]) for r in events(trace(flags),reason)]
            assert wanted==actual


def test_single_loss_until_return():
    t=trace([1,0,0,0,1,0,0])
    a,b=events(t,"no_food_limit")
    assert a["latency"]==3 and a["after3"]=="recovered" and a["after1"]=="open"
    assert b["start"]==5 and b["timeout"] and not b["recovered"]


def test_disjoint_branch_reasons():
    t=trace([1]*60+[0,1,0])
    impacts,losses=positions(t,dict(length=60,end_reason="self_collision"))
    assert losses=={59,61} and set(impacts.values())=={0,1,3,5,10,20,30,50}
    assert len(set(impacts)|losses)==8
    assert positions(t,dict(length=60,end_reason="no_food_limit"))==({},losses)
    t["length"]=59
    assert positions(t,dict(length=59,end_reason="self_collision"))==({},set())


def test_preservation_has_no_outcome_lookahead():
    rows=[dict(action=i,actual=i==0,tail_after=i!=0,q=q,life=life)
          for i,(q,life) in enumerate([(4,1),(1,100),(2,5)])]
    assert preserve(rows)==rows[2]
    rows[2]["tail_after"]=None
    assert preserve(rows)==rows[1]
    rows[1]["tail_after"]=False
    assert preserve(rows) is None
