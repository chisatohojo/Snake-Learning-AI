"""AS1 4M, deterministic fixed-trajectory diagnostics."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from snake_learning_ai import phase104
from snake_learning_ai.afterstate import OrderObservation, candidates, evaluate_branches
from snake_learning_ai.game import Rewards
from snake_learning_ai.phase103 import load_protocol
from snake_learning_ai.phase105 import RUN, NAMES, PLAN
from snake_learning_ai.phase105_analysis import source
from snake_learning_ai.phase105_diagnostics import alternative, compare, lower, measure, loop_details
from snake_learning_ai.phase105_report import aggregate


def test_source_identity_and_steps():
    assert RUN.start==phase104.STOP==3_000_000
    assert RUN.stop==4_000_000 and len(RUN.steps)==10
    assert RUN.counters(4,RUN.stop)["transitions"]==5_000_000
    assert PLAN["bootstrap"]["draws"]==50_000
    for name in NAMES:
        assert RUN.checkpoint(name,RUN.start)==phase104.RUN.checkpoint(name,phase104.STOP)
        assert RUN.checkpoint(name,RUN.stop).is_relative_to(RUN.root)
    assert [source(i*1_000_000).name for i in range(1,5)]==[f"phase10_{i}" for i in range(2,6)]


def test_bounds():
    r = Rewards()
    assert lower(r.collision,True)==-1
    assert lower(r.food,True)==1
    assert lower(r.food,False)==pytest.approx(.01)
    assert lower(r.move,False)==-.99


@pytest.mark.parametrize("gap,kind",[(0.,"tie"),(1e-7,"near"),(.5,"strict")])
def test_gap_ties_and_first_argmax(gap,kind):
    q = np.array([-1,-1-gap,-1-gap])
    best,delta,label = compare(q,[1,2],0)
    assert best==1 and label==kind and delta==pytest.approx(gap)


def test_tied_safe_action_first_is_not_a_collision():
    with pytest.raises(AssertionError):
        compare(np.array([-1.,-1.,-2.]),[0,2],1)


def test_terminal_ignored_and_cut_bootstraps():
    with OrderObservation(load_protocol().make_env()) as env:
        env.reset(seed=1000000)
        for _ in range(9):
            obs=env.step(0)[0]
        bs=candidates(obs,399)
        assert bs[0].terminated and not bs[0].truncated
        assert bs[1].truncated and not bs[1].terminated
        q=evaluate_branches(bs,np.array([99.,-1.,-1.02],np.float32))
        assert q[0]==-1 and q[1]==pytest.approx(-.99) and q[2]<-1
        assert q.argmax()==1


def test_bound_and_collision_are_different_thresholds():
    c=Counter()
    measure(c,dict(branches=[dict(q=-1,u=None,r=-1),
                             dict(q=-.99495,u=-1.005,r=0),
                             dict(q=-1.089,u=-1.1,r=0)]))
    r=aggregate([c])
    assert r["n"]==2 and r["terminal"]==1
    assert r["q_low"]==1 and r["q_under_bound"]==r["u_low"]==2
    assert r["mean_du"]==pytest.approx(.0525) and r["max_dq"]==pytest.approx(.099)
    assert aggregate([])["q_rate"] is None


def test_branch_readonly_even_with_rng_draw():
    class Straight:
        def infer(self,bs):
            return np.zeros(3,dtype=np.float32)
    with OrderObservation(load_protocol().make_env()) as env,OrderObservation(load_protocol().make_env()) as other:
        env.reset(seed=1000000)
        game=env.unwrapped._game
        food=game.board.max()
        game.board[game.board==food]=0
        game.board[10,11]=food
        before=deepcopy(game)
        out=alternative(other,game,Straight(),0)
        assert out["gain"]>=1 and not out["forced"]
        assert game.rng.bit_generator.state==before.rng.bit_generator.state
        assert np.array_equal(game.board,before.board)


def test_cycle_strict_values():
    branch=dict(r=0,q=1,u=1,future=.99)
    f=dict(body=[1,2,3],direction=3,food=6,action=0,branches=[branch]*3)
    other=deepcopy(f)
    other["branches"][0]["q"]+=.01
    with pytest.raises(AssertionError):
        loop_details("AS1-4M","AS1-A",0,[f,other])
