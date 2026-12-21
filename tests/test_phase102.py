"""Formal plan invariants and analysis boundaries. No external training data."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from snake_learning_ai.afterstate import initialized, OrderObservation
from snake_learning_ai.phase102 import config, forecast, LIMIT, PLAN, SEEDS, STAGES, TRIALS
from snake_learning_ai.phase102_analysis import bite, fork, sample, trace
from snake_learning_ai.phase102_report import bootstrap, passes, reweight, stats
from snake_learning_ai.protocol import load_protocol


def test_budget_and_selection():
    assert TRIALS == [f"AS{j}-{k}" for k in "ABCDE" for j in (1,2)]
    assert len(TRIALS)*LIMIT==10000000 and 90101 not in SEEDS.values()
    assert STAGES==[0,10000,20000,50000,100000,150000,*range(200000,1000001,100000)]
    assert PLAN["checkpoint"]==10000 and PLAN["dev_interval"]==100000
    assert forecast(LIMIT,9,500)==0 and forecast(0,0,500)>forecast(500000,0,500)


@pytest.mark.parametrize("letter",list(SEEDS))
def test_common_initialization(letter):
    nets = []
    for method in ("AS1","AS2"):
        torch.manual_seed(SEEDS[letter])
        cfg = config(method+"-"+letter)
        assert cfg["steps"]==LIMIT and cfg["seeds"]==SEEDS and cfg["gamma"]==.99
        nets.append(initialized(cfg))
    for i,(a,b) in enumerate(zip(nets[0].parameters(),nets[1].parameters(),strict=True)):
        assert torch.equal(a,b if i else b[:,:7])
    assert not nets[1][0].weight[:,7].count_nonzero()


def test_bite_relative_and_no_wrap():
    assert bite([19],1,20) is None
    assert bite([20],3,19) is None
    assert [bite([210],1,x) for x in [211,190,230,209]]==[0,1,2,None]


def test_sampling_ignores_outcomes_and_excludes_duplicates():
    events = [dict(seed=2000000,i=i,unique=i%2==0,taken=i%13==0,band=k)
              for i in range(200) for k in (3,60)]
    def ids():
        return [(e["band"],e["i"]) for e in sample(events,"AS1-A")[2000000]]
    old = ids()
    assert len(set(old))==80 and all(i%2==0 and i%13 for _,i in old)
    for e in events:
        e["delay"] = e["i"]
    assert old==ids()


def test_paired_bootstrap_and_no_denominator():
    assert bootstrap([2.]*5)==[2.,2.]
    assert passes([])["rate"] is None
    row = dict(food_eaten=0,length=3,steps=10,survival_steps=9,train_seed=1729,
               avoidable=1,forced=0,end_reason="wall_collision",won=False,loop=False,
               occupancy=.0075,changed=0)
    s = stats([row])
    assert s["n400"]==0 and s["p60_50"] is None and s["efficiency"] is None


def test_distinct_outcomes_weighted_by_eligible_stratum():
    misses = [dict(label="A",band=k,passed=n,unique=True,group="AS1") for k,n in ((3,80),(40,20))]
    row = {a+"_"+f:0 for f in ("gain","survival","collision","loop","tail_steps") for a in ("actual","bite")}
    rows = [dict(row,name="AS1-A",band=3,actual_gain=1)]*40+[dict(row,name="AS1-A",band=40)]*20
    result = reweight(rows,misses)[-1]
    assert result["distinct"]==100 and result["sampled"]==60 and result["delta_gain"]==.8


class Straight:
    def infer(self,bs):
        return np.array([20,0,0],np.float32)


def test_fork_noninterference_and_first_action_only():
    with OrderObservation(load_protocol().make_env()) as source, OrderObservation(load_protocol().make_env()) as dest:
        source.reset(seed=1729)
        g = source.unwrapped._game
        g.board[g.board==3]=0
        g.board[9,10]=3
        before = deepcopy(g)
        frames = []
        out, actions = fork(dest,g,Straight(),1,frames)
        assert actions[:3]==[1,0,0] and out["gain"]>=1
        assert frames[0]["branches"][1]["food"] is None
        assert before.info()==g.info() and before.snake==g.snake
        np.testing.assert_array_equal(before.board,g.board)
        assert before.rng.bit_generator.state==g.rng.bit_generator.state


def test_skip_and_recurring_state():
    with OrderObservation(load_protocol().make_env()) as env:
        seed = 145
        obs,_ = env.reset(seed=seed)
        assert obs[2,10,11]
        row = dict(seed=seed,actions=[1]*400,food_eaten=0,end_reason="no_food_limit",loop=True)
        events,_,_ = trace(env,row,False)
        # First return has a bent body, unlike the initial straight snake.
        assert len(events)==100 and sum(e["unique"] for e in events)==2
        assert all(e["cycle"] and e["delay"] is None for e in events)
        row.update(actions=[1]*4+[0]*10,food_eaten=1,end_reason="wall_collision",loop=False)
        env.reset(seed=seed)
        for a in row["actions"]:
            info = env.step(a)[-1]
        row["food_eaten"]=info["food_eaten"]
        events,_,_=trace(env,row,True)
        assert events[0]["delay"]==4 and not events[0]["collision"]
