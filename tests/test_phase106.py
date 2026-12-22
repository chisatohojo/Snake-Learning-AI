"""Inference-only corrections must not leak into the frozen policy or the simulator."""
from copy import deepcopy
import hashlib

import numpy as np
import pytest
import torch

from snake_learning_ai.afterstate import Branch, evaluate_branches, candidates, Scorer
from snake_learning_ai.phase101 import episode
from snake_learning_ai.phase106 import (NAMES, MODES, PLAN, SEEDS, OrderObservation,
                                       check_base, decide, load_protocol, paths,
                                       reset_history, space, visit)
from snake_learning_ai.phase106_analysis import ties
from snake_learning_ai.phase906_space import static
from snake_learning_ai.progress import Progress


def branches(r=(0,0,0),terminal=(),cut=()):
    return [Branch(None,v,i in terminal,i in cut,0,None) for i,v in enumerate(r)]


def test_no_training_or_reserved_seeds():
    assert not PLAN["training"] and set(NAMES.values())=={1729,2718,3141,5772,7919}
    assert list(load_protocol().seeds("comparison"))==list(SEEDS)
    assert len(SEEDS)*len(MODES)*len(NAMES)*4==8000


@pytest.mark.parametrize("v",[-1.,-.999,-1.001])
def test_floor(v):
    b=branches()
    u=np.array([v,0,-1],np.float32)
    original=u.copy()
    _,(raw,q,eff,bq,*_)=decide(b,u,False)
    assert np.array_equal(original,u) and np.array_equal(raw,original)
    assert np.array_equal(q,evaluate_branches(b,u))
    assert eff[0]==np.float32(max(-1,v)) and bq[0]==pytest.approx(.99*max(-1,v))


def test_collision_clear_and_timeout():
    b=branches((-1,1,0),(0,1),(2,))
    _,(_,q,_,bq,*_)=decide(b,np.array([99,-100,-3],np.float32),False)
    assert list(q[:2])==[-1,1] and list(bq[:2])==[-1,1]
    assert q[2]<-1 and bq[2]==pytest.approx(-.99)


def test_first_max_and_secondary_sensitivity():
    actions,(_,q,_,bq,*_)=decide(branches((0,0,-1),(2,)),np.array([-4,-2,7],np.float32),False)
    assert actions==(2,0,2,0)
    assert ties(q,bq,(0,0,-1))==(1,1,1)


def test_ordered_body_direction_and_food():
    seen={}
    body=(10,11,31,30)
    assert visit(seen,body,1,14,7)==-1
    assert visit(seen,(10,30,31,11),1,14,8)==-1
    assert visit(seen,body,2,14,9)==-1
    assert visit(seen,body,1,15,10)==-1
    assert visit(seen,body,1,14,11)==7


@pytest.mark.parametrize("reward,end,clear",[(0,False,False),(1,False,True),(-1,True,True),(0,True,True)])
def test_history_reset(reward,end,clear):
    seen={123:0}
    reset_history(seen,reward,end)
    assert bool(seen)!=clear


def test_no_change_on_first_visit_or_without_food():
    u=np.array([2,0,0],np.float32)
    assert decide(branches((0,1,0)),u,False)[0]==(0,0,0,0)
    assert decide(branches(),u,True)[0]==(0,0,0,0)
    assert decide(branches((0,1,0)),u,True)[0]==(0,0,1,1)
    assert decide(branches((1,0,0)),u,True)[0]==(0,0,0,0)


def test_floor_before_repeat():
    # The floor already selects food, so F3 incurs no second intervention.
    actions,fields=decide(branches((0,1,-1),(2,)),np.array([0,-5,5],np.float32),True)
    assert fields[-2:]==(0,1) and actions==(0,1,1,1)


def test_noninterference_and_space():
    with OrderObservation(load_protocol().make_env()) as env:
        obs,_=env.reset(seed=1000002)
        g=env.unwrapped._game
        before=deepcopy(g)
        body=tuple(y*20+x for x,y in g.snake)
        expected=static(body,g.direction,None)
        assert space(body)==(expected["free"],expected["tail"],expected["split"])
        decide(candidates(obs,0),np.array([-2,-1,-2],np.float32),True)
        assert g.rng.bit_generator.state==before.rng.bit_generator.state
        assert g.snake==before.snake and g.info()==before.info() and np.array_equal(g.board,before.board)


class Negative:
    def infer(self,bs):
        return np.array([-3,-4,-5],np.float32)


def test_f0_legacy_and_split_equals_four_independent_runs(tmp_path):
    with OrderObservation(load_protocol().make_env()) as env:
        ref,_=episode(env,1000001,Negative())
        traces,ends=paths(env,1000001,Negative())
        check_base(ref,traces[0],ends[0])
        assert ends[0]!=ends[1]
        with Progress(tmp_path/"run","10.6",outputs=tmp_path) as p:
            for i in range(4):
                p.stage("evaluation",evaluated=i)
                single,info=paths(env,1000001,Negative(),[i])
                assert info[i]==ends[i] and np.array_equal(single[i],traces[i])


def test_frozen_file_and_parameters_unchanged(tmp_path):
    path=tmp_path/"model.pt"
    model=torch.nn.Sequential(torch.nn.Conv2d(7,1,1),torch.nn.AdaptiveAvgPool2d(1))
    torch.save(model.state_dict(),path)
    def signature():
        return hashlib.sha256(path.read_bytes()).digest(),path.stat().st_mtime_ns
    before=signature()
    scorer=Scorer(model.eval().requires_grad_(False),"cpu")
    with OrderObservation(load_protocol().make_env()) as env:
        obs,_=env.reset(seed=1000001)
        bs=candidates(obs,0)
        decide(bs,scorer.infer(bs),True)
    assert signature()==before
    for k,v in torch.load(path,weights_only=True).items():
        assert torch.equal(model.state_dict()[k],v)


def test_repeat_escape_then_another_interval():
    from snake_learning_ai.phase106 import TRACE
    from snake_learning_ai.phase106_analysis import episode as metrics
    # Synthetic trace for the aggregation layer, with an escape and a later timeout.
    trace=np.zeros(8,dtype=TRACE)
    trace["origin"]=[-1,-1,0,1,-1,-1,4,5]
    trace["length"]=[3]*4+[4]*4
    trace["reward"][3,1]=1
    trace["action"][3]=1
    end=dict(food_eaten=1,length=4,end_reason="no_food_limit",survival_steps=8)
    cycles=[]
    report=metrics(dict(mode="F2"),trace,end,np.zeros((7,401)),[],cycles)
    assert report["cycles"]==2 and report["unresolved"]
    assert report["escapes"]==1 and cycles[0]["another"] and cycles[0]["immediate_food"]
    assert not cycles[1]["available"] and cycles[1]["intervention"] is None


def test_f3_rechecks_food_after_clamp():
    # Lower bound changes the ranking, but the repeat rule can still override it.
    actions,fields=decide(branches((-1,0,1),(0,)),np.array([3,-4,-6],np.float32),True)
    assert fields[-2:]==(0,2) and actions==(0,2,2,2)
    actions,fields=decide(branches((0,1,-1),(2,)),np.array([3,-4,-6],np.float32),True)
    assert fields[-2:]==(0,0) and actions==(0,0,1,1)


def test_random_board_static_diagnostics_match_previous():
    rng=np.random.default_rng(106010)
    for length in (3,30,60,100,399):
        for _ in range(10):
            body=tuple(int(i) for i in rng.choice(400,length,replace=False))
            ref=static(body,0,None)
            assert space(body)==(ref["free"],ref["tail"],ref["split"])


def test_evaluation_uses_only_frozen_trial_identity():
    from snake_learning_ai.phase106 import BUDGETS
    assert list(BUDGETS)==[1,2,3,4]
    assert PLAN["bootstrap"]["unit"]=="paired training seed"
    assert PLAN["bootstrap"]["draws"]==50000
    assert PLAN["fixed_inclusive"]==[2000000,2000099]
