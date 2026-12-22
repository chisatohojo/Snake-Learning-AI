"""AS2 continuation identity and observational diagnostics."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from snake_learning_ai import phase102,phase103,phase106
from snake_learning_ai.afterstate import AfterTrainer,candidates,OrderObservation,initialized
from snake_learning_ai.phase107 import RUN,PLAN,START,STOP,NAMES
from snake_learning_ai.phase107_analysis import loop_class,loss_windows,measure
from snake_learning_ai.phase107_eval import changed_order,location,OrderProbe
from snake_learning_ai.progress import Progress


def test_extension_families_and_budget():
    assert RUN.method=="AS2" and phase103.RUN.method=="AS1"
    assert RUN.channels==8 and RUN.parameters==244385
    assert list(RUN.steps)==list(range(1100000,2000001,100000))
    assert RUN.counters(4,STOP)["transitions"]==5000000
    for name in NAMES:
        assert RUN.checkpoint(name,START).is_relative_to(phase102.ROOT)
        assert RUN.checkpoint(name,STOP).is_relative_to(RUN.root)
        assert phase102.config(name)["steps"]==1000000
        with pytest.raises(ValueError):
            phase103.RUN.checkpoint(name,START)
        with pytest.raises(ValueError):
            RUN.checkpoint(name.replace("AS2","AS1"),START)


@pytest.mark.parametrize("change",["seed","method","family"])
def test_wrong_plan_rejected(change,tmp_path):
    plan=deepcopy(PLAN)
    if change=="method":
        plan["method"]="AS1"
    elif change=="seed":
        plan["seeds"]["AS2-D"]=1729
    else:
        plan["seeds"]=phase103.NAMES
    with pytest.raises(ValueError):
        phase103.Extension(tmp_path,plan,phase102,method="AS2")


def test_model_shape_and_config_are_checked():
    cfg=phase102.config("AS2-A")
    correct=initialized(cfg)
    RUN.validate("AS2-A",cfg,correct)
    with pytest.raises(ValueError):
        RUN.validate("AS2-A",cfg,initialized(phase102.config("AS1-A")))
    with pytest.raises(ValueError):
        RUN.validate("AS2-A",dict(cfg,gamma=.995),correct)
    with pytest.raises(ValueError):
        RUN.validate("AS1-A",cfg,correct)


@pytest.mark.parametrize("family,letter",[("AS1","A"),("AS2","B")])
def test_checkpoint_swap_refused(tmp_path,family,letter):
    seed=phase102.SEEDS[letter]
    with torch.random.fork_rng(devices=[]):
        trainer=AfterTrainer(family,seed,"cpu",phase102.config(f"{family}-{letter}"))
        other=AfterTrainer("AS2",1729,"cpu",phase102.config("AS2-A"))
        try:
            trainer.save(tmp_path/"other.pt")
            with pytest.raises(ValueError,match="configuration mismatch"):
                other.restore(tmp_path/"other.pt")
        finally:
            trainer.env.close()
            other.env.close()


def test_order_input_after_candidate_generation():
    with OrderObservation(phase103.load_protocol().make_env()) as env:
        obs,_=env.reset(seed=1000000)
        bs=candidates(obs,0)
        prior=deepcopy(bs)
        for b,z,r,ref in zip(bs,changed_order(bs,False),changed_order(bs,True),prior):
            assert np.array_equal(b.planes,ref.planes) and not z.planes[7].any()
            assert np.array_equal(r.planes[:7],b.planes[:7])
            assert np.array_equal(z.planes[:7],b.planes[:7])
            occupied=b.planes[7]>0
            assert np.allclose((r.planes[7]+b.planes[7])[occupied],(occupied.sum()+1)/400)
            assert np.array_equal(r.planes[7]>0,occupied)


def test_frozen_paths_and_progress_independent(tmp_path):
    class Fixture:
        def infer(self,bs):
            return np.array([-4,-2,-3],np.float32)
    policy=Fixture()
    with OrderObservation(phase103.load_protocol().make_env()) as env:
        ref,info=phase106.paths(env,1000001,policy)
        with Progress(tmp_path/"report","10.7",outputs=tmp_path) as p:
            monitor=OrderProbe(policy)
            def observed(bs,values):
                monitor(bs,values)
                p.update(evaluated=len(monitor.rows))
            result,actual=phase106.paths(env,1000001,policy,observe_base=observed)
        assert info==actual and len(monitor.rows)==len(ref[0])
        for i in range(4):
            np.testing.assert_array_equal(result[i],ref[i])


def test_loss_censoring_and_window_origin():
    t=np.zeros(23,dtype=phase106.TRACE)
    t["tail"][[0,12,21]]=True
    loss,n10,h10,n50,h50=loss_windows(t,"self_collision")
    assert np.flatnonzero(loss).tolist()==[1,13,22]
    assert n10.sum()==n50.sum()==3
    assert np.flatnonzero(h10).tolist()==[13,22] and h50.sum()==3
    _,n10,h10,n50,h50=loss_windows(t,"no_food_limit")
    assert n10.sum()==2 and n50.sum()==0 and not h10.any() and not h50.any()


def test_intervention_denominators():
    t=np.zeros(3,dtype=phase106.TRACE)
    t["length"]=3
    t["origin"]=[-1,-1,0]
    t["reward"][:,1]=1
    t["action"][1]=1
    t["u"][:,0]=-1.25
    t["q"][:,0]=-1.1
    r=measure(t,"no_food_limit",np.zeros((4,401)))
    assert (r["chances"],r["passes"],r["unique_chances"],r["unique_passes"])==(3,2,2,1)
    assert r["shortfall"]==.75 and r["q_below"]==3


def test_pair_partition_and_paths():
    assert {loop_class(i,j) for i in (False,True) for j in (False,True)}=={"neither","AS1_only","AS2_only","both"}
    assert location(2,"AS1-D").is_relative_to(phase106.ROOT)
    assert location(2,"AS2-D").is_relative_to(RUN.root)
    with pytest.raises(ValueError):
        location(3,"AS2-A")


def test_matched_exposure_uses_each_exact_length():
    from collections import defaultdict
    from snake_learning_ai.phase107_analysis import spatial_rows
    exposure=defaultdict(lambda:np.zeros((11,401)))
    for method,counts in (("AS1",[10,30,0]),("AS2",[20,10,50])):
        x=exposure[2,method+"-A","F0"]
        x[0,50:53]=counts
        x[2,51]=counts[1]
    space,_,_=spatial_rows(exposure,defaultdict(lambda:np.zeros((2,7,401))),
                           defaultdict(lambda:np.zeros((5,401))),defaultdict(float))
    rows=[r for r in space if r["letter"]=="A" and r["m"]==2 and
          r["mode"]=="F0" and r["band"]=="50" and r["matched"]]
    assert [(r["n"],r["tail"],r["collision10"]) for r in rows]==[(20,.5,None)]*2


def test_order_change_aligned_to_decision_before_loss():
    from snake_learning_ai.phase107_analysis import sensitivity
    from snake_learning_ai.phase107_eval import ORDER
    t=np.zeros(4,dtype=phase106.TRACE)
    t["length"]=[39,39,40,40]
    t["tail"]=[True,True,False,False]
    t["terminal"][3]=True
    probe=np.zeros((4,2),dtype=ORDER)
    probe[1,0]["action"]=1
    probe[2,1]["action"]=2
    acc=np.zeros((2,7,401))
    sensitivity(t,probe,acc)
    assert acc[:,5,39].tolist()==[1,1]
    assert acc[:,6].sum(axis=1).tolist()==[1,0]
    assert acc[:,1].sum(axis=1).tolist()==[9,9]
