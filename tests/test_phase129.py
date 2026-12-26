"""Offline counterfactual dose design. All fixtures are synthetic, no model files."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from snake_learning_ai import phase129 as ctl
from snake_learning_ai import phase129_plan as plan
from snake_learning_ai import phase129_run as run
from snake_learning_ai.phase129_probe import change
from snake_learning_ai.phase129_branch import compare, metrics
from snake_learning_ai.phase129_analysis import EFFECTS,contrast,interval


def examples(students,actions,paths=None):
    n = len(actions)
    dtype = [(k, "u1") for k in ("student","act","legal","tails","outcome")]
    y = np.zeros(n, dtype)
    y["student"], y["act"] = students,actions
    y["legal"] = 7
    y["tails"] = 2 if paths is None else paths
    return y


def test_valid_teacher_correction():
    y = examples([0,1,2,0,1,0],[1,1,1,0,2,1],[2,2,2,2,6,2])
    y["outcome"][2] = 1
    y["legal"][5] = 6
    mixed,drop,kept,target,control = plan.classes(y)
    assert mixed.all()
    assert np.flatnonzero(drop).tolist()==[0,2,3]
    assert np.flatnonzero(target).tolist()==[0]
    assert np.flatnonzero(kept).tolist()==[1,4]
    assert np.flatnonzero(control).tolist()==[1]


def test_invalid_paths():
    y = examples([1],[0])
    y["legal"] = 1
    with pytest.raises(AssertionError):
        plan.classes(y)


def test_unmixed_and_immediate_collision():
    y = examples([0,1,2],[1,1,0],[0,7,1])
    y["legal"][2] = 3
    assert not plan.classes(y)[3].any()
    assert not plan.classes(y)[1].any()


@pytest.mark.parametrize("dose",plan.MULT)
def test_allocation(dose):
    origin = {(l,r):1800+i for i,(l,r) in enumerate(product("ABCDE",range(1,4)))}
    out = plan.apportion(origin,dose)
    assert all(abs(origin[k]*dose-v)<1 for k,v in out.items())
    assert sum(out.values())==round(dose*sum(origin.values()))
    assert out==plan.apportion(dict(reversed(list(origin.items()))),dose)


def swaps(n,blocked=False,match=True):
    idx = np.arange(10)[:,None]
    keys = np.arange(12)
    shared = np.full((10,1),10 if blocked else 21)
    focus = keys>=10
    length = np.zeros(12,int)
    if not match:
        length[-2:] = 1
    state = idx.copy()
    result = plan.nested(idx,keys,shared,focus,~focus,length,np.zeros((12,3)),n,[20,3])
    assert np.array_equal(idx,state)
    return result


def test_nested_reproducible_and_spread():
    s = swaps(10)
    assert swaps(4)==s[:4]
    assert len({i for i,_ in s})==10
    assert sorted(x for _,x in s[:2])==[10,11]


def test_duplicate_and_cap():
    assert all(v==11 for i,v in swaps(8,True))
    with pytest.raises(ValueError):
        swaps(9,True)


def test_no_other_length_donor():
    with pytest.raises(ValueError):
        swaps(1,match=False)


def test_same_batch_never_twice():
    with pytest.raises(ValueError):
        plan.nested(np.array([[0,1]]),np.arange(3),np.zeros((1,1)),np.array([0,0,1],bool),
                    np.array([1,1,0],bool),np.zeros(3),np.zeros((3,3)),2,[1])


def test_diagnostic_vs_collection():
    y = examples([0,0,0],[1,1,1],[2,2,6])
    before = np.eye(3)[[0,1,0]]
    after = np.eye(3)[[1,0,2]]*12
    row = change(y,before,after,np.ones(3,bool))
    assert (row["corrected"],row["worse"],row["to_other_keep"])==(2,1,1)
    assert row["collection_diff"]==2 and row["changed"]==3
    assert row["high_error"]==row["new_high"]==2
    assert row["retention"]==2/3 and row["accuracy"]==1/3


def test_mask_excluded():
    y = examples([0,0],[1,1])
    z = np.eye(3)[[1,0]]
    out = change(y,z,z,np.array([True,False]))
    assert out["accuracy"]==1 and out["n"]==1 and not out["changed"]


def test_paired_bootstrap():
    assert contrast([20,90,23,24],EFFECTS["V2-V0"])==3
    assert all(sum(w)==0 for w in EFFECTS.values())
    assert interval([1]*5)==dict(mean=1,sd=0,positive=5,lower=1,upper=1)


def branch(i,keep,steps=100,end="horizon"):
    return dict(action=i,teacher=1,student=0,seed=9,model="V1-A",score=i,
                duration=steps,end=end,frames=[dict(path=keep,safe=True)])


def test_shared_branch_weight_per_state():
    rows = list(compare([branch(0,False),branch(1,True),branch(2,True)]))
    assert len(rows)==2
    assert rows[0]["left_gain"]==1 and rows[1]["left_gain"]==1.5


def test_censoring_and_collision():
    assert metrics(branch(0,False,9,"no_food_limit"))["alive10"] is None
    assert metrics(branch(0,False,10,"self_collision"))["alive10"]==0
    assert metrics(branch(1,True,9,"wall_collision"))["live"]==8
    assert metrics(branch(1,True))["alive100"]==1


def test_checkpoint_routes():
    assert run.cp("V0-B",3)==run.prev.cp("U2-B",3)
    for name in plan.TRIALS:
        assert run.cp(name,0)==run.prev.cp("U2-"+name[-1],0)
        assert all(ctl.ROOT in run.cp(name,r).parents for r in (1,2,3))
    assert run.START==146556 and run.START+3*run.UPDATES==158844


def test_evaluation_partitions():
    jobs = list(run.jobs())
    assert len(jobs)==len(set(jobs))==65
    assert sum(split=="new" for split,*_ in jobs)==20
    assert all(mode=="M0" for split,_,mode in jobs if split=="new")
    assert not set(ctl.NEW)&(set(run.bc.DEV)|set(run.bc.FIXED)|set(run.prev.NEW))
    assert len(plan.TRIALS)*3*run.SIZE==47185920


def test_early_pause(monkeypatch,tmp_path):
    marker = tmp_path/"alarm"
    marker.touch()
    monkeypatch.setattr(ctl,"ALARM",marker)
    def wait(reason,condition):
        assert "コミット" in reason and condition
        raise ctl.Pause
    with pytest.raises(ctl.Pause):
        ctl.guarded(SimpleNamespace(wait=wait))
    assert ctl.reserve("study")>ctl.reserve("inventory")>4096
