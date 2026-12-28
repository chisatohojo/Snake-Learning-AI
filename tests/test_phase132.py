"""Tests use synthetic labels. No saved networks, protected seeds or GPU needed."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from snake_learning_ai.phase131_train import Multi,objective
from snake_learning_ai.phase132_train import targets,escape_loss
from snake_learning_ai.phase132_panel import groups,identity
from snake_learning_ai.phase132_probe import classify,ranking,labels
from snake_learning_ai.phase132_analysis import EFFECTS
from snake_learning_ai.phase132_branch import factorial
from snake_learning_ai.phase132_data import ALL,TRIALS,NEW,OLD_DESIGN


def test_targets():
    ok,good,bad=targets(torch.tensor([0,6+8*2,63],dtype=torch.uint8))
    assert not (good&bad).any() and torch.equal(ok,good|bad)
    assert bad.tolist()==[[False]*3,[False,False,True],[False]*3]


@pytest.mark.parametrize("method",["Z0","Z1","Z2","Z3"])
def test_collision_has_no_gradient(method):
    z=torch.randn(2,3,requires_grad=True)
    loss=escape_loss(z,torch.tensor([0,2]),method)
    loss.backward()
    assert z.grad[1,1]>0 and z.grad.count_nonzero()==1


@pytest.mark.parametrize("method",["Z0","Z1","Z2","Z3"])
def test_no_valid_candidates(method):
    z=torch.randn(2,3,requires_grad=True)
    loss=escape_loss(z,torch.zeros(2,dtype=torch.long),method)
    loss.backward()
    assert loss.item()==0 and z.grad.count_nonzero()==0


def test_baseline_loss_unchanged():
    z=torch.rand(4,3)
    bits=torch.tensor([6+2*8,7,7*9,0])
    old=objective((z,z,z),torch.zeros(4,dtype=torch.long),bits)
    torch.testing.assert_close(old[2],escape_loss(z,bits,"Z0"),rtol=0,atol=0)


@pytest.mark.parametrize("method,weights",[("Z1",[1,4,1]),("Z2",[4,4,1])])
def test_normalized_weight(method,weights):
    z=torch.tensor([[1.,3.,7.],[-1.,9.,4.]])
    expected=F.softplus(torch.tensor([-1.,3.,1.]))
    expected=(expected*torch.tensor(weights)).sum()/sum(weights)
    torch.testing.assert_close(escape_loss(z,torch.tensor([11,9]),method),expected)


def test_pair_mean_inside_board():
    z=torch.tensor([[1.,3.,7.],[2.,1.,2.],[0.,1.,1.]],requires_grad=True)
    bits=torch.tensor([15,11,7])
    expected=F.softplus(torch.tensor([2.,6.,-1.]))
    rank=escape_loss(z,bits,"Z3",alpha=1)
    torch.testing.assert_close(rank,expected[0]*.25+expected[1]*.25+expected[2]*.5)
    rank.backward()
    assert z.grad[0,0]<0 and z.grad[0,1]>0
    assert z.grad[2].count_nonzero()==0 and z.grad[1,2]==0


def test_no_pair_weight():
    z=torch.randn(3,3)
    b=torch.tensor([0,63,6])
    torch.testing.assert_close(escape_loss(z,b,"Z3"),.8*escape_loss(z,b,"Z0"))


def test_action_head_independent():
    model=Multi(1729)
    assert sum(t.numel() for t in model.parameters())==273449
    x=torch.randn(2,9,20,20)
    a,s,t=model.heads(x)
    escape_loss(t,torch.tensor([11,15]),"Z3").backward()
    assert model.back[-1].weight.grad is None and model.safe.weight.grad is None
    assert model.escape.weight.grad is not None
    del model.safe,model.escape
    torch.testing.assert_close(a,model(x),atol=0,rtol=0)


def test_order_ties_and_single_side():
    valid,keep=labels(np.array([7,6,7]),np.array([3,2,0]))
    value,n=ranking(np.array([[1,2,1],[7,1,3],[1,2,3]]),keep,valid&~keep)
    np.testing.assert_array_equal(n,[2,1,0])
    np.testing.assert_array_equal(value,[.75,0,0])


def test_metrics():
    a=classify(np.array([True,False,True]),np.array([.6,.2,.1]))
    assert a["specificity"]==1 and a["balanced"]==.75
    assert a["roc"]==.5
    assert classify(np.ones(2,bool),np.ones(2))["balanced"] is None


def test_matched_arms():
    assert len(TRIALS)==len(set(TRIALS))==15
    assert set(NEW).isdisjoint(OLD_DESIGN["newA"]+OLD_DESIGN["newB"]+OLD_DESIGN["fixed"])
    assert len(NEW)==200 and all(sum(x)==0 for x in EFFECTS.values())
    assert dict(zip(ALL,EFFECTS["Z3-Z0"]))==dict(X0=0,Y0=0,Z0=-1,Z1=0,Z2=0,Z3=1)


def test_strata():
    assert set(groups(7,4,0,70))=={"wall","length70","forward_loss"}
    assert groups(6,2,210,65)==("left_right",)
    assert groups(6,6,210,65)==()
    assert identity((2,3,4),1,2,0)!=identity((2,3,4),1,2,1)


def test_factorial_action_and_continuation_separate():
    g={m:[dict(student=i%3,action=a,legal=7,kept=int(a==0),f=m) for a in range(3)]
       for i,m in enumerate(ALL[2:])}
    before=deepcopy(g)
    r=[(x["action"],x["f"]) for x in factorial(g) if x["method"]=="Z1"]
    assert r==[(0,"Z0"),(1,"Z0"),(0,"Z1"),(1,"Z1")]
    assert g==before


def test_recheck_snapshot_preserves_actions(tmp_path,monkeypatch):
    from snake_learning_ai import phase132_eval as ev
    from types import SimpleNamespace

    class Interrupted(Exception):
        pass

    def predict(games):
        if interrupt[0] and len(games[0].actions)==2000:
            raise Interrupted
        return np.asarray([[1.,0.,0.]]*len(games))

    def step(track,mode,scores):
        track.actions.append(str(scores.argmax()))
        if len(track.actions)==2001:
            track.g.end_reason="no_food_limit"

    monkeypatch.setattr(ev,"guarded",lambda p:None)
    monkeypatch.setattr(ev,"Policy",lambda net:predict)
    monkeypatch.setattr(ev.Track,"advance",step)
    monkeypatch.setattr(ev.Track,"result",lambda track:track.actions)
    cursor=tmp_path/"resume.local"
    progress=SimpleNamespace(update=lambda **kw:None)
    interrupt=[True]
    args=(progress,None,[94,97],"M2","reload test")
    with pytest.raises(Interrupted):
        ev.play(*args,cursor=cursor)
    assert cursor.exists()
    interrupt[0]=False
    restored=ev.play(*args,cursor=cursor)
    assert restored["steps"]==4002
    assert restored["rows"]==ev.play(*args)["rows"]
    cursor.write_bytes(cursor.read_bytes()[:-1])
    with pytest.raises(AssertionError):
        ev.play(*args,cursor=cursor)
