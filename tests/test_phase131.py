"""No historical files or GPU required."""
from copy import deepcopy
from hashlib import sha256
import struct
import numpy as np
import torch
import pytest
from snake_learning_ai.phase131 import extract
from snake_learning_ai.phase131_data import encode,reference,TRIALS,NEW,ROOT
from snake_learning_ai.phase131_train import Multi,Depth,objective,WEIGHTS
from snake_learning_ai.phase131_eval import actual,jobs,bc
from snake_learning_ai.phase131_analysis import EFFECTS
from snake_learning_ai.phase131_branch import factorial
from snake_learning_ai.phase131_probe import binary
from snake_learning_ai.phase121_label import masks
from snake_learning_ai.phase113_search import spaces


@pytest.mark.parametrize("body,face,food",[
    ((0,1,2),3,399),((210,209,208),1,211),((21,20,0,1),1,30),
    ((21,20,0,1,2),1,30),((1,0,20,21,22),1,39)])
def test_six_bits(body,face,food):
    legal,paths=masks(body,face,food,spaces(body))
    assert encode(body,face,food)==reference(body,face,food)==legal+(paths<<3)
    assert not paths & ~legal


def test_growth_and_win():
    snake=tuple(20*y+(x if not y%2 else 19-x) for y in range(20) for x in range(20))
    assert encode(snake[1:],3,0)==reference(snake[1:],3,0)==1
    assert encode((21,20,0,1),1,30)&2
    assert not encode((21,20,0,1,2),1,30)&2


def test_head_identity_and_removal():
    base=Depth(1729,"X0")
    a=Multi(1729)
    b=Multi(1729)
    assert sum(v.numel() for v in a.parameters())==272675+774
    bc.match(a.state_dict(),b.state_dict())
    x=torch.rand(4,9,20,20)
    z,s,t=a.heads(x)
    assert z.shape==s.shape==t.shape==(4,3)
    bc.match(z,base(x))
    del a.safe,a.escape
    bc.match(z,a(x))


def test_escape_mask_and_scale():
    vals=[torch.zeros(2,3,requires_grad=True) for _ in range(3)]
    ce,s,e=objective(vals,torch.tensor([0,1]),torch.tensor([3+8,0]))
    assert float(e.detach())==pytest.approx(np.log(2))
    e.backward()
    torch.testing.assert_close(vals[2].grad,torch.tensor([[-.25,.25,0.],[0.,0.,0.]]))


def test_no_valid_tail_labels():
    vals=[torch.zeros(1,3,requires_grad=True) for _ in range(3)]
    _,_,e=objective(vals,torch.tensor([1]),torch.tensor([0]))
    e.backward()
    assert e==0 and not vals[2].grad.any()


def test_zero_aux_same_gradient():
    net=Multi(2701)
    x=torch.rand(3,9,20,20)
    y=torch.tensor([0,1,2])
    base=deepcopy(net)
    torch.nn.functional.cross_entropy(base(x),y).backward()
    ce,s,e=objective(net.heads(x),y,torch.tensor([1,7,63]))
    (ce+0*s+0*e).backward()
    for p,q in zip(net.parameters(),base.parameters()):
        if q.grad is not None:
            bc.match(p.grad,q.grad)
        else:
            assert not p.grad.any()


def test_design():
    assert len(set(TRIALS))==20 and len(set(jobs()))==125
    assert len(NEW)==200 and not set(NEW)&(set(bc.FIXED)|set(bc.DEV))
    assert len(TRIALS)*4096*3*256==62914560
    assert list(WEIGHTS.values())==[(0,0),(.1,0),(0,.1),(.1,.1)]
    scores=[50,100,101,102,106]
    assert np.dot(EFFECTS["interaction"],scores)==3
    assert np.dot(EFFECTS["Y3-Y0"],scores)==6


def test_rescue():
    assert actual("once",80,0)=="M1" and actual("once",30,1)=="M0"
    assert [actual(m,49,3) for m in ("early","late")]==["M1","M0"]
    assert [actual(m,50,3) for m in ("early","late")]==["M0","M1"]


def test_binary_ties():
    a=binary(np.array([False,True]),np.array([.5,.5]))
    assert a["roc"]==a["pr"]==.5 and a["tp"]==a["fp"]==1
    b=binary(np.array([True,False]),np.array([.9,.1]))
    assert b["pr"]==b["roc"]==b["f1"]==1
    assert binary(np.ones(2,bool),np.zeros(2))["roc"] is None


def test_first_follow_independent():
    arms={m:[dict(student=i%3,action=a,follow=m,legal=7,kept=True) for a in range(3)]
          for i,m in enumerate(("Y0","Y1","Y2","Y3"))}
    r=list(factorial(arms))
    assert len(r)==12
    assert [(x["action"],x["follow"]) for x in r[:4]]==[(0,"Y0"),(1,"Y0"),(0,"Y1"),(1,"Y1")]


def test_transfer_corruption():
    b=b"checkpoint"
    path=b"trial/end.pt"
    msg=struct.pack("<II",len(b),len(path))+sha256(b).digest()+path+b
    assert extract(msg)==(ROOT/"trial/end.pt",b)
    with pytest.raises(AssertionError):
        extract(msg[:-1]+b"!")
