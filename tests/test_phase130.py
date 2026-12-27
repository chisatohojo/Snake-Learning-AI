"""Depth comparison without the experiment archive, GPU or environment RNG."""
from copy import deepcopy
from collections import Counter

import numpy as np
import torch
import pytest
from snake_learning_ai.phase130_model import Depth,geometry,inspect,PARAMS
from snake_learning_ai.phase130_tasks import stage,TRIALS,SEEDS,UPDATES,SAMPLES,MARKS,NEW
from snake_learning_ai.phase130_data import indices,pack
from snake_learning_ai.phase130_branch import factorial
from snake_learning_ai.phase130_probe import disabled,decisions
from snake_learning_ai.phase130_events import band,count_decisions
from snake_learning_ai.phase130_analysis import crossed,reference,standardize
from snake_learning_ai.phase130_eval import jobs,Track,bc
from snake_learning_ai.phase130_pilot import EagerAdam
from snake_learning_ai.phase123_probe import FIELDS
from snake_learning_ai.phase124_model import Spatial


@pytest.mark.parametrize("depth,params,mac,rf,cells,full",[
    (4,272675,6310784,25,295.84,4),(6,291171,8153984,33,376.36,16),
    (8,309667,9997184,41,400,25),(12,346659,13683584,57,400,25)])
def test_paths(depth,params,mac,rf,cells,full):
    q,l,v=geometry(depth)
    assert (q["params"],q["mac"],q["rf"],q["mean"],q["full"])==(params,mac,rf,cells,full)
    assert sum(x["residual"] for x in l)==depth
    assert len(v)==25 and all(x["accessible"]==int(x["mask"],16).bit_count() for x in v)


@pytest.mark.parametrize("method",["X0","X1","X2"])
def test_identity(method):
    base=Spatial(1729,False)
    net=Depth(1729,method)
    assert sum(p.numel() for p in net.parameters())==PARAMS[method]
    assert all(torch.equal(t,net.state_dict()[k]) for k,t in base.state_dict().items())
    assert len(set(w.data_ptr() for w in net.parameters()))==len(list(net.parameters()))
    x=torch.rand(3,9,20,20)
    z,blocks=inspect(net,x,torch.tensor([2,0,1]))
    torch.testing.assert_close(z,base(x),atol=0,rtol=0)
    for b in blocks[4:]:
        assert b["weight"]==b["bias"]==0 and b["gradient"]>0 and b["minimum"]>=0
    if method=="X1":
        frozen=disabled(net,4)
        opt=EagerAdam(net.parameters(),lr=.0003)
        opt.step()
        assert not torch.equal(net.blocks[4].weight,frozen.blocks[4].weight)


def test_adam_path():
    net=torch.nn.Linear(4,2)
    clone=deepcopy(net)
    a,b=torch.optim.Adam(net.parameters()),EagerAdam(clone.parameters())
    for opt,obj in [(a,net),(b,clone)]:
        opt.zero_grad(set_to_none=True)
        obj(torch.eye(4)).square().sum().backward()
        opt.step()
    bc.match(a.state_dict(),b.state_dict())
    bc.match(net.state_dict(),clone.state_dict())


def test_staging():
    y=np.zeros(2,dtype=FIELDS)
    y["length"]=[3,4]
    meta,b=pack(y,np.arange(7))
    assert list(meta[:,0])==[402,406]
    assert b[400:].tolist()==list(range(7))


def test_budget_and_jobs():
    assert [sum(UPDATES[:j]) for j in MARKS]==[121980,134268,146556,158844,171132]
    assert sum(SAMPLES)*10==438091170
    assert SAMPLES[0]%256==121
    assert len(TRIALS)==10 and all(n[:2]!="X2" for n in TRIALS)
    assert [stage(i) for i in MARKS]==[1,2,3,4,5]
    planned=list(jobs())
    assert len(set(planned))==80 and sum(j[1]==17 for j in planned)==50
    assert set(NEW).isdisjoint(set(bc.DEV)|set(bc.FIXED))
    assert len({indices(n[-1],i) for n in TRIALS for i in range(1,18)})==85


def test_actual_intervention():
    for mode in ("M0","M1","M2"):
        game=Track(4)
        while not game.g.end_reason:
            game.advance(mode,np.array([2.,1.,0.]))
        row=game.result()
        events,bands,period=count_decisions(row)
        assert sum(v["steps"] for v in bands.values())==row["steps"]
        assert [x["step"] for x in events]==row["losses"]


def test_boundaries():
    assert [band(k) for k in (69,70,89,90,99,100,149,150)]==[60,70,80,90,90,100,120,150]


def test_paired():
    assert crossed(np.ones((5,4)),500)["lower"]==1
    assert reference([1,1,1,1,1])["upper"]==1
    assert reference([1,1,None,1,1])=={"valid":4}
    assert all(r["adjusted"] is None for r in standardize({}))


def test_unique_first_actions():
    g={m:[dict(student=i,action=a,kept=(a==1),legal=3) for a in range(3)]
       for i,m in enumerate(("X0","X1"))}
    assert [(v["action"],v["student"]) for v in factorial(g)]==[(0,0),(1,0),(0,1),(1,1)]


def test_safety_changes():
    y=np.zeros(4,dtype=FIELDS)
    y["tails"]=2
    y["legal"]=3
    y["act"]=1
    result=decisions(y,np.eye(3)[[0,1,2,1]],np.eye(3)[[1,0,1,1]],np.ones(4,bool))
    assert result["corrected"]==result["worse"]==1
    assert result["unsafe_safe"]==result["net_paths"]==1
    assert result["both_keep"]==1
