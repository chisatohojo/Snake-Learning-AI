import numpy as np
import pytest
import torch
from torch.nn import functional as F

from snake_learning_ai import phase123_run as exp
from snake_learning_ai.phase123_model import network,support
from snake_learning_ai.phase123_data import (plan,TRAIN,EXTRA,BATCH,NEW,PROBE,inputs,repeats)
from snake_learning_ai.phase123_probe import matched,pack,gradients,performance
from snake_learning_ai.phase123_analysis import interval


@pytest.mark.parametrize("method,d,cells",[("N0",2,179.56),("N1",3,237.16),("N2",4,289.)])
def test_support_matches_all_impulse_responses(method,d,cells):
    layers,fields,_ = support(method)
    assert [a["side"] for a in layers[:4]]==[20,10,10,5]
    assert sum(a["parameters"] for a in layers)==244931
    assert layers[3]["rf"]==9+4*d
    assert np.mean([a["cells"] for a in fields])==pytest.approx(cells)
    x = torch.eye(400).reshape(-1,1,20,20)
    for stride,rate in ((1,1),(2,1),(1,d),(2,1)):
        x = F.conv2d(x,torch.ones(1,1,3,3),stride=stride,padding=rate,dilation=rate)
    for r in fields:
        data = x[:,0,r["y"],r["x"]].view(20,20)
        y,z = torch.where(data>0)
        assert len(y)==r["cells"] and r["missing"]==len(r["gaps"])
        assert all(data.flatten()[i]==0 for i in r["gaps"])
        assert bool(r["holes"])==(method=="N2" and (r["x"]==0 or r["y"]==0))
        assert (z.min(),z.max(),y.min(),y.max())==(r["x0"],r["x1"],r["y0"],r["y1"])


@pytest.mark.parametrize("method,impl",[("N0","parity"),("N1","residue"),("N2","residue")])
def test_initial_weights_and_gradients(method,impl):
    with torch.random.fork_rng(devices=[]):
        net = network(method,2718,impl)
        ref = exp.bc.network(2718)
        exp.bc.match(net.state_dict(),ref.state_dict())
        if method!="N0":
            ref = network(method,2718)
        x = torch.randn(2,9,20,20)
        actual = exp.forward_backward(net,x)
        expected = exp.forward_backward(ref,x)
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-6)
        for v,img in gradients(net,x):
            assert img.shape==(20,20) and img.sum()==pytest.approx(1.)


def test_no_parity_on_large_rates():
    for m in ("N1","N2"):
        with pytest.raises(ValueError):
            network(m,1,"parity")


def test_offline_schedule():
    assert exp.completed(5)==(TRAIN*5,121980)
    assert exp.completed(8)==(34371933,134268)
    a,b = [plan(3141,k,80000) for k in (6,7)]
    assert not np.array_equal(a,b)
    np.testing.assert_equal(plan(3141,6,80000)[BATCH*3072:],a[BATCH*3072:])
    x = a.reshape(-1,BATCH)
    assert np.all(x[:,:240]<TRAIN)
    assert np.all(x[:,240:]>=TRAIN)
    assert len(np.unique(x[:,240:]))==16*EXTRA


def test_evaluation_disjoint():
    assert len(list(exp.jobs()))==len(set(exp.jobs()))==75
    assert len(set(NEW)|set(PROBE))==110
    assert not (set(NEW)|set(PROBE)).intersection([*exp.bc.TRAIN,*exp.bc.VALID,*exp.bc.DEV,*exp.bc.FIXED])
    assert max(NEW)<3000000 and max(PROBE)<3000000


def test_matched_controls():
    rows,c = pack(list(matched()))
    values = list(inputs(rows,c))
    for a,b in zip(values[::2],values[1::2],strict=True):
        assert a[1:]==b[1:] and len(a[0])==len(b[0])==len(set(b[0]))
        assert a[0][:20]==b[0][:20] and len(set(a[0]))==len(a[0])
        for snake in (a[0],b[0]):
            assert all(abs(i//20-j//20)+abs(i%20-j%20)==1 for i,j in zip(snake,snake[1:]))
        assert all(i>=200 and j>=200 for i,j in zip(a[0],b[0]) if i!=j)
    assert (rows["legal"]==6).all()
    assert np.array_equal(rows["tails"],1<<rows["act"])


def test_retention_is_not_agreement():
    rows,_ = pack(list(matched())[:2])
    rows["tails"][0] = 6
    v, = performance(rows,np.array([2,1]),[("total","all",np.ones(2,bool))])
    assert v["agree"]==0 and v["other_kept"]==1 and v["retention"]==.5


def test_exact_paired_bootstrap():
    result = interval([1,1,1,1,1])
    assert result["positive"]==5 and result["lower"]==result["upper"]==1


def test_observation_conflicts_include_hunger():
    b = (210,209,208)
    rows,c = pack([(b,1,70,h,a) for h,a in [(0,1),(0,2),(1,0)]])
    r = repeats(rows,c,np.zeros(0,dtype=[("key","i8")]),np.array([0]))
    assert r["unique"]==2 and r["conflicting_states"]==1 and r["conflicting_rows"]==2

def test_resume_with_epoch_tail_and_optimizer():
    rows,body = pack(list(matched())[:13])
    data = exp.train.append_boards(None,rows,body,device="cpu")
    with torch.random.fork_rng(devices=[]):
        def factory(seed):
            return network("N1",seed)
        t = exp.bc.Learner(data,1729,8,"fp32",factory=factory)
        ids = torch.arange(13,dtype=torch.int32)
        t.run(ids[:8])
        from copy import deepcopy
        saved = deepcopy(t.snapshot())
        t.run(ids[8:])
        other = exp.bc.Learner(data,1729,8,"fp32",saved,factory=factory)
        other.run(ids[8:])
        exp.bc.match(t.snapshot(),other.snapshot())
        assert all(v["step"]==2 for v in t.opt.state.values())


def test_trajectory_length_standardization_drops_unsupported_bands():
    from snake_learning_ai.phase122_analysis import standardize
    rows = [dict(split="fixed",mode="M0",method=m,band=b,steps=10,immediate=1,retreat=0,total=1)
            for m,b in (("N0",40),("N1",40),("N2",40),("N1",50))]
    _,summary = standardize(rows,True,methods=exp.METHODS,conditions=[("fixed","M0")])
    assert len(summary)==18
    assert all(v["pooled"]==30 and v["support"]=="40" for v in summary)
