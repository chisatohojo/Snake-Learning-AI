import numpy as np
import pytest
import torch
from torch.nn import functional as F

from snake_learning_ai import phase124_run as exp
from snake_learning_ai.phase124_model import check_initial, geometry, network
from snake_learning_ai.phase124_probe import (old, dynamics, features, trace, jacobian, control_result)
from snake_learning_ai.phase124_controls import controls
from snake_learning_ai.phase124_analysis import interval


@pytest.mark.parametrize("m,p,macs,rf,n",[
    ("K0",244931,3545984,17,179.56),
    ("K1",244931,6310784,25,295.84),
    ("K2",272675,6310784,25,295.84),
])
def test_geometry(m,p,macs,rf,n):
    spec = geometry(m)
    assert spec["rf"]==rf and spec["input_cells"]==pytest.approx(n)
    assert spec["macs"]==macs
    net = network(m,1729)
    assert spec["parameters"]==p==sum(w.numel() for w in net.parameters())
    # Positive kernels as an independent support test, including padded edges.
    x = torch.eye(400).view(400,1,20,20)
    for stride,rate in [(1,1),(2,1)]+([(1,2)] if m=="K0" else [(1,1)]*4)+[(2,1)]:
        x = F.conv2d(x,torch.ones(1,1,3,3),stride=stride,padding=rate,dilation=rate)
    assert (x>0).sum(0)[0].tolist()==spec["fields"]
    with torch.no_grad():
        y = torch.rand(3,9,20,20)
        layers = net[:8] if m=="K0" else [*net.front,*net.blocks,*net.back[:2]]
        assert net(y).shape==(3,3)
        assert all(layer.dilation==(1,1) for layer in layers if m!="K0" and isinstance(layer,torch.nn.Conv2d))


def test_reference_unrolled_and_summed_gradient():
    data = check_initial(1729,torch.rand(8,9,20,20))
    assert all(v>0 for v in [*data["individual_grad"],data["shared_grad"]])
    assert data["sum_grad"]<1e-5


def test_independent_residuals():
    net = network("K2",2718)
    assert len({p.data_ptr() for p in net.parameters()})==len(list(net.parameters()))
    x = torch.randn(3,9,20,20)
    y = net(x)
    F.cross_entropy(y,torch.arange(3)).backward()
    torch.optim.Adam(net.parameters(),lr=.0003).step()
    assert exp.block_difference(net)>0


@pytest.mark.parametrize("m",["K1","K2"])
def test_same_input_after_unrelated_observations(m):
    net = network(m,5772)
    x = torch.randn(3,9,20,20)
    y = net(x)
    net(torch.ones_like(x))
    torch.testing.assert_close(net(x),y,atol=0,rtol=0)
    states = list(features(net,x,4))
    for i,(h,r,logits) in enumerate(states):
        if i:
            torch.testing.assert_close(h,F.relu(states[i-1][0]+r))
        net.iterations = i
        torch.testing.assert_close(net(x),logits)
    net.iterations = 4
    for v,g in jacobian(net,x,m):
        assert g.shape==(20,20) and g.sum()==pytest.approx(1.)


def test_pair_diagnostics():
    sizes = {}
    for name,records in controls():
        y,t = old.pack(records)
        sizes[name] = len(y)//2
        result = control_result(y,y["act"])
        assert result["both"]==sizes[name] and result["keep"]==1
        assert result["switch"]==(0 if name=="interior" else sizes[name])
        if name!="original":
            assert set(y["face"])==set(range(4))
    assert sizes==dict(original=1350,wall=672,interior=432)


def test_trace_predictions_and_dynamics():
    y,t = old.pack(list(old.matched())[:30])
    data = exp.train.append_boards(None,y,t,device="cpu")
    net = network("K1",3141).eval()
    before = exp.bc.weights_id(net)
    z = trace(net,data,16)
    assert before==exp.bc.weights_id(net)
    np.testing.assert_allclose(z[4,:,7:10],exp.bc.predict(net,data),atol=1e-6)
    np.testing.assert_allclose(z[:,:,10:].sum(2),1,atol=1e-6)
    r = list(dynamics(z,y))
    assert r[4]["different_from_four"]==0 and r[0]["growth"]==1.
    for a,b in zip(r,r[1:]):
        assert (b["accuracy"]-a["accuracy"])*len(y)==pytest.approx(b["fixed"]-b["broken"])


def test_phase_budget_and_seed_history():
    assert exp.completed(8)==(34371933,134268)
    assert len(set(exp.jobs()))==55
    assert len(exp.TRIALS)==10
    assert len(set(exp.NEW)|set(exp.PROBE))==110
    assert not (set(exp.NEW)|set(exp.PROBE)).intersection(
        [*exp.prev.PROBE,*exp.prev.NEW,*exp.bc.DEV,*exp.bc.FIXED,*exp.bc.TRAIN,*exp.bc.VALID])
    assert max(*exp.NEW,*exp.PROBE)<3000000
    assert exp.path(8,"new","K0-A","M0").is_relative_to(exp.ROOT)
    assert exp.path(8,"fixed","K0-A","M0")==exp.prev.path(8,"fixed","N0-A","M0")
    assert exp.PILOT not in exp.LABELS.values()
    assert interval([1,1,1,1,1])



def test_mixed_decisions_separate_from_all_steps(monkeypatch):
    from snake_learning_ai import phase124_choices as choices
    masks = iter([(7,7),(7,1),(6,2),(0,0)])
    monkeypatch.setattr(choices,"masks",lambda *args: next(masks))
    monkeypatch.setattr(choices,"replay",lambda row: (
        (i,[0]*length,0,0,0,0,action) for i,(length,action) in enumerate(row)))
    v = choices.count([[(3,0),(39,0),(40,2),(41,0)]])
    assert v["steps"]==4 and v["possible"]==3 and v["kept"]==2
    assert v["mixed"]==2 and v["mixed_kept"]==1
    assert v["long_mixed"]==1 and v["long_kept"]==0

def test_only_monitor_pointer_timestamp_may_change(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from snake_learning_ai import phase124_inventory as inventory
    monkeypatch.chdir(tmp_path)
    p = SimpleNamespace(state={"run_id":"abc"})
    ptr = inventory.Path("outputs/current.json")
    inventory.save(ptr,dict(output=str(inventory.ROOT.resolve()),run_id="abc"))
    before = {str(ptr):[9,1,"aaa"],"artifact":[7,1,"bbb"]}
    now = {str(ptr):[9,2,"aaa"],"artifact":[7,1,"bbb"]}
    inventory.verify_assets(before,now,p)
    with pytest.raises(AssertionError):
        inventory.verify_assets(before,dict(now,artifact=[7,2,"bbb"]),p)
    now[str(ptr)][2] = "ccc"
    with pytest.raises(AssertionError):
        inventory.verify_assets(before,now,p)
