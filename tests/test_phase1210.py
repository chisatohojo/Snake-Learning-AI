"""Synthetic archive, statistical pairing and branch tests, without reading models."""
from types import SimpleNamespace

import numpy as np
import pytest

from snake_learning_ai import phase1210 as ctl, phase1210_mix as plan, phase1210_run as run
from snake_learning_ai.phase1210_analysis import crossed,EFFECTS
from snake_learning_ai.phase1210_branch import factorial
from snake_learning_ai.phase1210_data import encode,similar,lookup,verify_prefix


def test_separate_namespace():
    assert ctl.ROOT.name=="phase12_10" and ctl.PUBLIC.name=="phase12_10-results"
    assert str(ctl.ROOT)!=str(run.prev.ROOT)


def test_trajectory_sharing():
    for l in plan.LABELS:
        assert plan.collection("W3-"+l,1)==plan.collection("W2-"+l,1)
        for r in (2,3):
            assert plan.collection("W3-"+l,r)!=plan.collection("W2-"+l,r)
    with pytest.raises(AssertionError):
        plan.collection("W1-A",1)


def test_cumulative_source(monkeypatch):
    monkeypatch.setattr(plan,"pool",lambda l,r: (l,r,None))
    monkeypatch.setattr(plan,"fresh",lambda name,r: (name,r))
    monkeypatch.setattr(plan.train,"extra",lambda keys,root: keys)
    assert dict(plan.segments("W3-B",2))==dict(J2=("B",3),U2=("U2-B",3),current=["W2-B-1","W3-B-2"])
    assert "current" not in dict(plan.segments("W1-B",3))


def test_same_first_252_and_cap(tmp_path,monkeypatch):
    monkeypatch.setattr(plan,"UPDATES",16)
    monkeypatch.setattr(plan,"TRAIN",20000)
    monkeypatch.setattr(plan,"repair",lambda rng,d,k:d.__setitem__(slice(None),rng.choice(len(k),d.shape,False)))
    monkeypatch.setattr(plan,"describe",lambda *x: ({},[]))
    monkeypatch.setattr(plan,"spatial",lambda y,b:b)
    y = np.zeros(160,[(k,"u1") for k in ("legal","student","tails")])
    def parts(name,r,root):
        for i,k in enumerate(["J2","U2","current"][:2 if name.startswith("W1") else 3]):
            yield k,(y,np.arange(21000+500*i,21160+500*i))
    monkeypatch.setattr(plan,"segments",parts)
    draws = [plan.sample(m+"-A",1,np.arange(20000),tmp_path)[0] for m in plan.ALL[1:]]
    a,b,c = draws
    assert np.array_equal(a[:,:252],b[:,:252]) and np.array_equal(b,c)
    assert (a[:,252:]<plan.OFFSET+320).all() and (b[:,252:]>=plan.OFFSET+320).all()


@pytest.mark.parametrize("a,b,key",[(0,0,"same"),(0,1,"keep_drop"),(1,0,"drop_keep"),(2,0,"unsafe_keep")])
def test_direction(a,b,key):
    def x(i):
        return dict(action=i,legal=3,kept=i==0)
    assert plan.change(x(a),x(b))==key


def test_four_arms():
    blocks = {m:[dict(action=i,student=int(m!="W0"),legal=7,kept=i==0,gain=3*j+i)
                 for i in range(3)] for j,m in enumerate(plan.ALL)}
    out = list(factorial(blocks))
    assert len(out)==12
    assert [r["gain"] for r in out[-4:]]==[0,1,9,10]
    assert all(r["group"]=="keep_drop" for r in out)


def test_old_input_collision():
    key = ((210,209,208),1,12,0)
    rows = np.array([(210,1,12,3,0)],dtype=[(k,int) for k in ("head","face","food","length","hunger")])
    args = rows,np.array([0,1]),np.array([0]),np.array([hash(key[:3])])
    assert lookup([key],*args)=={encode(*key)}
    assert not lookup([(*key[:3],1)],*args)
    assert encode(*key)!=encode((210,208,209),1,12,0)


def test_shape_ignores_far_food():
    b = (210,209,208)
    a = similar((b,1,12,0),7,1)
    assert a==similar((b,1,3,21),7,1)
    assert a!=similar((b,1,211,0),7,1)
    assert a!=similar((b,1,12,0),7,2)


def test_prefix_only():
    from snake_learning_ai.phase121_label import START,query,KINDS,OUTCOME
    actions,kind,info = query(START,1,211,0,set())
    y = dict(step=1,student=0,act=actions[0],kind=KINDS.index(kind),outcome=OUTCOME.index(info["outcome"]),tails=info["tails"])
    # Deliberately invalid suffix. No action or food from it may be consulted.
    verify_prefix(dict(apples=[211,None],actions="0?"),y)


def test_paired_units():
    assert EFFECTS["W3-W1"]==(0,-1,0,1)
    z = crossed(np.ones((5,200)),1234)
    assert z["upper"]==z["lower"]==z["mean"]==1
    w = np.arange(500).reshape(5,100)
    assert crossed(w,1234)==crossed(w,1234)
    assert crossed(w,1234)["upper"]>w.mean()


def test_checkpoint_routes():
    assert run.cp("W0-B",3)==run.prev.cp("U2-B",3)
    for name in plan.TRIALS:
        assert run.cp(name,0)==run.prev.cp("U2-"+name[-1],3)
        assert all(ctl.ROOT in run.cp(name,r).parents for r in (1,2,3))
    assert run.START==158844 and run.START+3*run.UPDATES==171132


def test_evaluation_partitions():
    jobs = list(run.jobs())
    assert len(jobs)==len(set(jobs))==85
    assert sum(split.startswith("new") for split,*_ in jobs)==40
    assert all(mode=="M0" for split,_,mode in jobs if split.startswith("new"))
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


def test_window_exact(tmp_path,monkeypatch):
    import torch
    from snake_learning_ai import phase1210_stream as stream
    monkeypatch.setattr(stream,"ROOT",tmp_path)
    folder = tmp_path/"staging"
    folder.mkdir()
    ends = np.array([[402,3,211,1,0,0],[403,4,12,2,399,1]],np.int32)
    heads = np.array([0]*400+[208,209,210,211],np.int16)
    for key,rows in (("meta",ends[:1]),("suffix",ends[1:]),("head",heads),("coords",heads)):
        np.save(folder/(key+".npy"),rows)
    win = stream.Window("cpu")
    ids = win.stage(np.array([0]*240+[plan.OFFSET]*16))
    x,y = win.data.decode(ids)
    assert x.shape==(256,9,20,20)
    assert (x[:240,0,10,10]==1).all() and (x[240:,0,10,11]==1).all()
    assert (x[:240,7,10,10]==3/400).all() and (x[240:,7,10,8]==1/400).all()
    assert (x[240:,8]==399/400).all() and torch.equal(y,torch.tensor([0]*240+[1]*16))


def test_reject_bad_transfer():
    import struct
    # An interrupted staging buffer must never be committed.
    buf = struct.pack("<II",5,7)+bytes(32)+b"test.pt"+b"abcde"
    with pytest.raises(AssertionError):
        ctl.commit_stash(buf)


def test_stage_reserves():
    # Window can release CUDA before writing. The save reserve is checked
    # independently on the receiving side of the handoff.
    assert ctl.reserve("window")==4096+2424+512
    assert ctl.reserve("pilot")==4096+2624+768
    assert ctl.reserve("frozen")<ctl.reserve("window")
    assert ctl.reserve("inventory")>=4096+512


def test_save_after_release(tmp_path,monkeypatch):
    import hashlib,struct
    from contextlib import nullcontext
    waits = []
    progress = SimpleNamespace(wait=lambda *args:waits.append(args),
                               stage=lambda *a,**kw:None,update=lambda **kw:None)
    monkeypatch.setattr(ctl,"ROOT",tmp_path)
    monkeypatch.setattr(ctl,"Progress",lambda *a,**kw:nullcontext(progress))
    free = iter([4096+512,4096+767,4096+768])
    monkeypatch.setattr(ctl,"headroom",lambda:next(free))
    monkeypatch.setattr(ctl.time,"sleep",lambda seconds:None)
    name = b"run/round-1.pt"
    payload = b"snapshot"
    transfer = struct.pack("<II",len(payload),len(name))+hashlib.sha256(payload).digest()+name+payload
    assert ctl.commit_stash(transfer)==0
    assert len(waits)==2
    assert (tmp_path/"run/round-1.pt").read_bytes()==payload


def test_inventory_rescan(tmp_path):
    from snake_learning_ai.phase1210_inventory import check
    f = tmp_path/"past.csv"
    f.write_bytes(b"seed\n8130199\n")
    attrs,hits = check(f)
    assert hits=={8130199}
    assert check(f,scan_seeds=False)==(attrs,set())
    f.write_bytes(b"seed\n8130198\n")
    assert check(f,scan_seeds=False)[0][-1]!=attrs[-1]


def test_trajectory_cache(tmp_path,monkeypatch):
    from snake_learning_ai import phase128_data as source
    calls = []
    def label(row,m):
        calls.append(row["seed"])
        return (np.array([(row["seed"],4)],dtype=[("seed","i4"),("length","u2")]),np.ones(4),
                np.zeros((1,10)),np.zeros(10))
    def collect(*args,**kw):
        return [int(source.label({"seed":s},"W2")[0]["seed"][0]) for s in range(64)]
    monkeypatch.setattr(source,"label",label)
    monkeypatch.setattr(plan,"collect",collect)
    for _ in range(2):
        assert plan.incremental(None,"W2-A-1",None,list(range(64)),tmp_path,"test")==list(range(64))
    assert len(calls)==64
