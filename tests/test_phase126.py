from collections import Counter

import numpy as np
import pytest

from snake_learning_ai import phase126_mix as mix, phase126_run as run
from snake_learning_ai.phase126_analysis import EFFECTS, contrast, causes
from snake_learning_ai.phase126_probe import classes
from snake_learning_ai.phase126_inventory import check


@pytest.mark.parametrize("r",[1,2,3])
def test_matched_draws_and_priority(r):
    sizes = [30675,28920,30233][:r]
    a,b,c,d = [mix.plan(key,1729,r,sizes) for key in mix.ALL]
    assert np.array_equal(a,run.old.draw(1729,r,sum(sizes)))
    assert np.array_equal(a[:,:248],c[:,:248])
    assert np.array_equal(a[:,248:],b[:,248:])
    assert np.array_equal(c[:,248:],d[:,248:])
    for data,k in zip((a,b,c,d),(8,16,8,16)):
        assert np.array_equal(a[:,:240],data[:,:240])
        ids = data[:,-k:]-mix.OFFSET
        assert 0<=ids.min() and ids.max()<sum(sizes)
        assert np.bincount(ids.ravel()).max()<=8
        assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
        if r>1 and (data is c or data is d):
            assert np.all((ids>=sum(sizes[:-1])).sum(1)==k*3//4)
    if r==1:
        assert np.array_equal(a,c) and np.array_equal(b,d)


def test_no_lookahead_and_frozen_fallback():
    assert mix.archives("A",2)==["J2-A-1","J2-A-2"]
    base = run.old.draw(3141,2)
    for method in mix.ALL:
        assert np.array_equal(mix.plan(method,3141,2,[0,0]),base)
    k = mix.plan("L3",3141,2,[3,6])
    assert Counter(k[k>=mix.OFFSET]) and (k[k>=mix.OFFSET]<mix.OFFSET+9).all()
    assert max(Counter(k[k>=mix.OFFSET]).values())<=8
    assert np.array_equal(k[k<mix.OFFSET],base[k<mix.OFFSET])


def test_origin_and_run_isolation():
    assert len(run.TRIALS)==15
    assert run.SIZE*3*len(run.TRIALS)==47185920
    assert run.UPDATES*3+run.START==146556
    for name in run.TRIALS:
        assert run.cp(name,0)==run.old.cp("J2-"+name[-1],0)
        assert run.ROOT in run.cp(name,1).parents
    assert run.cp("L0-E",3)==run.old.cp("J2-E",3)
    assert run.path("fixed","L0-C","M2")==run.old.path("fixed","J2-C","M2")
    assert len(run.NEW)==100 and not set(run.NEW)&set([*run.bc.DEV,*run.bc.FIXED,*run.old.NEW,*range(3000000,3000500)])
    assert Counter((s,k) for s,name,k in run.jobs())=={
        ("fixed","M0"):15,("fixed","M1"):15,("fixed","M2"):15,("new","M0"):20}


def test_no_teacher_queries(monkeypatch):
    monkeypatch.setattr(run.ev,"plan",lambda *_:pytest.fail("must not query B2"))
    game = run.OfflineGame(7,True)
    while not game.g.end_reason:
        game.advance("M0",np.array([1.,0.,0.]))
    row = game.result()
    assert row["diff_step"] is None and row["teacher"] is None
    assert row["end_reason"]=="wall_collision"
    event, = causes(dict(row,name="L1-A"),[],{})
    assert event["step"]==row["steps"] and event["near_wall"]
    assert event["kind"]=="wall" and event["legal"]==2


def test_stratified_sample_is_common_and_unique():
    data = np.zeros(600,dtype=[("length","u2"),("act","u1")])
    data["length"][300:] = 80
    data["act"] = np.arange(600)%3
    ids = mix.stratify(data,0,60)
    assert len(set(ids))==60
    assert np.array_equal(ids,mix.stratify(data,0,60))
    assert not np.array_equal(ids,mix.stratify(data,1,60))
    assert set(Counter((t["length"],t["act"]) for t in data[ids]).values())=={10}


def test_factorial_and_zero_denominator():
    values = [50,52,51,57]
    assert [contrast(values,c) for c in EFFECTS.values()]==[2,1,7,4,3,4]
    a,b,c = classes(np.array([0,0,1]),np.array([0,1,1]))
    assert a["recall"]==b["precision"]==.5
    assert c["f1"] is None


def test_seed_history_search_boundaries(tmp_path):
    f = tmp_path/"trace.json"
    f.write_bytes(b" "*(2**20-4)+b"8126022,18126008,0.8126011,8126040")
    assert check(f)[1]=={8126022,8126040}


def test_device_suffix_has_exact_legacy_layout():
    dtype = [(k,"i4") for k in ("length","food","face","hunger","act")]
    labels = np.array([(3,215,1,0,0),(4,2,1,3,2)],dtype=dtype)
    coords = np.array([208,209,210,180,181,182,183],np.int32)
    base = run.train.append_boards(None,labels,coords,"cpu")
    work = run.train.append_boards(None,labels,coords,"cpu")
    for size in [1,2,1]:
        y = labels[:size]
        b = coords[:y["length"].sum()]
        ref = run.train.append_boards(base,y,b,"cpu")
        shared = run.replace_suffix(work,y,b)
        assert shared.n==ref.n
        assert shared.heads.equal(ref.heads) and shared.meta.equal(ref.meta)
        indices = run.torch.arange(ref.n)
        for a,c in zip(ref.decode(indices),shared.decode(indices)):
            assert a.equal(c)


@pytest.mark.parametrize("mode",["M0","M1","M2"])
def test_bin_total_and_legacy_trajectory(mode):
    g = run.OfflineGame(23)
    ref = run.ev.Track(23,False)
    rng = np.random.default_rng(126)
    while not g.g.end_reason:
        scores = rng.normal(size=3)
        g.advance(mode,scores)
        ref.advance(mode,scores)
    row = g.result()
    assert row["actions"]==ref.result()["actions"]
    assert len(row["assists"])==5
    assert sum(k[0] for k in row["assists"])==row["steps"]
