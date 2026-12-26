from collections import Counter, defaultdict

import numpy as np
import pytest

from snake_learning_ai import phase127_data as survey, phase127_collect as collect
from snake_learning_ai import phase127_mix as mix, phase127_run as run
from snake_learning_ai.phase127_analysis import EFFECTS, contrast, interval
from snake_learning_ai.phase127_inventory import check


def scenario():
    a = np.zeros((120,5),np.uint16)
    a[:,0] = np.arange(len(a))%2+59
    a[:,1:3] = [7,3]
    a[91,3] = 1
    a[99:,4] = 2
    return a,np.arange(0,121,10)


@pytest.mark.parametrize("method",["T1","T2"])
def test_outcomes_invisible_to_unfocused_selection(method):
    a,offset = scenario()
    ids = collect.select(a,offset,method,np.random.default_rng(3),12)
    a[:,4] ^= 7
    assert np.array_equal(ids,collect.select(a,offset,method,np.random.default_rng(3),12))
    assert len(set(ids))==12 and min(ids)>=80 and 91 not in ids
    assert (a[ids,0]>=60).all() if method=="T2" else (a[ids,0]<60).any()


def test_mixed_pre_loss_has_priority_and_pilot_disjoint():
    a,offset = scenario()
    a[:,4] = 1
    a[99:,4] = 0
    a[81:89,1] = 1
    a[81:89,2] = 0
    ids = collect.select(a,offset,"T3",np.random.default_rng(7),2)
    assert 89 in ids and 91 not in ids and np.max(ids)<99
    pilot = collect.select(a,offset,"T3",np.random.default_rng(7),60,pilot=True)
    assert max(pilot)<80
    assert set(survey.LAGS)=={2,3,4,6,7,8,9,15,20,30}


def test_teacher_receives_only_prefix():
    row = dict(seed=17,actions="00221",apples=[399])
    changed = dict(row,actions="00000",apples=[399,41],end_reason="self_collision")
    before = survey.annotate(row,selection=({2:"ordinary"},{}))
    after = survey.annotate(changed,selection=({2:"ordinary"},{}))
    for field in ("act","legal","tails","face","food","length","hunger","outcome"):
        assert np.array_equal(before[0][field],after[0][field])
    assert np.array_equal(before[1],after[1])


def test_paired_capacity():
    for minimum,width in ((2048,4),(2047,3),(8192,4),(512,1)):
        assert mix.width_for([dict(key="T3-C-1",valid=minimum),dict(key="T1-A-2",valid=0)])==width
    with pytest.raises(ValueError):
        mix.width_for([dict(key="T2-D-1",valid=511)])


def test_repair_spatial_duplicates_and_limit():
    idx = np.array([[2,2,3,8]]*10)
    keys = np.arange(100)
    keys[3] = 2
    assert mix.repair(np.random.default_rng(9),idx,keys)>0
    assert all(len(set(row))==4 for row in keys[idx])
    assert np.bincount(idx.ravel()).max()<=8


def test_shared_start_and_budget():
    assert len(run.TRIALS)==15 and run.SIZE*3*15==47185920
    assert run.UPDATES*45==184320
    for name in run.TRIALS:
        assert run.cp(name,0)==run.old.cp("L1-"+name[-1],0)
        assert run.ROOT in run.cp(name,1).parents
    assert run.cp("T0-E",3)==run.old.cp("L1-E",3)
    assert run.path("fixed","T0-C","M2")==run.old.path("fixed","L1-C","M2")
    assert len(run.NEW)==100 and min(run.NEW)>3000499
    assert Counter((s,k) for s,name,k in run.jobs())=={
        ("fixed","M0"):15,("fixed","M1"):15,("fixed","M2"):15,("new","M0"):20}


@pytest.mark.parametrize("mode",["M0","M1","M2"])
def test_replay_and_legacy_actions(mode):
    a,b = run.OfflineGame(123),run.old.OfflineGame(123)
    rng = np.random.default_rng(19)
    while not a.g.end_reason:
        logits = rng.normal(size=3)
        a.advance(mode,logits)
        b.advance(mode,logits)
    x,y = a.result(),b.result()
    assert len(x.pop("assists"))==9
    y.pop("assists")
    assert x==y
    events,v,period = survey.count_decisions(x)
    assert sum(t["steps"] for t in v.values())==x["steps"]
    assert sum(t["loss"] for t in v.values())==len(events)
    counters = defaultdict(Counter)
    sites = survey.analyze_game(x,{0},counters,set())
    assert sites[0,3]==1 and sum(t["steps"] for t in counters.values())==x["steps"]


def test_high_length_boundaries_and_order():
    assert [survey.band(i) for i in (29,30,59,60,70,99,119,120,400)]==[3,30,50,60,70,80,100,120,120]
    assert survey.key_of((1,2,3),1,8,0)!=survey.key_of((1,2,3),1,8,1)
    assert survey.key_of((1,2,3),1,8,0)!=survey.key_of((1,3,2),1,8,0)


def test_reference_intervals():
    assert contrast([3,5,12,10],EFFECTS["T3-T2"])==-2
    assert interval([1]*5)["lower"]==1
    assert interval([-1,0,1,2,3])["positive"]==3


def test_seed_audit_ignores_digest(tmp_path):
    f = tmp_path/"record.json"
    f.write_text('["'+"a"*30+"8127080"+"b"*27+'",8127083]')
    assert check(f)[1]=={8127083}
