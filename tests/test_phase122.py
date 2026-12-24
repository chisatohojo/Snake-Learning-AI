"""Paired continuation and post-action event accounting."""
import numpy as np
import pytest

from snake_learning_ai import phase122_run as run
from snake_learning_ai import phase122_events as events
from snake_learning_ai import phase122_analysis as analysis
from snake_learning_ai.phase121_label import annotate, sample, FIELDS


def loss(i,step,n=40,can=True):
    return dict(loss_no=i,step=step,length=n,alternative=can)


def test_priority_multiple_events_and_lags():
    base = {j:"ordinary" for j in range(12)}
    chosen,source = events.focus_indices(base,[loss(1,50),loss(2,90),loss(3,150)])
    assert list(source)==[89,149,49,88]
    assert list(base)==list(range(12))
    assert len(chosen)==len(base)


@pytest.mark.parametrize("n,can",[(39,True),(40,False)])
def test_eligibility(n,can):
    assert events.focus_indices({0:"ordinary"},[loss(2,54,n,can)])==({0:"ordinary"},{})


def test_protected_strata_and_shortage():
    base = {j:"ordinary" for j in range(12)}
    base.update({49:"loss",48:"collision",46:"multiple",44:"early"})
    chosen,sources = events.focus_indices(base,[loss(1,50)])
    assert list(sources)==[39] and chosen[39]=="focus"
    assert set(base.items())-set(chosen.items())=={(11,"ordinary")}


def test_overlap_and_no_negative_steps():
    chosen,source = events.focus_indices({20:"ordinary",21:"ordinary"},[loss(2,1),loss(3,1)])
    assert len(chosen)==2 and list(source)==[0]


def test_no_event_preserves_ordinary_protocol():
    row = dict(seed=51,actions="1"*400,apples=[18],end_reason="no_food_limit",steps=400,won=False)
    a,b,_ = annotate(row)
    c,d,info = events.focused(row)
    assert info["focus"]==0 and np.array_equal(a,c) and np.array_equal(b,d)
    assert events.analyze_game(row)[2]==4


def test_censoring_and_recovery(monkeypatch):
    # Ambiguous tail choice, loss at step 1, recovery at 2, loss at 3.
    seq = iter([(7,2),(7,3),(7,4)]+[(7,0)]*9)
    monkeypatch.setattr(events,"masks",lambda *args:next(seq))
    row = dict(actions="1"*12,apples=[18],end_reason="no_food_limit",steps=12,won=False)
    row["actions"] = "0"+"1"*11
    e,v = events.scan(row)
    assert [x["step"] for x in e]==[1,3]
    assert e[0]["recovery"]==2
    assert v[3]["observed10"]==1 and not v[3]["observed30"]
    assert v[3]["preventable"]==v[3]["opportunities"]==2
    assert analysis.measures(v[3])["reloss_rate"]==1


def test_wall_hit_not_a_loss():
    row = dict(actions="0"*10,apples=[17],end_reason="wall_collision",steps=10,won=False)
    e,v = events.scan(row)
    assert not e and v[3]["avoidable"]==1


def test_seed_history_and_budget():
    d = run.partition()
    assert len(d["training"])==9*1024 and len(d["new"])==100
    assert 18*run.UPDATES==73728 and 18*run.SAMPLES==18874368
    assert run.checkpoint("D4-C",3)==run.checkpoint("D3-C",3)
    assert run.checkpoint("D4-C",4)!=run.checkpoint("D3-C",4)


def test_independent_rounds():
    a,b = run.history("D3-B",6)
    c,d = run.history("D4-B",6)
    assert a==c==["D2-B-1","D2-B-2","D2-B-3"]
    assert not set(b)&set(d) and len(b)==len(d)==3


def test_normal_slots_and_cursor():
    lengths = np.arange(3,400)
    batches = []
    for n in (95,122):
        labels = np.zeros(n,FIELDS)
        labels["length"] = 44
        idx,stat = run.train.draws(lengths,labels,1729,6,32)
        assert stat["maximum"]<=8 and stat["added"]==512
        restored,_ = run.train.draws(lengths,labels,1729,6,32)
        assert np.array_equal(idx["D2"][17:],restored["D2"][17:])
        batches.append(idx["D2"])
    assert np.array_equal(batches[0][:,:240],batches[1][:,:240])


def test_trial_unit_and_empty_classes():
    s = analysis.interval([1.,2.,3.])
    assert s["positive"]==3 and s["mean"]==2
    stats = analysis.classification(np.array([0,1]),np.array([0,0]))
    assert stats["forward_precision"]==.5 and stats["right_f1"] is None


def test_evaluation_count():
    tasks = list(run.jobs())
    assert len(tasks)==len(set(tasks))==27
    assert all(mode=="M0" for split,_,mode in tasks if split=="new")
    assert sum(name.startswith("D2") for _,name,_ in tasks)==3
