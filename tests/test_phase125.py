from collections import Counter
import random
import numpy as np
import pytest

from snake_learning_ai import phase125_run as run
from snake_learning_ai import phase125_sample as sample
from snake_learning_ai.phase121_label import GROUPS
from snake_learning_ai.phase123_analysis import interval
from snake_learning_ai.phase125_inventory import check
from snake_learning_ai.phase125_probe import diagnostic_sites, categories


def game(actions="0"*10,food=1):
    return dict(actions=actions,seed=7,steps=len(actions),end_reason="wall_collision",
                apples=[food],won=False)


@pytest.mark.parametrize("r",[1,2,3])
def test_identical_baseline_and_common_draws(r):
    initial = run.draw(1729,r)
    assert initial.shape==(4096,256)
    assert np.array_equal(initial.ravel(),run.prev.plan(1729,r+8,547176))
    for n in (18000,31000,90000):
        mixed = run.draw(1729,r,n)
        assert np.array_equal(mixed[:,:248],initial[:,:248])
        local = mixed[:,248:].ravel()-(run.TRAIN+run.FIXED)
        assert local.min()>=0 and local.max()<n
        assert len(np.unique(local))==min(n,32768)
        assert max(Counter(local).values())<=8
        assert np.array_equal(mixed,run.draw(1729,r,n))


def test_pool_shortage_is_filled_with_fixed_examples():
    fallback = run.draw(2718,1)
    assert np.array_equal(fallback,run.draw(2718,1,0))
    extra = run.draw(2718,1,3)
    mask = extra>=run.TRAIN+run.FIXED
    assert int(mask.sum())==3*8
    assert np.array_equal(extra[~mask],fallback[~mask])


def test_lineage_and_budgets():
    assert run.history("J0-A",3)==[]
    for key in ("J1-C","J2-E"):
        assert run.history(key,2)==[key+"-1",key+"-2"]
        assert run.cp(key,0)==run.cp("K2-"+key[-1],0)
    assert len(run.TRIALS)==15
    assert 3*run.SIZE*len(run.TRIALS)==47185920
    assert run.START+3*run.UPDATES==146556
    assert Counter((split,mode) for split,_,mode in run.jobs())=={
        ("fixed","M0"):15,("fixed","M1"):15,("fixed","M2"):15,("new","M0"):20}
    assert set(run.NEW).isdisjoint([*run.bc.DEV,*run.bc.FIXED]) and max(run.NEW)<3000000


def test_short_episode_collision_precedence():
    row = game()
    selection,short = sample.select(row)
    assert set(selection)==set(range(10))
    assert {i for i,v in selection.items() if v==GROUPS[0]}=={4,8,9}
    assert short["collision"]==1
    flags = diagnostic_sites([row])
    assert "collision_5" in flags[7,5]
    y,b,_ = sample.label(row)
    assert y["step"].tolist()==list(range(1,11))
    assert len(b)==30
    masks_by_name = dict(categories(y,b,flags))
    assert masks_by_name["avoidable"].sum()==1
    assert masks_by_name["wall"].sum()==1


def test_no_food_loop_updates_history_and_has_no_collision_stratum():
    row = dict(game("2"*400),end_reason="no_food_limit")
    before = random.getstate()
    a,_ = sample.select(row)
    assert sample.select(row)[0]==a
    assert len(a)==32 and GROUPS[0] not in a.values()
    r,b,_ = sample.label(row)
    observed = list(run.inputs(r,b))
    assert len(set(observed))==32
    assert len({s[0] for s in observed})<=4
    assert r["repeat"].sum()>0
    assert random.getstate()==before
    events,bands,period = sample.count_decisions(row)
    assert not events and period==4
    assert bands[3]["steps"]==bands[3]["kept"]==400


def test_witnessed_food_and_no_lookahead():
    row = game("0"*10,211)
    row["apples"].append(1)
    r,b,_ = sample.label(row)
    assert r[0]["act"]==0 and r[0]["duration"]==1 and r[0]["ate"]
    assert r[1]["hunger"]==r[1]["history"]==0
    row["apples"][1] = 380
    other,_,_ = sample.label(row)
    assert r[0]==other[0]


def test_sampling_priority_and_diagnostic_superset(monkeypatch):
    row = game("0"*100)
    def boards(r):
        for i in range(100):
            yield i,(i,)*(3 if i<30 else 45),1,380,i,0,0
    monkeypatch.setattr(sample,"replay",boards)
    monkeypatch.setattr(sample,"masks",lambda b,*_: (3,2 if b[0] in (5,15,50,67,80) else 3))
    chosen,_ = sample.select(row)
    assert len(chosen)==32 and chosen[5]==GROUPS[1]
    assert {chosen[k] for k in (50,67,80)}=={GROUPS[2]}
    assert chosen.get(15)!=GROUPS[2]
    assert {k for k,v in chosen.items() if v==GROUPS[0]}=={89,94,98,99}
    assert chosen.items()<=sample.select(row,True)[0].items()
    assert sample.diagnostic_flags(row)[1]==(16,"repeat_loss")


def test_interval_is_paired_by_trial():
    s = interval([-2,2,2,-2,0])
    assert s["mean"]==0 and s["positive"]==2
    assert s["lower"]==pytest.approx(-s["upper"])


def test_history_scan_distinguishes_step_numbers_from_seeds(tmp_path):
    f = tmp_path/"games.json"
    f.write_bytes(b'{"transition": 2912505, "seed":2912561, "value":0.2912501}')
    assert check(f,history=False)[1]=={2912561}


def test_formal_partitions_are_disjoint():
    from snake_learning_ai.phase113 import read
    archived = run.PUBLIC/"partition.json"
    if not archived.exists():
        pytest.skip("formal seed list not generated")
    d = read(archived)
    seen = set([*run.bc.DEV,*run.bc.VALID,*run.bc.TRAIN,*run.bc.FIXED,*run.prev.NEW,*run.prev.PROBE])
    for k,n in (("train",15360),("diagnostic",640),("pilot",64),("new",100)):
        assert len(set(d[k]))==len(d[k])==n and seen.isdisjoint(d[k])
        assert all(0<=s<1000000 if k!="new" else s in run.NEW for s in d[k])
        seen.update(d[k])


def test_draws_round_trip_does_not_consume_global_rng():
    import torch
    rng = torch.get_rng_state()
    npstate = np.random.get_state()
    matrix = run.draw(7919,2,60000)
    assert run.digest(matrix)==run.digest(run.draw(7919,2,60000))
    assert torch.equal(rng,torch.get_rng_state())
    now = np.random.get_state()
    assert np.array_equal(npstate[1],now[1]) and npstate[2:]==now[2:]
    assert run.digest(matrix)!=run.digest(run.draw(7919,3,60000))
