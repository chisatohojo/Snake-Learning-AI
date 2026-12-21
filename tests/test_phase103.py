"""Tests of extension-only semantics. No historical artifacts or GPU required."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from snake_learning_ai.phase102 import config
from snake_learning_ai.phase102_analysis import trace
from snake_learning_ai.phase103 import (START,STOP,PLAN,STEPS,NAMES,checkpoint,counters,
                                        guard,epsilon,OrderObservation,load_protocol,partial_result)
from snake_learning_ai.phase103_analysis import classify,branch_point
from snake_learning_ai.phase103_report import bootstrap,standardize,GROUPS


def test_identity_budget():
    assert len(STEPS)==10 and list(STEPS)==list(range(1100000,2000001,100000))
    assert len(NAMES)==5 and 90101 not in NAMES.values()
    for i,name in enumerate(NAMES):
        cfg = config(name)
        assert cfg["steps"]==START==1000000
        assert epsilon(START,cfg)==epsilon(STOP,cfg)==.05
        assert "phase10_2" in checkpoint(name,START).parts
        assert "phase10_3" in checkpoint(name,STOP).parts
        assert counters(i,START)["transitions"]==i*1000000
        assert counters(i,START+190000)["trial_steps"]==190000
    assert counters(4,STOP)["transitions"]==PLAN["additional"]==5000000
    with pytest.raises(ValueError):
        checkpoint("AS2-A",START)


def test_wait_requires_consecutive_recovery(tmp_path):
    events = []
    def stage(key,**kw):
        p.state.update(stage=key,**kw)
        events.append(key)
    p = SimpleNamespace(folder=tmp_path,state={"stage":"saving","detail":"check"},
                        stage=stage,wait=lambda *_:stage("waiting"),update=lambda **kw:p.state.update(kw))
    samples = iter([6050,3400,7500,7010,7200,7300,7400])
    low = guard(p,768,sample=lambda:dict(commit_free_mib=next(samples),rss_mib=123),
                pause=lambda t:None)
    assert low==3400 and events==["waiting","saving"]
    assert p.state["detail"]=="check"
    assert len((tmp_path/"commit.csv").read_text().splitlines())==7


def test_precycle_excludes_first_lap_but_dedup_keeps_it():
    with OrderObservation(load_protocol().make_env()) as env:
        row = dict(seed=145,actions=[1]*400,food_eaten=0,end_reason="no_food_limit",loop=True)
        events,_,by_len = trace(env,row,True,cycle_origin=True,bucket=int)
        assert sum(e["precycle"] for e in events)==1
        assert sum(e["unique"] for e in events)==2
        assert by_len[3]["steps"]==400


@pytest.mark.parametrize("lag,alive,expect",[(0,0,(False,False,False)),(3,4,(True,False,False)),
                                              (10,20,(True,True,False)),(50,100,(True,True,True))])
def test_extension_counts_successful_moves(lag,alive,expect):
    arms = [dict(action=a,gain=0,survival=n) for a,n in enumerate([0,lag,alive])]
    result = classify(lag,arms[1],1,arms)
    assert tuple(result[k] for k in ("beyond","extra10","extra50"))==expect


def test_forced_then_revert():
    class Greedy:
        def infer(self,bs):
            return [0.,-5.,-5.]
    with OrderObservation(load_protocol().make_env()) as source, OrderObservation(load_protocol().make_env()) as dest:
        source.reset(seed=1000000)
        for _ in range(9):
            source.step(0)
        g = source.unwrapped._game
        before = deepcopy(g)
        row = dict(seed=1000000,actions=[0]*10,length=len(g.snake),end_reason="wall_collision")
        point,arms = branch_point(source,dest,Greedy(),row,0)
        assert len(arms)==3 and point["beyond"] and point["safe_alt"]
        assert arms[0]["collision"] and arms[0]["survival"]==0 and arms[0]["free_after"] is None
        assert arms[1]["survival"]>0 and arms[2]["survival"]>0
        assert g.info()==before.info() and g.snake==before.snake


def test_denominators_and_paired_unit():
    assert bootstrap([.5]*5)==[.5,.5]
    data = {g:{40:dict(steps=2+i,tail=2),50:dict(steps=10,tail=0)} for i,g in enumerate(GROUPS)}
    rows = list(standardize(data,40))
    assert all(r["common"]==12 for r in rows)
    assert rows[0]["tail"]==pytest.approx(2/12)
    assert all(r["tail"] is None for r in standardize(data,60))


def test_share_violation_resumes_pending_episode(tmp_path,monkeypatch):
    part = tmp_path/"dev.partial.json"
    rows = [dict(seed=s,steps=1,actions=[0]) for s in [10,11]]
    part.write_text(json.dumps(dict(rows=rows[:1],seconds=1)))
    part.with_suffix(".tmp").write_text(json.dumps(dict(rows=rows,seconds=2)))
    replace = Path.replace
    attempts = []
    def busy(src,dst):
        attempts.append(src)
        if len(attempts)==1:
            raise PermissionError(5,"busy")
        return replace(src,dst)
    monkeypatch.setattr(Path,"replace",busy)
    assert partial_result(part,[10,11,12])["rows"]==rows
    assert len(attempts)==2 and not part.with_suffix(".tmp").exists()
    part.with_suffix(".tmp").write_text(json.dumps(dict(rows=rows+[rows[0]],seconds=3)))
    with pytest.raises(ValueError):
        partial_result(part,[10,11,12])
