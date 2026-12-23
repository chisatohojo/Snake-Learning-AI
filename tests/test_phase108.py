"""Experiment identity, treatment separation and paired branch semantics."""
from copy import deepcopy

import numpy as np
import pytest

from snake_learning_ai import phase106, phase107, phase108
from snake_learning_ai.afterstate import OrderObservation
from snake_learning_ai.phase103 import load_protocol
from snake_learning_ai.phase108_eval import location, records
from snake_learning_ai import phase108_branch as branch
from snake_learning_ai.phase108_analysis import source, describe
from snake_learning_ai.phase107_analysis import loss_windows


def test_checkpoint_origin_and_counter():
    run=phase108.RUN
    assert run.previous is phase107
    assert run.method=="AS2" and run.channels==8 and run.parameters==244385
    assert list(run.steps)==list(range(2100000,3000001,100000))
    assert run.counters(4,3000000)["transitions"]==5000000
    for name in run.names:
        assert run.checkpoint(name,2000000)==phase107.RUN.checkpoint(name,2000000)
        assert run.checkpoint(name,3000000).is_relative_to(phase108.ROOT)
    with pytest.raises(ValueError):
        run.checkpoint("AS1-A",2000000)


def test_hash_mismatch_rejected():
    sources={}
    for name in phase108.NAMES:
        folder=phase107.ROOT/name
        hashes=phase108.PLAN["hashes"]
        sources[name]=dict(sha256=hashes[(folder/"checkpoints/step-2000000.pt").as_posix()],
                           model_sha256=hashes[(folder/"models/model-2000000.pt").as_posix()])
    phase108.check_sources(sources)
    for key in ("sha256","model_sha256"):
        changed=deepcopy(sources)
        changed["AS2-B"][key]="wrong"
        with pytest.raises(ValueError,match="hash mismatch"):
            phase108.check_sources(changed)


def test_frozen_sources_and_excluded_seeds():
    assert location(3,"AS2-A").is_relative_to(phase108.ROOT)
    assert location(2,"AS2-A").is_relative_to(phase107.ROOT)
    assert location(3,"AS1-E").is_relative_to(phase106.ROOT)
    assert source("AS2",2000000)==phase107.ROOT
    assert source("AS2",2100000)==phase108.ROOT
    with pytest.raises(ValueError):
        location(4,"AS2-A")
    with pytest.raises(ValueError):
        records(3,"AS2-A",1000000)


def test_development_distribution():
    x=describe([dict(food_eaten=s,loop=s==0,survival_steps=40) for s in (0,2,2,12)])
    assert x==dict(n=4,score=4,median=2,maximum=12,survival=40,loops=1,loop_rate=.25)


@pytest.mark.parametrize("lag",[0,1,10,50])
def test_extension_boundary_includes_forced_move(lag):
    rows=[dict(action=i,life=v,gain=0) for i,v in enumerate((lag,lag+10,lag+50))]
    branch.compare(rows,0)
    a,b,c=rows
    assert a["actual"] and not a["passed"]
    assert b["passed"] and b["plus10"] and not b["plus50"]
    assert c["plus50"] and c["alternative"] and c["best"]
    assert c["survived100"]==(lag==50)


def test_retain_actual_when_better():
    rows=[dict(action=i,life=v,gain=0) for i,v in enumerate((4,4,10))]
    branch.compare(rows,2)
    assert rows[0]["alternative"] and rows[2]["best"] and not rows[0]["passed"]
    assert rows[0]["life_delta"]==-6


def test_censoring_and_time_origin():
    t=np.zeros(51,dtype=phase106.TRACE)
    t["tail"][0]=True
    lost,_,_,known,hit=loss_windows(t,"no_food_limit")
    assert lost[1] and known[1] and not hit[1]
    assert not loss_windows(t[:-1],"no_food_limit")[3].any()


def test_fork_noninterference_and_original_path(monkeypatch):
    class Straight:
        def infer(self,bs):
            return np.array([5,-10,-10],dtype=np.float32)
    monkeypatch.setattr(branch,"LAGS",[0,1,3,5])
    with OrderObservation(load_protocol().make_env()) as env:
        net=Straight()
        traces,ends=phase106.paths(env,1000002,net,modes=(0,))
        ref=traces[0].copy()
        saved=branch.snapshot(env.unwrapped._game)
        arrays,rows=branch.forks(env,1000002,net,traces[0],ends[0])
        assert branch.snapshot(env.unwrapped._game)==saved
        np.testing.assert_array_equal(ref,traces[0])
        assert len(rows)==len(arrays)==12
        for r in rows:
            tr=arrays[f"l{r['lag']}a{r['action']}"]
            assert tr["action"][0]==r["action"] and (tr["action"][1:]==0).all()
            if r["actual"]:
                assert r["life"]==r["lag"] and not r["passed"]
                np.testing.assert_array_equal(ref[r["start"]:],tr)
            if not r["life"]:
                assert r["tail_after"] is None and r["free_delta"] is None
