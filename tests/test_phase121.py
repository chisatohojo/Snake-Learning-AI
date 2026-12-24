"""DAgger: deterministic sampling, observability and fair controls."""
from copy import deepcopy
import random
import numpy as np
import pytest
import torch

from snake_learning_ai import phase120_eval as ev
from snake_learning_ai import phase121_run as run
from snake_learning_ai import phase121_train as train
from snake_learning_ai import phase121_label as lab
from snake_learning_ai.phase113_search import START, spaces, moves
from snake_learning_ai.phase120 import Learner, save_pt, load, match


def test_seed_barrier():
    p = train.partition()
    groups = [p[k] for k in ("training","pilot","diagnostic")]
    groups.extend([run.NEW,ev.FIXED,ev.DEV,ev.NEW,ev.TRAIN,ev.VALID])
    assert max(map(max,groups))<3000000
    assert len(set().union(*groups))==sum(map(len,groups))


@pytest.mark.parametrize("h,f,valid", [(399,211,True),(399,212,False),(398,212,True)])
def test_residual_horizon(h,f,valid):
    history = {START}
    route,kind,info = lab.query(START,1,f,h,history)
    assert (route,kind)==ev.replanning(START,1,f,h,history)
    assert (info["outcome"]=="valid")==valid
    assert info["duration"]<=400-h
    assert history=={START}


def test_blocked_is_not_a_label():
    _,kind,result = lab.query((0,1,21,20,40),3,30,2,set())
    assert kind=="fallback" and result["outcome"]=="blocked" and not result["legal"]


def test_no_food_or_rng_leak():
    g = ev.SnakeGame(ev.GameConfig(),np.random.default_rng(2))
    # Queries use only the current apple, never the generator.
    state = deepcopy(g.rng.bit_generator.state)
    for f in [100,212,19,216,391]:
        route,_,info = lab.query(START,1,f,5,set())
        assert info["ate"]
        b,d = START,1
        for i,a in enumerate(route):
            _,x,d,_,eat = next(m for m in moves(b,d,spaces(b),f) if m[0]==a)
            if eat:
                assert x==f and i+1==info["duration"]
                break
            b = (x,)+b[:-1]
    assert state==g.rng.bit_generator.state


def test_sampling_short_game_and_same_label():
    r = dict(seed=71,actions="000",apples=[211,16],end_reason="self_collision")
    idx,report = lab.sample(r)
    assert len(idx)==3 and report["short"]==29
    labels,body,_ = lab.annotate(r)
    assert labels["agree"][0] and labels["outcome"][0]==0
    assert tuple(body[:3])==START[::-1]
    assert list(labels["hunger"])==[0,0,1]


def test_sampling_fill_and_history():
    r = dict(seed=71,actions="1"*64,apples=[177],end_reason="no_food_limit")
    idx,report = lab.sample(r)
    assert len(idx)==32 and report["filled"]>=8
    assert lab.sample(r)==(idx,report)
    records,_,_ = lab.annotate(r)
    assert all(x["repeat"] for x in records if x["step"]>6)


def test_witness_does_not_depend_on_later_meals():
    a = lab.annotate(dict(seed=91,actions="00",apples=[211,212],end_reason="board_filled"))[0]
    b = lab.annotate(dict(seed=91,actions="01",apples=[211,399],end_reason="wall_collision"))[0]
    # Which stratum requested a query can depend on the terminal event.
    # No field of the query response may depend on that selection.
    for k in lab.FIELDS.names:
        if k!="group":
            assert a[0][k]==b[0][k]


@pytest.mark.parametrize("mode",ev.MODES)
def test_intervention_consistency(mode):
    gen = random.Random(321)
    for seed in range(4):
        ref = ev.Track(seed,False)
        g = run.Game(seed)
        for i in range(256):
            scores = np.asarray([gen.randrange(3) for _ in range(3)])
            ref.advance(mode,scores)
            g.advance(mode,scores)
            assert ref.actions==g.actions and g.g.info()==ref.g.info()
            assert ref.interventions==g.interventions
            if ref.g.end_reason:
                break
            assert ref.body==g.body and ref.free==g.free


def synthetic(n):
    rows = np.zeros(n,lab.FIELDS)
    rows["length"] = np.resize(run.LOW,n)
    rows["seed"] = np.arange(n)
    return rows


@pytest.mark.parametrize("n",[0,2,111])
def test_matched_slots_and_recovery(n):
    length = np.arange(3,400)
    rows = synthetic(n)
    draws,stats = train.draws(length,rows,412,1,10)
    assert stats["maximum"]<=train.CAP
    assert stats["added"]==min(n*train.CAP,160)
    mask = draws["D2"]>=len(length)
    assert np.all(draws["D1"]<len(length))
    assert np.array_equal(draws["D0"][~mask],draws["D1"][~mask])
    assert np.array_equal(draws["D1"][~mask],draws["D2"][~mask])
    expected = rows["length"][draws["D2"][mask]-len(length)]
    assert np.array_equal(np.digitize(length[draws["D1"][mask]],run.LOW),np.digitize(expected,run.LOW))
    retry,_ = train.draws(length,rows,412,1,10)
    for k in draws:
        assert np.array_equal(draws[k][4:],retry[k][4:])


def test_extra_tensor_and_resume(tmp_path):
    rows = synthetic(2)
    coords = np.concatenate([np.arange(n) for n in rows["length"]])
    rows["food"] = 121
    rows["act"] = [0,1]
    rows["hunger"] = [1,399]
    boards = train.append_boards(None,rows,coords,"cpu")
    ids = torch.tensor([0,1])
    boardsx,_ = boards.decode(ids)
    for i,r in enumerate(rows):
        direct = np.zeros((9,400),np.float32)
        ev.encode(direct,tuple(reversed(range(r["length"]))),0,121,r["hunger"])
        assert np.array_equal(boardsx[i].numpy().reshape(9,400),direct)
    a = Learner(boards,7,2,"fp32")
    a.run(ids)
    save_pt(tmp_path/"cp.pt",a.snapshot())
    a.run(ids.flip(0))
    expected = deepcopy(a.snapshot())
    b = Learner(boards,7,2,"fp32",load(tmp_path/"cp.pt"))
    b.run(ids.flip(0))
    match(expected,b.snapshot())


def test_timestamp_encoding():
    obj = object.__new__(run.Policy)
    obj.eye = torch.eye(4)
    obj.cells = torch.arange(400)
    obj.level = torch.tensor(ev.LEVELS)
    v = torch.full((1,406),-401,dtype=torch.int32)
    v[0,:6] = torch.tensor([813,4,210,212,1,111])
    b = (210,209,229,230)
    v[0,6+np.array(b)] = torch.arange(813,809,-1,dtype=torch.int32)
    expected = np.zeros((9,400),np.float32)
    ev.encode(expected,b,1,212,111)
    assert np.array_equal(obj.inputs(v).numpy().reshape(9,400),expected)
