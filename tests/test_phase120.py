"""Behavior cloning and diagnostics. Small synthetic fixtures do not use formal seeds."""
import numpy as np
import pytest
import torch

from snake_learning_ai.game import GameConfig, SnakeGame
from snake_learning_ai.phase113 import SPLITS
from snake_learning_ai.phase113_search import START, spaces
from snake_learning_ai.phase120_data import (FIELDS, TRAIN, VALID, FIXED, DEV, NEW,
    duplicates, p0, path, reconstruct, verify)
from snake_learning_ai.phase120 import (Boards, Learner, Sampling, network, weights_id,
    match, save_pt, load)
from snake_learning_ai.phase120_eval import (agreement, choose, details, encode,
    replanning, rollout)


def small_game(seed):
    g = SnakeGame(GameConfig(),np.random.default_rng(seed))
    apples = [int(g.board.argmax())]
    actions = ""
    while not g.end_reason:
        actions += "0"
        result = g.advance(0)
        if result == "food":
            apples.append(int(g.board.argmax()))
    return dict(seed=seed,actions=actions,apples=apples,logs=[],**g.info())


def test_partitions_and_read_barrier():
    groups = [TRAIN, VALID, DEV, *SPLITS.values(), NEW, range(830000,830004)]
    assert all(max(s)<3000000 for s in groups)
    assert sum(map(len,groups)) == len(set().union(*groups))
    assert len(TRAIN)==256 and len(VALID)==32
    for s in (DEV.start,FIXED.start,NEW.start):
        with pytest.raises(ValueError):
            path(s)


def test_codec_stacks_boundary_and_hunger():
    rows = [reconstruct(small_game(s)) for s in range(2)]
    for r in rows:
        verify(r)
    combined = np.concatenate(rows)
    offsets = np.cumsum([0,*map(len,rows)])
    boards = Boards(combined,offsets,"cpu")
    x, y = boards.decode(torch.arange(len(combined)))
    assert np.array_equal(y.numpy(),combined["act"])
    for i, r in enumerate(combined):
        direct = np.zeros((9,400),np.float32)
        body = tuple(range(210+int(r["hunger"]),207+int(r["hunger"]),-1))
        encode(direct,body,int(r["face"]),int(r["food"]),int(r["hunger"]))
        assert np.array_equal(x[i].numpy().reshape(9,400),direct)
    assert x.shape==(len(combined),9,20,20)
    assert torch.equal(x[offsets[1],7,10,8:11],torch.arange(1,4)/400)
    assert x[offsets[1],8].count_nonzero()==0


def test_inputs_unchanged_by_annotations():
    rows = reconstruct(small_game(10))
    copy = rows.copy()
    for k in ("legal","act","diff","plan","offset","start","ate","p0"):
        copy[k] = 1
    idx = torch.arange(len(rows))
    a,b = [Boards(r,[0,len(r)],"cpu").decode(idx)[0] for r in (rows,copy)]
    assert torch.equal(a,b)


def test_full_body_recovery_growth_and_tail():
    rows = np.zeros(5,FIELDS)
    rows["head"] = [210,211,231,230,210]
    rows["length"] = [3,4,4,4,4]
    rows["food"] = [211,18,18,18,18]
    rows["face"] = [1,1,2,3,0]
    rows["hunger"] = [1,0,1,2,3]
    planes,_ = Boards(rows,[0,5],"cpu").decode(torch.arange(5))
    for i,body in enumerate([(210,209,208),(211,210,209,208),(231,211,210,209),
                             (230,231,211,210),(210,230,231,211)]):
        direct = np.zeros((9,400),np.float32)
        encode(direct,body,rows["face"][i],rows["food"][i],rows["hunger"][i])
        assert np.array_equal(planes[i].numpy().reshape(9,400),direct)


def test_duplicates_with_different_plan_history():
    rows = reconstruct(small_game(11))
    second = rows.copy()
    second["act"][0] = 1
    second["plan"][0] = 1
    second["hunger"][1] += 1
    r = duplicates(np.concatenate([rows,second]),np.array([0,len(rows),2*len(rows)]))
    assert r["repeated_spatial"]==len(rows)
    assert r["repeated_input"]==len(rows)-1
    assert r["different_action"]==r["changed_plan"]==1


@pytest.mark.parametrize("method",["I0","I1"])
def test_sampling_cursor_and_effective_overlap(method):
    rows = np.zeros(200,FIELDS)
    rows["legal"][0] = 7
    rows["length"][0] = 390
    rows["diff"][0] = 1
    sample = Sampling(rows,np.array([0,100,200]))
    a = sample.epoch(method,12,3)
    np.random.default_rng(999).random(1000)
    assert np.array_equal(sample.epoch(method,12,3)[31:],a[31:])
    assert not np.array_equal(sample.epoch(method,12,4),a)
    if method=="I1":
        stats = sample.stats(a,method,3)
        assert stats[3]["draws"]>=80 and stats[3]["episodes"]==1
    assert len(a)==len(rows)


def test_initialization_and_class_count():
    a,b = network(17),network(17)
    assert weights_id(a)==weights_id(b)!=weights_id(network(18))
    assert sum(p.numel() for p in a.parameters())==244931
    assert a(torch.zeros(2,9,20,20)).shape==(2,3)


def test_optimizer_cursor_rng(tmp_path):
    rows = reconstruct(small_game(5))
    data = Boards(rows,[0,len(rows)],"cpu")
    ids = torch.arange(4)
    t = Learner(data,11,4,"fp32")
    t.run(ids)
    save_pt(tmp_path/"cp.pt",t.snapshot())
    expected = torch.rand(10)
    t.run(ids.flip(0))
    s = Learner(data,11,4,"fp32",load(tmp_path/"cp.pt"))
    assert torch.equal(torch.rand(10),expected)
    s.run(ids.flip(0))
    match(t.snapshot(),s.snapshot())


def test_modes_ties_vacating_tail_and_trap():
    b = (21,41,42,22)
    free = spaces(b)
    q = np.array([0,1,2])
    assert choose("M1",q,b,0,0,free)==2
    assert choose("M2",q,b,0,0,free)==2
    for m in ("M0","M1","M2"):
        assert choose(m,np.ones(3),START,1,190,spaces(START))==0
    b = (0,1,21,20,40)
    for m in ("M1","M2"):
        assert choose(m,q,b,3,22,spaces(b))==2


def test_m0_does_not_use_masks():
    b = (0,1,2)
    q = np.array([7,6,5])
    assert choose("M0",q,b,3,21,spaces(b))==0
    assert choose("M1",q,b,3,21,spaces(b))==1


def test_m2_does_not_minimize_food_distance():
    assert choose("M2",np.array([2,1,0]),START,1,190,spaces(START))==0
    assert p0(START,1,190,spaces(START),False)[0]==1


def test_unassisted_repeatable_actions():
    def straight(games):
        return np.zeros((len(games),3))
    first = rollout(straight,range(2),"M0",capture=[0])
    second = rollout(straight,range(2),"M0",capture=[0])
    assert first==second
    assert first[0]["end_reason"]=="wall_collision"
    assert details(first[0])["avoidable"]==1


def test_replan_respects_deadline_and_history():
    history = {START}
    assert replanning(START,1,190,399,history)[0]==[1]
    assert len(replanning(START,1,213,399,history)[0])==1
    assert history=={START}


def test_agreement_denominator_and_no_mistaking_turns():
    r = reconstruct(small_game(1))
    predicted = np.zeros(len(r),dtype=int)
    predicted[1] = 1
    r["act"][1] = 2
    metrics, mismatch = agreement("test",1,r,[0,len(r)],predicted)
    assert mismatch[0]["first"]==2
    assert metrics[0]["true2_pred1"]==1
    assert metrics[0]["macro_f1"] is not None
    assert next(m for m in metrics if m["group"]=="397-399")["accuracy"] is None
