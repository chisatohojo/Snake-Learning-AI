"""Phase 12.8 independent spatial oracle, causal labels, draws and forced branches."""
from copy import deepcopy
import numpy as np
import pytest

from snake_learning_ai import phase128_data as data, phase128_mix as mix
from snake_learning_ai import phase128_branch as branch
from snake_learning_ai.phase113_search import spaces
from snake_learning_ai.phase121_label import masks, annotate


def oracle(b,d,f):
    legal = tails = 0
    def adjacent(cell,face):
        y,x = divmod(cell,20)
        dy,dx = [(-1,0),(0,1),(1,0),(0,-1)][face]
        if 0<=y+dy<20 and 0<=x+dx<20:
            return (y+dy)*20+x+dx
    for i,turn in enumerate([0,-1,1]):
        dest = adjacent(b[0],(d+turn)%4)
        rest = b if dest==f else b[:-1]
        if dest is None or dest in rest:
            continue
        legal |= 1<<i
        seen = set(rest[:-1]) | {dest}
        queue = [dest]
        for cell in queue:
            if cell==rest[-1]:
                tails |= 1<<i
                break
            for j in range(4):
                v = adjacent(cell,j)
                if v is not None and v not in seen:
                    seen.add(v)
                    queue.append(v)
    return legal,tails


def test_route_oracle():
    rng = np.random.default_rng(128)
    count = 0
    for _ in range(100):
        b,d = (210,209,208),1
        for j in range(60):
            f = int(rng.choice(sorted(set(range(400))-set(b))))
            legal,tails = oracle(b,d,f)
            assert (legal,tails)==masks(b,d,f,spaces(b))
            assert (tails|legal)==legal
            count += data.mixed(legal,tails)
            if not legal:
                break
            a = rng.choice([i for i in range(3) if legal&(1<<i)])
            d = (d+[0,-1,1][a])%4
            dest = b[0]+(-20,1,20,-1)[d]
            b = (dest,)+(b if dest not in b else b[:-1])
    assert count>0


@pytest.mark.parametrize("legal,tails,result",[(7,7,False),(7,0,False),(6,2,True),(1,1,False)])
def test_mixed(legal,tails,result):
    assert data.mixed(legal,tails)==result


def test_inconsistent_bit():
    with pytest.raises(AssertionError):
        data.mixed(1,3)


def test_teacher_prefix():
    row = dict(seed=128,actions="00000",apples=[211,291])
    selection = ({0:"fill"},{})
    original = deepcopy(row)
    x = annotate(row,selection=selection)[0]
    assert row==original and x["act"][0]==0 and x["ate"][0]
    row.update(actions="02111",apples=[211,111],end_reason="no_food_limit")
    np.testing.assert_array_equal(x,annotate(row,selection=selection)[0])


def test_quotas():
    rng = np.random.default_rng(128)
    cls = np.repeat(np.arange(7),100)
    mixed = np.tile(np.arange(100)%4==0,7)
    ids = mix.targeted(rng,cls,mixed,np.arange(100,107),305)
    assert np.bincount(ids).max()<=8 and mixed[ids].sum()==305
    np.testing.assert_array_equal(np.bincount(cls[ids]),np.arange(100,107))


def test_underfilled_redistributes_without_breaking_cap():
    cls = np.array([1,1,2,2])
    need = np.array([20,0,0,0,0,0,0])
    rng = np.random.default_rng(1)
    flags = np.array([1,0,0,0],bool)
    ids = mix.targeted(rng,cls,flags,need,12)
    assert len(ids)==20 and flags[ids].sum()==8 and np.bincount(ids).max()<=8
    with pytest.raises(ValueError):
        mix.targeted(rng,cls,flags,need*2,12)


def test_swap_preserves_counts():
    keys = np.array([3,3,1,2,5,8])
    shared = np.array([[3],[1],[4]])
    extra = np.array([[0,3],[4,5],[1,2]])
    mix.distinct_batches(np.random.default_rng(1),shared,extra,keys)
    assert sorted(extra.ravel())==list(range(6))
    assert all(len(set(v))==3 for v in np.column_stack([shared,keys[extra]]))


def test_sources():
    assert mix.archives("U3-B",2)==["U3-B-1","U3-B-2"]
    with pytest.raises(AssertionError):
        mix.archives("U1-A",1)


def test_branch_status():
    x = dict(score=0,frames=[dict(path=False,safe=True),dict(path=True)],
             duration=10,end="no_food_limit")
    y = branch.metrics(x)
    assert y["alive10"]==1 and y["alive50"] is None and y["recovered"]==1
    y = branch.metrics(dict(x,end="wall_collision"))
    assert y["alive10"]==0 and y["live"]==9 and y["collision"]==1


def test_branch_one_vote():
    def case(a):
        return dict(action=a,student=1,teacher=2,seed=9,model="test",
                    frames=[dict(path=a>0,safe=True)],score=a,duration=100,end="horizon")
    a,b = list(branch.compare([case(i) for i in range(3)]))
    assert a["left_gain"]==2 and a["right_gain"]==1
    assert b["left_gain"]==1.5 and b["right_gain"]==0
