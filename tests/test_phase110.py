"""Phase 11.0 policy boundaries, state independence and shared-path verification."""
from collections import deque
from copy import deepcopy

import numpy as np
import pytest

from snake_learning_ai.afterstate import Branch, candidates, OrderObservation
from snake_learning_ai.game import SnakeGame, GameConfig, FOOD, BODY, HEAD, WEST, NORTH
from snake_learning_ai.phase110 import (ALL, SEEDS, choose, decide, geometry, load_protocol,
                                        paths, space, visit)
from snake_learning_ai.phase108_branch import snapshot, body_of
from snake_learning_ai.progress import Progress


def flood_reference(body):
    pending=deque([body[0]])
    reached=set()
    tail=False
    while pending:
        i=pending.popleft()
        if i in reached:
            continue
        reached.add(i)
        y,x=divmod(i,20)
        for a,b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            cell=b*20+a
            if 0<=a<20 and 0<=b<20:
                if cell==body[-1]:
                    tail=True
                if cell not in body and cell not in reached:
                    pending.append(cell)
    return len(reached)-1,tail,len(reached)-1<400-len(body)


def test_random_static_space():
    rng=np.random.default_rng(123)
    for _ in range(60):
        body=[int(rng.integers(400))]
        for i in range(120):
            x,y=body[-1]%20,body[-1]//20
            options=[b*20+a for a,b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1))
                     if 0<=a<20 and 0<=b<20 and b*20+a not in body]
            if not options:
                break
            body.append(int(rng.choice(options)))
        assert space(tuple(body))==flood_reference(body)


def test_tail_growth_and_rng():
    with OrderObservation(load_protocol().make_env()) as env:
        env.reset(seed=1000000)
        g=env.unwrapped._game
        g.snake=deque([(1,1),(1,2),(2,2),(2,1)])
        g.direction=NORTH
        g.board.fill(0)
        for j,(x,y) in enumerate(g.snake):
            g.board[y,x]=HEAD if j==0 else BODY
        g.board[0,1]=FOOD
        obs=env.observation(env.unwrapped._observation(g))
        original=snapshot(g)
        bs=candidates(obs,0)
        area,tail,split,size=geometry(body_of(g),bs)
        assert size==(5,4,4) and bs[2].reward==0 and bs[0].reward==1
        assert not bs[0].planes[2].any()
        for i in range(3):
            other=deepcopy(g)
            other.advance(i)
            assert (area[i],tail[i],split[i])==flood_reference(body_of(other))
        assert snapshot(g)==original


def policy(e,**kw):
    args=dict(base=0,locked=False,tail=True,rewards=(0,0,0),terminal=(False,)*3,q=(5,1,2),
              areas=(9,350,300),paths=(False,True,True),sizes=(10,10,10))
    args.update(kw)
    return choose(e,**args)


@pytest.mark.parametrize("e,expected",[(0,0),(1,2),(2,2),(3,2)])
def test_policy(e,expected):
    assert policy(e)==expected
    assert policy(e,areas=(10,20,30))==int(e==1)*2
    assert policy(e,areas=(11,20,30))==int(e==1)*2
    assert policy(e,rewards=(1,0,0))==(2 if e in (1,2) else 0)
    assert policy(e,paths=(False,False,False))==0
    assert policy(e,tail=False)==0
    assert policy(e,rewards=(-1,0,0),terminal=(True,False,False))==0
    assert policy(e,rewards=(1,0,0),terminal=(True,False,False),sizes=(400,399,399))==0
    assert policy(e,locked=True,rewards=(1,0,0))==0
    assert policy(e,q=(5,2,2))==int(e>0)
    assert policy(e,rewards=(0,0,-1))==int(e>0)


def test_f3_then_escape_then_path():
    bs=[Branch(None,r,False,False,0,None) for r in (0,0,1)]
    u=np.array([2,-3,-9],np.float32)
    actions,v=decide(bs,u,True)
    assert actions==(0,0,2,2)
    assert policy(1,base=actions[3],rewards=v[4],q=v[3],paths=(True,True,False),locked=True)==2
    assert policy(1,rewards=v[4],q=v[1])==1
    assert policy(1,rewards=v[4],q=v[3])==2
    assert policy(3,rewards=v[4],q=v[3])==2


def test_visit_history_separates_food_and_direction():
    seen={}
    body=(21,22,23)
    assert visit(seen,body,0,30,0)==visit(seen,body,1,30,1)==visit(seen,body,0,31,2)==-1
    assert visit(seen,body,0,30,3)==0


def test_shared_paths_unchanged_with_progress(tmp_path):
    class Dummy:
        def infer(self,bs):
            return np.array([.1,.2,.15],np.float32)
    with OrderObservation(load_protocol().make_env()) as env:
        joined=paths(env,1000001,Dummy())
        with Progress(tmp_path,"11.0",outputs=tmp_path) as p:
            for i,k in enumerate(ALL):
                p.update(evaluated=i)
                tr,end=paths(env,1000001,Dummy(),(k,))[k]
                assert np.array_equal(joined[k][0],tr) and end==joined[k][1]
    assert len(SEEDS)==100 and SEEDS.stop==2000100

def test_pairwise_recovery_with_absent_events():
    from collections import defaultdict
    import numpy as np
    from snake_learning_ai.phase110_analysis import paired_recovery
    counters=defaultdict(lambda:np.zeros((10,401)))
    counters["AS1","F3-E0"][5:,60]=(4,2,6,2,0)
    counters["AS1","F3-E3"][5:,60]=(2,2,4,0,0)
    counters["AS1","F3-E3"][5:,62]=(5,0,0,5,0)
    pairs={(r["contrast"],r["mode"]):r for r in paired_recovery(counters)
           if r["band"]=="60+" and r["method"]=="AS1"}
    a,b=(pairs["F3-E3",k] for k in ("F3-E0","F3-E3"))
    assert a["events"]==b["events"]==2
    assert a["recovery"]==0.5 and b["recovery"]==1
    assert a["latency"]==3 and b["latency"]==2
    assert pairs["F3-E1","F3-E0"]["recovery"] is None
