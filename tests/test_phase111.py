"""Phase 11.1. Check optimized candidates against independent whole-game transitions."""
from collections import deque
from copy import deepcopy

import numpy as np
import pytest

from snake_learning_ai.afterstate import candidates, OrderObservation
from snake_learning_ai.game import BODY, FOOD, HEAD, NORTH
from snake_learning_ai.phase108_branch import snapshot, body_of
from snake_learning_ai.phase111 import (BITS, EXTRA, FULL, INF, SEEDS, Timing, batches, branches,
    field, load_protocol, manhattan, run, select, successors)
from snake_learning_ai.phase110 import paths
from snake_learning_ai.progress import Progress


def reference(body,food):
    seen = {body[0]:0}
    blocked = set(body)
    queue = deque(seen)
    path = False
    while queue:
        cell = queue.popleft()
        y,x = divmod(cell,20)
        for i,j in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if not (0<=i<20 and 0<=j<20):
                continue
            k = j*20+i
            path |= k==body[-1]
            if k not in seen and k not in blocked:
                queue.append(k)
                seen[k] = seen[cell]+1
    return len(seen)-1,path,seen.get(food,INF)


def check(game,obs):
    before = snapshot(game)
    body = body_of(game)
    food = int(game.board.argmax())
    empty = FULL ^ sum(BITS[i] for i in body)
    assert field(body[0],body[-1],empty,food)==reference(body,food)
    r,dest,m,d,area,tail = successors(body,game.direction,food,empty)
    bs = branches(game,body,food,r,dest)
    for a,b in enumerate(candidates(obs,game.steps_without_food)):
        assert np.array_equal(b.planes[:7],bs[a].planes)
        assert (b.reward,b.terminated,b.truncated)==(r[a],bs[a].terminated,bs[a].truncated)
        copy = deepcopy(game)
        event = copy.advance(a)
        if event=="collision":
            assert not tail[a] and d[a]==INF
        else:
            assert (area[a],tail[a],d[a])==reference(body_of(copy),food)
            assert m[a]==manhattan(dest[a],food)
    assert before==snapshot(game)


def test_reference_trajectory():
    rng = np.random.default_rng(117)
    with OrderObservation(load_protocol().make_env()) as env:
        obs,_ = env.reset(seed=1000000)
        for _ in range(100):
            check(env.unwrapped._game,obs)
            obs,_,done,cut,_ = env.step(int(rng.integers(3)))
            if done or cut:
                obs,_ = env.reset(seed=1000001)


def test_tail_and_growth():
    with OrderObservation(load_protocol().make_env()) as env:
        env.reset(seed=1000002)
        g = env.unwrapped._game
        g.snake = deque([(1,1),(1,2),(2,2),(2,1)])
        g.direction = NORTH
        g.board.fill(0)
        for j,(x,y) in enumerate(g.snake):
            g.board[y,x] = HEAD if j==0 else BODY
        g.board[0,1] = FOOD
        obs = env.observation(env.unwrapped._observation(g))
        check(g,obs)
        assert successors(body_of(g),NORTH,1,FULL ^ sum(BITS[i] for i in body_of(g)))[3][0]==0


def test_bfs_obstacle_and_infinite():
    for cells in [(0,1,21,20),(0,1,21,22,2),(0,1,2,22,21,20)]:
        assert field(0,cells[-1],FULL ^ sum(BITS[i] for i in cells),3)==reference(cells,3)
    assert reference((0,1,21,20),3)[2]==INF


def select_action(mode="G2",**kw):
    args=dict(hunger=100,length=10,repeat=False,r=[0,0,0],paths=[True]*3,
              d1=[2,1,1],d2=[3,2,1],g0=0,q=[6,5,4])
    return select(mode,**dict(args,**kw))[0]


@pytest.mark.parametrize("mode,early,late",[("G0",0,0),("G1",0,1),("G2",0,2),("G3",2,2),("G4",2,2)])
def test_thresholds_and_priorities(mode,early,late):
    assert select_action(mode,hunger=99)==early
    assert select_action(mode,hunger=100)==late
    assert select_action(mode,repeat=True,r=[0,1,0],paths=[True,False,True])==1
    assert select_action(mode,length=399,r=[0,0,1])==2
    assert select_action(mode,paths=[False]*3)==0
    assert select_action(mode,d2=[INF]*3,d1=[1,2,2])==0


def test_g4_fixed_order_fallback():
    assert select_action("G4",paths=[False,False,False],r=[-1,0,0])==1
    assert select_action("G4",paths=[False,True,True],d2=[INF]*3)==1
    assert select_action("G4",paths=[False]*3,r=[-1]*3)==0
    assert select_action("G4",d2=[4,2,2],q=None)==1
    assert select_action("G3",d2=[4,2,2],q=[9,2,3])==2
    assert select_action("G3",d2=[INF]*3,g0=2)==2


def test_legacy_and_notifications(tmp_path):
    class Dummy:
        def infer(self,bs):
            return np.array([.1,.2,.15],np.float32)
    with OrderObservation(load_protocol().make_env()) as env:
        ref=paths(env,1000000,Dummy(),("F3-E1",))["F3-E1"]
    t,info=run(1000000,"G0",None,Timing(),ref)
    with Progress(tmp_path,"11.1",outputs=tmp_path) as p:
        other,end=run(1000000,"G0",Dummy(),Timing(),notify=lambda n:p.update(transitions=n))
        assert np.array_equal(t,other) and info==end


def test_no_seed_overlap_or_rule_replication():
    for lo,hi in load_protocol().settings["seed_ranges_inclusive"].values():
        assert hi<EXTRA.start or lo>=EXTRA.stop
    assert len(EXTRA)==len(SEEDS)==100
    assert sum(j[2]=="G4" and not j[3] for j in batches())==1
    assert len(list(batches()))==57

def test_stalled_intervals_do_not_change_success_times():
    from snake_learning_ai.phase111 import DT
    from snake_learning_ai.phase111_analysis import Exposure,segments
    t=np.zeros(403,dtype=DT)
    t["hunger"][:3]=np.arange(3)
    t["hunger"][3:]=np.arange(400)
    t["length"][:3]=3
    t["length"][3:]=4
    t["reward"][2,0]=1
    t["origin"]=-1
    start,stop,ate=segments(t)
    assert start.tolist()==[0,3] and stop.tolist()==[3,403] and ate.tolist()==[True,False]
    g=Exposure()
    g.add(t,1000000,True)
    row=g.summarize(3,401,"all")
    assert row["mean"]==3 and row["h400_rate"]==.5
    assert row["bounded_q"] is None
    assert dict(split="fixed",**row)["fragmented"]==0


def test_g4_no_inference_and_packed_layout():
    from snake_learning_ai.phase111_media import frame_type
    assert frame_type(True).itemsize==15 and frame_type(False).itemsize==55
    assert "u" not in frame_type(True).names
    clock=Timing()
    t,end=run(1000000,"G4",None,clock)
    assert clock.nn==clock.inferred==0
    assert all(t["action"]==t["g4"])
    assert end["food_eaten"]==int((t["reward"][np.arange(len(t)),t["action"]]==1).sum())


def test_random_blocked_boards_bfs():
    rng=np.random.default_rng(6301)
    for length in [40,100,200,300,399]:
        for _ in range(40):
            cells=rng.permutation(400).tolist()
            body=cells[:length]
            mask=FULL ^ sum(BITS[k] for k in body)
            assert field(body[0],body[-1],mask,cells[-1])==reference(body,cells[-1])
