"""Synthetic tests of switching and invariance. No synthetic input is used to train."""
from collections import deque
import numpy as np

from .game import BODY,HEAD,FOOD,GameConfig,SnakeGame
from .phase906_space import static
from .phase121_label import masks,spaces,NEXT
from .phase123_probe import matched


def rotate(point,k):
    x,y = point
    for _ in range(k):
        x,y = 19-y,x
    assert 0<=x<20 and 0<=y<20
    return 20*y+x


def make(points,d,food,action):
    return tuple(rotate(v,d) for v in points),d,rotate(food,d),0,action


def wall():
    """The tail bends back toward the divider, entirely in the distant half."""
    for d in range(4):
        for x in range(3,17):
            for width in range(3,min(x,19-x)+1):
                for rise in (3,6,9):
                    for side in (-1,1):
                        pts = [(x,k) for k in range(20)]
                        pts.extend((x+side*i,19) for i in range(1,width+1))
                        pts.extend((x+side*width,19-j) for j in range(1,rise+1))
                        pts.extend((x+side*(width-i),19-rise) for i in (1,2))
                        yield make(pts,d,(1,6),1 if side<0 else 2)


def interior():
    """A remote closed pocket changes aspect ratio, preserving the exit side."""
    for d in range(4):
        for x in range(7,13):
            for y in range(5,14):
                for side in (-1,1):
                    for depth,width in [(5,6),(6,5)]:
                        pts = [(x,y+i) for i in range(depth+1)]
                        pts.extend((x+side*i,y+depth) for i in range(1,width+1))
                        pts.extend((x+side*width,j) for j in range(y+depth-1,y-6,-1))
                        pts.extend((x+side*i,y-5) for i in range(width-1,-1,-1))
                        pts.extend((x,j) for j in range(y-4,y))
                        pts.extend((x-side*i,y-1) for i in (1,2,3))
                        yield make(pts,d,(0,19),2 if side<0 else 1)


def validate(records):
    assert len(records)%2==0
    game = SnakeGame(GameConfig(),np.random.default_rng(124))
    for i,(b,d,f,h,act) in enumerate(records):
        assert len(set(b))==len(b) and f not in b and 3<=len(b)<400
        assert all(a in NEXT[z] for a,z in zip(b,b[1:])) and NEXT[b[1]][d]==b[0]
        legal,paths = masks(b,d,f,spaces(b))
        assert legal==6 and paths==1<<act
        for a in range(3):
            game.snake = deque((k%20,k//20) for k in b)
            game.board.fill(0)
            game.board.flat[list(b[1:])] = BODY
            game.board.flat[b[0]] = HEAD
            game.board.flat[f] = FOOD
            game.end_reason = None
            game.steps_without_food = h
            game.direction = d
            game.steps = 0
            event = game.advance(a)
            assert (event=="collision")==(a==0)
            if a:
                nxt = tuple(20*y+x for x,y in game.snake)
                assert static(nxt,game.direction,f)["tail"]==(a==act)
        if i%2:
            prev = records[i-1]
            assert prev[1:4]==(d,f,h) and len(b)==len(prev[0])
            def near(snake):
                return {v:k for k,v in enumerate(snake) if
                        max(abs(v%20-b[0]%20),abs(v//20-b[0]//20))<=4}
            assert near(b)==near(prev[0])


def controls():
    for name,generate in (("original",matched),("wall",wall),("interior",interior)):
        records = list(generate())
        validate(records)
        yield name,records
