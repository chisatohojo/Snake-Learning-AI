"""Untied spatial CNNs. No recurrent state across environment steps."""
from copy import deepcopy
import torch
from torch.nn import functional as F
from .phase124_model import Spatial

DEPTH = {"X0":4,"X1":6,"X2":8}
PARAMS = {"X0":272675,"X1":291171,"X2":309667}


class Depth(Spatial):
    def __init__(self,seed,method):
        super().__init__(seed,False)
        for _ in range(DEPTH[method]-4):
            block = deepcopy(self.blocks[-1])
            with torch.no_grad():
                block.weight.zero_()
                block.bias.zero_()
            self.blocks.append(block)
        self.iterations = len(self.blocks)
        assert sum(x.numel() for x in self.parameters())==PARAMS[method]
        assert len({x.data_ptr() for x in self.parameters()})==len(list(self.parameters()))

    def features(self,x,skip=None):
        h = self.front(x)
        for i in range(self.iterations):
            if i!=skip:
                h,_ = self.step(h,i)
        return h


def geometry(depth):
    """Backward set traversal vs independent forward bit propagation on a finite grid."""
    import numpy as np
    layers = [(9,32,1),(32,32,2)]+[(32,32,1)]*depth+[(32,64,2)]
    ref = [1<<j for j in range(400)]
    n,jump,rf = 20,1,1
    log,edges = [],[]
    for layer,(a,b,s) in enumerate(layers):
        m = n//s
        residual = 2<=layer<2+depth
        nxt = []
        for i in range(m*m):
            y,x = divmod(i,m)
            mask = ref[i] if residual else 0
            for u in range(max(0,y*s-1),min(n,y*s+2)):
                for v in range(max(0,x*s-1),min(n,x*s+2)):
                    mask |= ref[u*n+v]
            nxt.append(mask)
        edges.append((n,m,s,residual))
        n = m
        rf += 2*jump
        jump *= s
        ref = nxt
        log.append(dict(depth=depth,layer=layer+1,in_ch=a,out_ch=b,size=n,stride=s,
                        params=(9*a+1)*b,mac=9*a*b*n*n,residual=residual,rf=rf))
    cells = []
    for i,mask in enumerate(ref):
        points = {divmod(i,5)}
        for size,_,stride,skip in reversed(edges):
            prev = points.copy() if skip else set()
            for y,x in points:
                for k in range(9):
                    u,v = y*stride+k//3-1,x*stride+k%3-1
                    if 0<=u<size and 0<=v<size:
                        prev.add((u,v))
            points = prev
        assert sum(1<<(y*20+x) for y,x in points)==mask
        ys,xs = zip(*points)
        cells.append(dict(depth=depth,y=i//5,x=i%5,accessible=len(points),mask=f"{mask:0100x}",
                          left=min(xs),right=max(xs),top=min(ys),bottom=max(ys)))
    assert len(ref)==25 and np.bitwise_or.reduce(np.array(ref,dtype=object))==(1<<400)-1
    summary = dict(depth=depth,params=sum(x["params"] for x in log)+1601*128+129*3,
                   mac=sum(x["mac"] for x in log)+1600*128+128*3,rf=rf,
                   mean=sum(x["accessible"] for x in cells)/25,
                   full=sum(x["accessible"]==400 for x in cells),
                   residual_adds=3200*depth,fc_support=400)
    return summary,log,cells


def inspect(net,x,y,grad=True):
    """Diagnostics only. No parameter update or change to future rollouts."""
    net.zero_grad(set_to_none=True)
    h=net.front(x)
    stages=[]
    assert h.min()>=0
    for i in range(net.iterations):
        out,r=net.step(h,i)
        stages.append((h,r,out))
        h=out
    z=net.back(h)
    if grad:
        F.cross_entropy(z,y).backward()
    stats=[]
    with torch.no_grad():
        for i,(a,b,c) in enumerate(stages):
            w=net.blocks[i].weight
            stats.append(dict(block=i+1,weight=w.norm().item(),bias=net.blocks[i].bias.norm().item(),
              gradient=w.grad.norm().item() if grad else None,feature=c.norm().item(),
              ratio=(b.norm()/a.norm().clamp_min(1e-12)).item(),active=(c>0).float().mean().item(),
              dead=int((c.amax((0,2,3))==0).sum()),minimum=c.min().item(),
              cosine=F.cosine_similarity(a.flatten(1),c.flatten(1)).mean().item(),
              separation=(w-net.blocks[i-1].weight).norm().item() if i else None))
    return z.detach(),stats
