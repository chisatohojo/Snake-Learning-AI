"""Four spatial updates within a single decision. No temporal state."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phase120 import network as baseline

COUNTS = (0,1,2,3,4,5,6,8,12,16)
DEV_COUNTS = (0,1,2,4,8)
PARAMS = dict(K0=244931,K1=244931,K2=272675)


class Spatial(nn.Module):
    def __init__(self,seed,shared):
        super().__init__()
        template = baseline(seed)
        self.front = template[:4]
        # Reuse the randomly initialized tensor values, never trained weights.
        with torch.random.fork_rng(devices=[]):
            block = nn.Conv2d(32,32,3,padding=1).to(memory_format=torch.channels_last)
        block.load_state_dict(template[4].state_dict())
        self.blocks = nn.ModuleList([block] if shared else [deepcopy(block) for _ in range(4)])
        self.back = template[6:]
        self.iterations = 4

    def step(self,h,i):
        conv = self.blocks[0 if len(self.blocks)==1 else i]
        residual = .25*conv(h)
        return F.relu(h+residual),residual

    def forward(self,x):
        h = self.front(x)
        for i in range(self.iterations):
            h,_ = self.step(h,i)
        return self.back(h)


def network(method,seed):
    if method=="K0":
        return baseline(seed)
    if method not in ("K1","K2"):
        raise ValueError(method)
    return Spatial(seed,method=="K1")


def reference(k0,x):
    """Functional unrolling, using ordinary convolutions and K0's initial tensors."""
    def conv(i,h,stride):
        return F.relu(F.conv2d(h,k0[i].weight,k0[i].bias,stride=stride,padding=1))
    h = conv(2,conv(0,x,1),2)
    for _ in range(4):
        h = torch.relu(torch.add(h,F.conv2d(h,k0[4].weight,k0[4].bias,padding=1),alpha=.25))
    z = torch.flatten(conv(6,h,2),1)
    return F.linear(F.relu(F.linear(z,k0[9].weight,k0[9].bias)),k0[11].weight,k0[11].bias)


def geometry(method):
    layers = [(9,32,1,1),(32,32,2,1)]
    layers += [(32,32,1,2)] if method=="K0" else [(32,32,1,1)]*4
    layers.append((32,64,2,1))
    counts = np.eye(20,dtype=np.int64)
    params = mac = 0
    jump = rf = 1
    shapes = []
    for i,(a,b,stride,d) in enumerate(layers):
        size = len(counts)//stride
        edges = np.zeros((size,len(counts)),np.int64)
        for k in range(size):
            for j in (-1,0,1):
                t = k*stride+j*d
                if 0<=t<len(counts):
                    edges[k,t] = 1
        counts = edges@counts
        rf += 2*d*jump
        jump *= stride
        if method!="K1" or i not in (3,4,5):
            params += b*(a*9+1)
        mac += a*b*9*size**2
        shapes.append(f"{b}x{size}x{size}")
    support = (counts!=0).sum(1)
    fields = np.outer(support,support)
    params += 1601*128+129*3
    assert params==PARAMS[method]
    return dict(method=method,parameters=params,macs=mac+1600*128+128*3,rf=rf,
                input_cells=float(fields.mean()),fields=fields.tolist(),shapes=shapes)


def check_initial(seed,x):
    """Separate autograd graphs for the tied, untied and functional reference paths."""
    k0,k1,k2 = [network(m,seed).to(x.device) for m in PARAMS]
    torch.testing.assert_close(list(k0.parameters()),list(k1.parameters()),rtol=0,atol=0)
    assert len({v.data_ptr() for block in k2.blocks for v in block.parameters()})==8
    torch.testing.assert_close(list(k1.front.parameters()),list(k2.front.parameters()),rtol=0,atol=0)
    torch.testing.assert_close(list(k1.back.parameters()),list(k2.back.parameters()),rtol=0,atol=0)
    for block in k2.blocks:
        torch.testing.assert_close(block.state_dict(),k1.blocks[0].state_dict(),rtol=0,atol=0)
    tensors,outs = [],[]
    for m in (k0,k1,k2):
        xx = x.detach().clone().requires_grad_()
        y = reference(m,xx) if m is k0 else m(xx)
        y.square().sum().backward()
        outs.append(y.detach())
        tensors.append([xx.grad]+[v.grad for v in m.parameters()])
    torch.testing.assert_close(outs[1],outs[2],rtol=0,atol=0)
    torch.testing.assert_close(outs[0],outs[1],rtol=1e-5,atol=1e-6)
    g0,g1,g2 = tensors
    untied = g2[:5]+[sum(g2[i:i+8:2]) for i in (5,6)]+g2[13:]
    errors = []
    for values in (g0,untied):
        torch.testing.assert_close(values,g1,rtol=2e-4,atol=1e-6)
        errors.append(max(float((v-w).abs().max()) for v,w in zip(values,g1,strict=True)))
    assert all(v.isfinite().all() and v.abs().max()>0 for v in g1+g2)
    return dict(ref_error=float((outs[0]-outs[1]).abs().max()),ref_grad=errors[0],sum_grad=errors[1],
                shared_grad=float(g1[5].norm()),individual_grad=[float(g2[i].norm()) for i in range(5,13,2)])
