"""Three CNNs with identical initialization and differing spatial support at conv3."""
from copy import deepcopy
from math import ceil
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import phase120 as bc
from .cnn import ParityConv2d

DILATIONS = dict(N0=2,N1=3,N2=4)


class ResidueConv(nn.Conv2d):
    """Equivalent 3x3 convolution on d*d zero-padded residual grids, stride one."""
    def forward(self,x):
        d = self.dilation[0]
        n,c,h,w = x.shape
        hh,ww = ceil(h/d),ceil(w/d)
        z = x.permute(0,2,3,1)
        z = F.pad(z,(0,0,0,ww*d-w,0,hh*d-h))
        z = z.reshape(n,hh,d,ww,d,c).permute(0,2,4,1,3,5).reshape(n*d*d,hh,ww,c)
        z = F.conv2d(z.permute(0,3,1,2),self.weight,self.bias,padding=1)
        z = z.permute(0,2,3,1).reshape(n,d,d,hh,ww,self.out_channels)
        z = z.permute(0,3,1,4,2,5).reshape(n,hh*d,ww*d,self.out_channels)
        return z[:,:h,:w].contiguous().permute(0,3,1,2)


def network(method,seed,implementation="native"):
    d = DILATIONS[method]
    cfg = deepcopy(bc.config_for("C"))
    layers = cfg["architecture"]["convolutions"]
    layers[0][0] = 9
    layers[2] = [32,32,3,1,d,d]
    cfg["parity"] = implementation=="parity"
    if implementation=="parity" and d!=2:
        raise ValueError("Parity applies to N0 only")
    if implementation not in ("native","parity","residue"):
        raise ValueError(implementation)
    torch.manual_seed(seed)
    net = bc.cnn_network(cfg)
    if implementation=="residue":
        layer = net[4]
        with torch.random.fork_rng(devices=[]):
            conv = ResidueConv(32,32,3,padding=d,dilation=d)
        conv.load_state_dict(layer.state_dict())
        net[4] = conv.to(memory_format=torch.channels_last)
    assert isinstance(net[4],ParityConv2d)==(implementation=="parity")
    assert sum(p.numel() for p in net.parameters())==244931
    return net


def support(method):
    """Counts on independent paths along one axis. Clip at every layer."""
    matrices = []
    counts = np.eye(20,dtype=np.int64)
    layers = []
    jump = rf = 1
    d = DILATIONS[method]
    for i,(src,dst,stride,dilation) in enumerate(((9,32,1,1),(32,32,2,1),(32,32,1,d),(32,64,2,1)),1):
        side = ceil(len(counts)/stride)
        edges = np.zeros((side,len(counts)),dtype=np.int64)
        for out in range(side):
            for k in (-1,0,1):
                at = out*stride+k*dilation
                if 0<=at<len(counts):
                    edges[out,at] = 1
        counts = edges @ counts
        matrices.append(counts.copy())
        rf += 2*dilation*jump
        jump *= stride
        layers.append(dict(method=method,layer=i,channels=dst,side=side,rf=rf,
                          mean_cells=float((counts>0).sum(1).mean()**2),
                          parameters=(src*9+1)*dst,macs=side**2*9*src*dst))
    for i,(src,dst) in enumerate(((1600,128),(128,3)),5):
        layers.append(dict(method=method,layer=i,channels=dst,side=1,rf=None,
                           mean_cells=400.,parameters=(src+1)*dst,macs=src*dst))
    fields = []
    for y in range(5):
        for x in range(5):
            paths = np.outer(counts[y],counts[x])
            yy,xx = np.nonzero(paths)
            x0,y0 = max(0,4*x-rf//2),max(0,4*y-rf//2)
            x1,y1 = min(19,4*x+rf//2),min(19,4*y+rf//2)
            cells = len(xx)
            fields.append(dict(method=method,x=x,y=y,cells=cells,x0=int(xx.min()),x1=int(xx.max()),
                     y0=int(yy.min()),y1=int(yy.max()),missing=(x1-x0+1)*(y1-y0+1)-cells,
                     holes=(int(xx.max()-xx.min())+1)*(int(yy.max()-yy.min())+1)-cells,
                     gaps=[j*20+i for j in range(y0,y1+1) for i in range(x0,x1+1) if not paths[j,i]],
                     min_paths=int(paths[yy,xx].min()),max_paths=int(paths.max()),
                     path_cv=float(paths[yy,xx].std()/paths[yy,xx].mean())))
    return layers,fields,matrices
