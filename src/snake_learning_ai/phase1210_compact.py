"""One episode at a time. Preserve every sampled id and the legacy decode kernel."""
import gc
import hashlib
import os
import numpy as np
import torch

from .phase120_data import path
from .phase1210_mix import ROOT,TRAIN,OFFSET,bc,guarded
from .phase123_data import PUBLIC
from .phase113 import read


def memory(mark):
    from .phase1210 import headroom
    import psutil,time
    rss = psutil.Process().memory_info()
    with (ROOT/"profile.csv").open("a") as f:
        f.write(f"{os.getpid()},{time.time():.2f},{mark},{headroom():.1f},{rss.private/2**20:.1f},"
                f"{rss.rss/2**20:.1f},{torch.cuda.memory_reserved()/2**20:.1f}\n")


def originals(p):
    """Cache only the int64 spatial signatures on disk. Verify the input stream."""
    h = hashlib.sha256()
    n,head = 0,400
    for j,seed in enumerate(bc.TRAIN):
        if not j%16:
            guarded(p)
        with np.load(path(seed)) as f:
            a = f["rows"]
        h.update(a.tobytes())
        yield a,n,head
        n += len(a)
        head += 2+len(a)
    assert n==TRAIN and h.hexdigest()==read(PUBLIC/"duplicates.json")[0]["original_sha"]


def keys(p):
    key = ROOT/"spatial.npy"
    tmp = key.with_suffix(".tmp.npy")
    m = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.int64,shape=(TRAIN,))
    for a,n,_ in originals(p):
        m[n:n+len(a)] = a["key"]
    del m
    os.replace(tmp,key)
    return np.load(key,mmap_mode="r")


def corpus(p):
    """No sample points to the offline index gap. Omit those coordinate arrays."""
    guarded(p,256)
    memory("before_data")
    x = object.__new__(bc.Boards)
    x.device = "cuda"
    x.index = torch.arange(400,device=x.device)
    x.directions = torch.eye(4,device=x.device)
    x.levels = torch.from_numpy(np.arange(401,dtype=np.float32)/400).to(x.device)
    x.heads = torch.empty(400+TRAIN+2*len(bc.TRAIN),device=x.device,dtype=torch.int16)
    x.heads[:400].zero_()
    x.meta = torch.zeros((OFFSET,6),device=x.device,dtype=torch.int32)
    for a,n,start in originals(p):
        h = np.empty(len(a)+2,np.int16)
        h[:2] = 208,209
        h[2:] = a["head"]
        x.heads[start:start+len(h)].copy_(torch.from_numpy(h))
        meta = np.column_stack([np.arange(start+2,start+len(h),dtype=np.int32)]+
                               [a[k] for k in ("length","food","face","hunger","act")])
        x.meta[n:n+len(a)].copy_(torch.from_numpy(meta))
    x.n = OFFSET
    gc.collect()
    memory("corpus")
    return x,OFFSET-TRAIN
