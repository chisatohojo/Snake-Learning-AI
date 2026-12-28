"""Independent old-policy trajectories. Select strata before reading any Z predictions."""
from collections import defaultdict
import numpy as np
from .phase121_label import replay,masks,FIELDS
from .phase132_data import MAPS,STAGING,SEEDS,OLD,ROOT,read,save,table
from .phase132 import guarded

PRIOR=("K2","D2","B2","L1","U2")
PANEL=MAPS.parent/"heldout"
STRATA=("forward_loss","length70","wall","left_right")


def wall(head):
    return head%20 in (0,19) or head//20 in (0,19)


def gamefile(letter,split):
    return OLD/"games"/f"X0-{letter}-{split}-M0.json"


def identity(body,d,f,h):
    return np.asarray(body,dtype="i2").tobytes(),d,f,h


def exclude_training(keys,p):
    # Remove identical 9-channel inputs, even across different food seeds.
    ids=np.unique([(int(np.frombuffer(b,"i2")[-1])*401+len(b)//2)*400+f for b,d,f,h in keys])
    for source in ("","fixed",*SEEDS):
        root,prefix=(MAPS,source+"-") if source else (STAGING,"")
        meta,heads=[np.load(root/(prefix+k+".npy"),mmap_mode="r") for k in ("meta","head")]
        for i in range(0,len(meta),65536):
            guarded(p)
            m=meta[i:i+65536]
            index=(heads[m[:,0]-m[:,1]+1].astype("i4")*401+m[:,1])*400+m[:,2]
            for j in np.flatnonzero(np.isin(index,ids,kind="sort")):
                end,n,f,d,h,_=map(int,m[j])
                keys.discard((heads[end-n+1:end+1][::-1].tobytes(),d,f,h))
        p.update(detail=f"訓練との完全一致を除外 {source or 'B2'}")


def groups(legal,paths,head,length):
    if not paths or paths==legal:
        return ()
    tests=(legal&1 and not paths&1,70<=length<80,wall(head),legal==6)
    return tuple(k for k,yes in zip(STRATA,tests) if yes)


def panel(p):
    p.stage("aggregation",detail="X0 旧新規群の未学習盤面と反実仮想層",evaluated=0,total_evaluations=1000)
    sites=defaultdict(list)
    raw=[]
    rng=np.random.default_rng(132801)
    games=0
    for letter in SEEDS:
        for split in ("newA","newB"):
            for row in read(gamefile(letter,split))["rows"]:
                options=defaultdict(list)
                offset=int(rng.integers(25))
                for i,b,d,f,h,free,a in replay(row):
                    legal,tails=masks(b,d,f,free)
                    if i%25==offset:
                        raw.append((identity(b,d,f,h),row["seed"],i,a,legal,tails))
                    for group in groups(legal,tails,b[0],len(b)):
                        options[group].append((i,b,d,f,h,legal,tails))
                for tag,opts in options.items():
                    i,b,d,f,h,legal,tails=opts[int(rng.integers(len(opts)))]
                    sites[tag].append((identity(b,d,f,h),letter,split,row["seed"],i,legal,tails))
                games+=1
                if games%20==0:
                    guarded(p)
                    p.update(evaluated=games)
    available={x[0] for x in raw}
    available.update(r[0] for g in sites.values() for r in g)
    exclude_training(available,p)
    for k in PRIOR:
        with np.load(PANEL/(k+".npz")) as data:
            coords=data["b"]
            end=0
            for y in data["y"]:
                start=end
                end+=int(y["length"])
                available.discard((coords[start:end][::-1].astype("i2").tobytes(),
                                   int(y["face"]),int(y["food"]),int(y["hunger"])))
    cleaned=[r for r in raw if r[0] in available]
    y=np.zeros(len(cleaned),dtype=FIELDS)
    coords=[]
    meta=[]
    for v,((data,d,f,h),s,i,a,legal,tails) in zip(y,cleaned,strict=True):
        body=np.frombuffer(data,"i2")
        coords.extend(body[::-1])
        meta.append([int(wall(int(body[0])))])
        v["length"],v["face"],v["food"],v["hunger"]=len(body),d,f,h
        v["act"],v["legal"],v["tails"],v["seed"],v["step"]=a,legal,tails,s,i+1
    tmp=ROOT/"new.tmp.npz"
    np.savez(tmp,y=y,b=np.asarray(coords,dtype="u2"),meta=np.asarray(meta),mask=np.ones(len(y),bool))
    tmp.replace(ROOT/"new.npz")
    info=[dict(group="new",initial=len(raw),kept=len(cleaned))]
    picked=[]
    used=set()
    for tag in STRATA:
        g=sites[tag]
        seen=set()
        for ix in rng.permutation(len(g)):
            key,l,split,s,i,legal,tails=g[ix]
            if key in used or key not in available or s in seen:
                continue
            data,d,f,h=key
            b=np.frombuffer(data,"i2").tolist()
            picked.append(dict(context=tag,letter=l,split=split,seed=s,at=i,legal=legal,tails=tails,
                               body=b,face=d,food=f,length=len(b),hunger=h))
            seen.add(s)
            used.add(key)
            if len(seen)==80:
                break
        assert seen
        info.append(dict(group=tag,initial=len(g),kept=len(seen)))
    print(info,flush=True)
    table("panels",info)
    save(ROOT/"cases.json",picked,lock=True)
