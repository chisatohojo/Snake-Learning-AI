"""Food-independent lookahead labels shared across all four training arms."""
from collections import deque
from time import perf_counter, sleep
import csv
import numpy as np
from .phase130_tasks import SEEDS, TRAIN, STAGING, MAPS, sha, read
from .phase130 import headroom
from .phase113_search import NEXT, TURNS, spaces, moves, spatial
from .phase131_inventory import ROOT, PUBLIC, NEW, save, Progress

OFFSET = TRAIN + 547176
TRIALS = [f"Y{k}-{letter}" for letter in SEEDS for k in range(4)]
ALL = ("X0","Y0","Y1","Y2","Y3")
PILOT = 131901


def table(key, rows):
    rows = list(rows)
    save(PUBLIC/(key+".json"), rows)
    out = PUBLIC/(key+".csv")
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)


def rows(key):
    return read(PUBLIC/(key+".json"))


def reference(b,d,f):
    """Independent ordered move + queue traversal, no random food draw."""
    result = 0
    for a,turn in enumerate(TURNS):
        x = NEXT[b[0]][(d+turn)%4]
        if x < 0 or x in (b if x==f else b[:-1]):
            continue
        result |= 1<<a
        after = (x,)+(b if x==f else b[:-1])
        seen = set(after[:-1])
        q = deque([x])
        while q:
            z = q.popleft()
            if z == after[-1]:
                result |= 8<<a
                break
            for y in NEXT[z]:
                if y >= 0 and y not in seen:
                    seen.add(y)
                    q.append(y)
    return result


def encode(b,d,f):
    # A win is safe. As in M2 the static bit describes connectivity only,
    # even for a final growth. There is no penalty or reward override.
    v = 0
    for a,x,_,left,eat in moves(b,d,spaces(b),f):
        v |= 1<<a
        if spatial(x,b[-1 if eat else -2],left,x)[1]:
            v |= 8<<a
    return v


def pre():
    data=[]
    for l in SEEDS:
        def game(m):
            return read(MAPS.parent/"games"/f"X0-{l}-17-fixed-{m}.json")["rows"]
        for a,b in zip(game("M0"),game("M1"),strict=True):
            assert a["seed"]==b["seed"]
            data.append(dict(letter=l,seed=a["seed"],length=a["length"],M0=a["food_eaten"],
                M1=b["food_eaten"],delta=b["food_eaten"]-a["food_eaten"]))
    assert len({(x["letter"],x["seed"]) for x in data})==500
    result=[]
    for low,high in ((3,50),(50,70),(70,80),(80,401)):
        group=[r for r in data if low<=r["length"]<high]
        result.append(dict(min_length=low,n=len(group),contribution=sum(x["delta"] for x in group)/500))
    table("attribution",result)
    print(result,flush=True)
    return data


def labels(p):
    pre()
    p.stage("aggregation",detail="全候補の教師ラベル生成",evaluated=0,total_trials=20,
            total_transitions=62914560,unit="標本")
    t=perf_counter()
    start=0
    maps=read(MAPS.parent/"maps.json")
    progress=[]
    total=TRAIN+sum(len(np.load(MAPS/f"{l}-meta.npy",mmap_mode="r")) for l in SEEDS)
    p.update(total_evaluations=total)
    for key in ("base",*SEEDS):
        root,prefix=(STAGING,"") if key=="base" else (MAPS,key+"-")
        paths=[root/(prefix+v+".npy") for v in ("meta","head")]
        if prefix:
            assert all(sha(f)==maps[f.name] for f in paths)
        m,h=[np.load(f,mmap_mode="r") for f in paths]
        dest=ROOT/"labels"/(key+".npy")
        dest.parent.mkdir(exist_ok=True)
        temp=dest.with_suffix(".part.npy")
        checked=0
        if not dest.exists():
            arr=np.lib.format.open_memmap(temp,mode="w+",dtype="u1",shape=(len(m),))
            for j in range(0,len(m),32768):
                while headroom()<4360:
                    arr.flush()
                    p.wait("ラベル生成のメモリ回復待ち","4360MiB以上")
                    sleep(6)
                    p.stage("aggregation",detail="ラベル生成")
                piece=dest.parent/f"{key}-{j}.bin"
                if piece.exists():
                    x=np.fromfile(piece,dtype="u1")
                    assert len(x)==min(32768,len(m)-j)
                    arr[j:j+len(x)]=x
                else:
                    for i,(end,n,f,d,_,a) in enumerate(m[j:j+32768].tolist(),j):
                        b=tuple(h[end-n+1:end+1].tolist()[::-1])
                        v=encode(b,d,f)
                        if i%2048==0:
                            assert reference(b,d,f)==v
                        arr[i]=v
                    tmp=piece.with_suffix(".tmp")
                    arr[j:j+32768].tofile(tmp)
                    tmp.replace(piece)
                n=start+min(j+32768,len(m))
                rate=n/(perf_counter()-t)
                p.update(evaluated=n,detail=f"教師ラベル {key} {n:,}/{total:,}",speed=rate,remaining_s=(total-n)/rate)
            del arr
            temp.replace(dest)
        a=np.load(dest,mmap_mode="r")
        assert len(a)==len(m) and (a<64).all() and not ((a>>3)&~a).any()
        checked=(len(m)+2047)//2048
        progress.append(dict(key=key,count=len(m),reference=checked,labels=sha(dest),meta=sha(paths[0]),
                             bodies=sha(paths[1]),bytes=dest.stat().st_size))
        start+=len(m)
    table("labels",progress)
    assert start==total
    print(total,perf_counter()-t,flush=True)


if __name__=="__main__":
    with Progress(ROOT,"13.1",resume=True) as p:
        labels(p)
