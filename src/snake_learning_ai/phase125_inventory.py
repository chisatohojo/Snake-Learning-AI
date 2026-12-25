"""Two read-only workers, one progress producer for Phase 12.5."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re
from .phase113 import read,save,guarded,Progress

ROOT = Path("outputs/phase12_5")
PUBLIC = Path("docs/phase12_5-results")
NEW = range(2912500,2912600)


def check(f,*,history=True):
    digest = sha256()
    hits = set()
    stat = f.stat()
    scan = f.suffix.lower() in (".csv",".json",".jsonl",".toml",".txt",".md",".yaml",".py",".html")
    with f.open("rb") as source:
        carry = b""
        while block:=source.read(2**20):
            digest.update(block)
            if scan:
                data = carry+block+(b" " if source.tell()==stat.st_size else b"")
                if b"29125" in data:
                    # Transition counts can coincide with environment IDs.
                    # Only ignore the actual field, never whitelist the ID.
                    excerpt = re.sub(rb'"transition":\s*29125\d\d,',b"",data)
                    # Only inspect complete tokens. A boundary inside a step
                    # counter must not turn the fragment into an apparent seed.
                    hits.update(map(int,re.findall(rb"(?<![\d.])29125\d{2}(?=[^\d.])",excerpt)))
                if history:
                    hits.update(map(int,re.findall(rb"(?-u:\b[4-7][0-9]{5}\b)",data)))
                carry = data[-64:]
    return [stat.st_size,stat.st_mtime_ns,digest.hexdigest()],hits


def verify_assets(saved,data,p):
    # Progress.activate atomically republishes the same pointer on every resume.
    pointer = Path("outputs/current.json")
    key = str(pointer)
    assert read(pointer)==dict(output=str(ROOT.resolve()),run_id=p.state["run_id"])
    assert saved[key][::2]==data[key][::2],key
    assert data.keys()==saved.keys()
    changed = [k for k in saved if k!=key and saved[k]!=data[k]]
    assert not changed,changed[:10]


def inventory(p):
    target = ROOT/"protected.json"
    verify = target.exists()
    p.stage("test" if verify else "aggregation",detail="保全記録・seed履歴の照合",evaluated=0)
    if verify:
        saved = read(target)
        files = list(map(Path,saved))
    else:
        files = sorted(f for folder in ("src","tests","configs","outputs","docs") for f in Path(folder).rglob("*")
                       if f.is_file() and not any(v in f.parents for v in (ROOT,PUBLIC))
                       and "phase125" not in f.name and "__pycache__" not in f.parts and f.suffix!=".pyc"
                       and f.name not in ("viewer.html","ROADMAP.md","PHASE12_5_REPORT.md"))
        files.extend(f for d in ("docs","outputs") for f in Path(d).rglob("viewer.html")
                     if ROOT not in f.parents and PUBLIC not in f.parents)
    start = perf_counter()
    found,data = set(),{}
    p.update(total_evaluations=len(files))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(f,(attrs,hits)) in enumerate(zip(files,pool.map(partial(check,history=not verify),files)),1):
            found.update(hits)
            data[str(f)] = attrs
            if i%250==0 or i==len(files):
                guarded(p,0)
                rate = i/(perf_counter()-start)
                p.update(evaluated=i,detail=f"保全とseed履歴 {i:,}/{len(files):,}件",speed=rate,remaining_s=(len(files)-i)/rate)
    if verify:
        verify_assets(saved,data,p)
        assert not found.intersection(NEW)
        if (ROOT/"excluded.json").exists():
            used = read(ROOT/"excluded.json")
            allocated = read(ROOT/"partition.json")
            for k in ("train","diagnostic","pilot"):
                assert set(allocated[k]).isdisjoint(used)
    else:
        save(target,data,lock=True)
        allocate(found,files)
    print(len(files),len(found),flush=True)


def allocate(found,files):
    import numpy as np
    for s in [1729,2718,3141,5772,7919,104729,130363,155921,196613,262147,90101]:
        gen = np.random.default_rng(np.random.SeedSequence(s).spawn(3)[0])
        found.update(gen.integers(1000000,size=100000).tolist())
    free = sorted(set(range(400000,800000))-found)
    print(len(free),sorted(set(NEW)&found),flush=True)
    assert len(free)>=16064 and not found.intersection(NEW)
    if (PUBLIC/"partition.json").exists():
        manifest = read(PUBLIC/"partition.json")
        assert manifest["new"]==list(NEW)
        assert set(free).issuperset(manifest["train"]+manifest["diagnostic"]+manifest["pilot"])
        save(ROOT/"partition.json",manifest,lock=True)
        return
    ids = np.random.default_rng(125).choice(free,16064,replace=False).tolist()
    save(ROOT/"partition.json",dict(files=len(files),available=len(free),new=list(NEW),
         train=ids[:15360],diagnostic=ids[15360:16000],pilot=ids[16000:]),lock=True)


if __name__=="__main__":
    with Progress(ROOT,"12.5",resume=(ROOT/"status.json").exists()) as p:
        inventory(p)
