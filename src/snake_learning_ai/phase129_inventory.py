"""Two read-only workers, one progress producer for Phase 12.9."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re
from .phase113 import read,save,Progress
from .phase129 import guarded

ROOT = Path("outputs/phase12_9")
PUBLIC = Path("docs/phase12_9-results")
NEW = range(8129000,8129100)


def check(f):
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
                if b"81290" in data:
                    excerpt = re.sub(rb'[0-9a-fA-F]{32,}',b' ',data)
                    # Only inspect complete tokens. A boundary inside a step
                    # counter must not turn the fragment into an apparent seed.
                    hits.update(map(int,re.findall(rb"(?<![\d.])81290\d{2}(?=[^\d.])",excerpt)))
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
    verify = (ROOT/'preflight.json').exists()
    p.stage("test" if verify else "aggregation",detail="保全記録・seed履歴の照合",evaluated=0)
    if target.exists():
        saved = read(target)
        files = list(map(Path,saved))
    else:
        files = sorted(f for folder in ("src","tests","configs","examples","outputs","docs") for f in Path(folder).rglob("*")
                       if f.is_file() and not any(v in f.parents for v in (ROOT,PUBLIC))
                       and "phase129" not in f.name and "__pycache__" not in f.parts and f.suffix!=".pyc"
                       and f.name not in ("viewer.html","ROADMAP.md","PHASE12_9_REPORT.md"))
        files.extend(f for d in ("docs","outputs") for f in Path(d).rglob("viewer.html")
                     if ROOT not in f.parents and PUBLIC not in f.parents)
    start = perf_counter()
    found,data = set(),{}
    p.update(total_evaluations=len(files))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(f,(attrs,hits)) in enumerate(zip(files,pool.map(check,files)),1):
            found.update(hits)
            data[str(f)] = attrs
            if i%250==0 or i==len(files):
                guarded(p,0)
                rate = i/(perf_counter()-start)
                p.update(evaluated=i,detail=f"保全とseed履歴 {i:,}/{len(files):,}件",speed=rate,remaining_s=(len(files)-i)/rate)
    if target.exists():
        verify_assets(saved,data,p)
        assert not found.intersection(NEW)
    else:
        save(target,data,lock=True)
    assert not found,sorted(found)
    save(ROOT/("postflight.json" if verify else "preflight.json"),
         dict(files=len(data),bytes=sum(a[0] for a in data.values()),new=list(NEW),matches=sorted(found)))
    print(len(files),len(found),flush=True)


if __name__=="__main__":
    with Progress(ROOT,"12.9",resume=(ROOT/"status.json").exists()) as p:
        inventory(p)
