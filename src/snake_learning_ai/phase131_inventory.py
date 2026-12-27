"""One read-only worker, one progress producer for Phase 13.1."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re
import time
from .phase130 import headroom
from .phase113 import read,Progress
from .progress import atomic_json


def save(path,data,lock=False):
    if lock and path.exists():
        assert read(path)==data
        return
    atomic_json(path,data)


def guarded(p):
    while headroom()<4340:
        p.wait("保全検査のメモリ待ち","4340MiB回復")
        time.sleep(6)
        p.stage("aggregation",detail="保全確認")

ROOT = Path("outputs/phase13_1")
PUBLIC = Path("docs/phase13_1-results")
NEW = range(8241000,8241200)


def check(f, *, scan_seeds=True):
    digest = sha256()
    hits = set()
    stat = f.stat()
    scan = scan_seeds and f.suffix.lower() in (".csv",".json",".jsonl",".toml",".txt",".md",".yaml",".py",".html")
    with f.open("rb") as source:
        carry = b""
        while block:=source.read(2**20):
            digest.update(block)
            if scan:
                data = carry+block+(b" " if source.tell()==stat.st_size else b"")
                if b"8241" in data and re.search(rb'8241[01]\d{2}',data):
                    excerpt = re.sub(rb'[0-9a-fA-F]{32,}',b' ',data)
                    # Only inspect complete tokens. A boundary inside a step
                    # counter must not turn the fragment into an apparent seed.
                    hits.update(map(int,re.findall(rb"(?<![\d.])8241[01]\d{2}(?=[^\d.])",excerpt)))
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
                       and "phase131" not in f.name and "__pycache__" not in f.parts and f.suffix!=".pyc"
                       and f.name not in ("viewer.html","ROADMAP.md","PHASE13_1_REPORT.md"))
        files.extend(f for d in ("docs","outputs") for f in Path(d).rglob("viewer.html")
                     if ROOT not in f.parents and PUBLIC not in f.parents)
    start = perf_counter()
    found,data = set(),{}
    p.update(total_evaluations=len(files))
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j in range(0,len(files),500):
            chunk = files[j:j+500]
            cache = ROOT/("audit_after" if verify else "audit_before")/f"{j}.json"
            block = read(cache) if cache.exists() else {}
            required = []
            for f in chunk:
                stat = f.stat()
                if str(f) not in block or block[str(f)][0][:2]!=[stat.st_size,stat.st_mtime_ns]:
                    required.append(f)
            # An unchanged SHA-256 proves the initial seed scan still applies.
            # A changed digest fails verify_assets even when the size matches.
            for f,(attrs,hits) in zip(required,pool.map(lambda path:check(path,scan_seeds=not verify),required)):
                block[str(f)] = [attrs,sorted(hits)]
            if required:
                save(cache,block)
            for f in chunk:
                data[str(f)],hits = block[str(f)]
                found.update(hits)
            guarded(p)
            i = j+len(chunk)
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
    with Progress(ROOT,"13.1",resume=(ROOT/"status.json").exists()) as p:
        inventory(p)
