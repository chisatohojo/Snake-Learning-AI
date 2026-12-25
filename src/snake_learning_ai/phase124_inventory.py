"""Two read-only workers, one progress producer for Phase 12.4."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re
from .phase113 import read,save,guarded,Progress

ROOT = Path("outputs/phase12_4")
PUBLIC = Path("docs/phase12_4-results")
NEW = range(2812400,2812500)
PROBE = range(2822400,2822410)


def check(f,*,history=True):
    digest = sha256()
    hits = []
    stat = f.stat()
    scan = history and f.suffix.lower() in (".csv",".json",".jsonl",".toml",".txt",".md",".yaml",".py",".html")
    with f.open("rb") as source:
        carry = b""
        while block:=source.read(2**20):
            digest.update(block)
            if scan:
                data = carry+block
                for match in re.finditer(rb"(?<!\d)28[12]24\d\d(?!\d)",data):
                    if int(match.group()) in NEW or int(match.group()) in PROBE:
                        hits.append([str(f),data[max(0,match.start()-45):match.end()+20].decode("utf8","replace")])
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
                       and "phase124" not in f.name and "__pycache__" not in f.parts and f.suffix!=".pyc"
                       and f.name not in ("viewer.html","ROADMAP.md","PHASE12_4_REPORT.md"))
        files.extend(f for d in ("docs","outputs") for f in Path(d).rglob("viewer.html")
                     if ROOT not in f.parents and PUBLIC not in f.parents)
    start = perf_counter()
    found,data = [],{}
    p.update(total_evaluations=len(files))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(f,(attrs,hits)) in enumerate(zip(files,pool.map(partial(check,history=not verify),files)),1):
            found.extend(hits)
            data[str(f)] = attrs
            if i%250==0 or i==len(files):
                guarded(p,0)
                rate = i/(perf_counter()-start)
                p.update(evaluated=i,detail=f"保全とseed履歴 {i:,}/{len(files):,}件",speed=rate,remaining_s=(len(files)-i)/rate)
    if verify:
        verify_assets(saved,data,p)
    else:
        save(target,data,lock=True)
        save(ROOT/"seed_check.json",dict(files=len(files),hits=found),lock=True)
    print(len(files),len(found),found[:5],flush=True)


if __name__=="__main__":
    with Progress(ROOT,"12.4",resume=(ROOT/"status.json").exists()) as p:
        inventory(p)
