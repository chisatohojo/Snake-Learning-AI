"""Read-only historical artifact and seed checks for the Phase 12.3 driver."""
from hashlib import sha256
from pathlib import Path
import re

from .phase123_data import ROOT,PUBLIC,NEW,PROBE
from .phase113 import save,read,guarded


def assets():
    for folder in [*ROOT.parent.glob("phase*"),*PUBLIC.parent.glob("phase*-results")]:
        if folder in (ROOT,PUBLIC):
            continue
        for f in folder.rglob("*"):
            if f.is_file():
                yield f


def protect(p,pool):
    target = ROOT/"protected.json"
    verify = target.exists()
    p.stage("test",detail="既存資産のSHA-256照合" if verify else "既存資産の保全記録",evaluated=0)
    result = {}
    for i,f in enumerate(assets(),1):
        s = f.stat()
        h = sha256()
        with f.open("rb") as fp:
            while block:=fp.read(1024*1024):
                h.update(block)
        result[str(f)] = [s.st_size,s.st_mtime_ns,h.hexdigest()]
        if not i%100:
            guarded(p,0)
            p.update(evaluated=i)
    if verify:
        assert result==read(target)
    else:
        save(target,result,lock=True)
    p.update(evaluated=len(result))


def seed_check(p,pool):
    """Preflight on the base checkout, before generating results."""
    p.stage("test",detail="過去のseed使用履歴を照合")
    sought = set(NEW)|set(PROBE)
    found = []
    n = 0
    for folder in ("outputs","docs","src","tests","configs"):
        for path in Path(folder).rglob("*"):
            if (ROOT in path.parents or PUBLIC in path.parents or "phase123" in path.name
                    or path.name=="PHASE12_3_REPORT.md"
                    or path.suffix.lower() not in (".py",".md",".json",".csv",".jsonl",".toml",".yaml")):
                continue
            n += 1
            with path.open("rb") as fp:
                for line in fp:
                    if b"27" in line and any(int(token) in sought for token in re.findall(rb"(?<!\d)27\d{5}(?!\d)",line)):
                        found.append([str(path),line.decode("utf8",errors="replace")[:128]])
    assert all(line.strip().startswith('"transition":') for _,line in found),found
    if not (ROOT/"seed_check.json").exists():
        save(ROOT/"seed_check.json",dict(files=n,hits=found),lock=True)
