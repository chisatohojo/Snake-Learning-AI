"""Phase 13.1. The lightweight parent owns the CUDA checkpoint handoff."""
import hashlib
import mmap
import msvcrt
import os
import struct
import subprocess
import sys
import time
from .phase130 import headroom, lazy_import, release_if_low, Monitor, Pause, BUFFER
from .phase131_data import ROOT, TRIALS, Progress, read

ALARM = ROOT/"memory.low"


def guarded(p):
    if ALARM.exists() or headroom()<4340:
        p.wait("コミット減少・保存点を保持","ワーカー解放後に再計測")
        raise Pause


def wait(p,job,need):
    if headroom()>=need:
        return
    p.wait(job+" メモリ回復待ち",f"残量{need}MiB以上を連続3回")
    good=0
    while good<3:
        free=headroom()
        good=good+1 if free>=need else 0
        p.update(commit_free_mib=free)
        if good<3:
            time.sleep(6)


def requirement(job):
    kind=job.split(".")[0]
    if kind in ("charts","scores","viewer"):
        return 4710
    if kind in ("summary","clips"):
        # CPU-only replay and aggregation. Summary peaked at 727 MiB.
        return 5440
    if kind in ("study","verify","evaluate","recheck","probe","contrast"):
        spec=read(ROOT/"design.json")
        return 4096+spec["private_mib"]+256
    # X0 developer inference peaked at a 1,625 MiB drop. No optimizer or gradients.
    return 4096+{"register":1024,"pilot":2540,"rescue":1920,"tests":2150}[kind]


def checkpoint(dest,state):
    from .phase130 import stash,HandOff,ROOT as old
    # Reuse the in-memory serializer with a relative destination. No old path is opened.
    try:
        stash(old/dest.relative_to(ROOT),state)
    except HandOff:
        raise


def extract(transfer):
    n,d=struct.unpack("<II",transfer[:8])
    assert n>0 and d>0 and 40+n+d<BUFFER
    path=ROOT/transfer[40:40+d].decode()
    assert ROOT.resolve() in path.resolve().parents and path.suffix==".pt"
    data=transfer[40+d:40+d+n]
    assert hashlib.sha256(data).digest()==transfer[8:40]
    return path,data


def commit(transfer):
    path,data=extract(transfer)
    with Progress(ROOT,"13.1",resume=True) as p:
        wait(p,"保存",4864)
        p.stage("saving",detail=str(path))
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".buffer")
        tmp.write_bytes(data)
        assert tmp.read_bytes()==data
        for _ in range(15):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                time.sleep(.2)
        else:
            raise PermissionError(path)
        assert path.read_bytes()==data
        p.update(checkpoint=str(path))
    return 0 if path.stem=="end" else 74


def anticipate():
    """A concurrent interpreter can acquire 1 GiB between two CUDA samples.

    Observe only PID and image name. Release this worker early on new demand.
    Do not signal, suspend, or change any other process.
    """
    import psutil
    def interpreters():
        return {p.pid for p in psutil.process_iter(["name"]) if p.info["name"]=="python.exe"}
    known=interpreters()
    proc=psutil.Process()
    last=headroom()+proc.memory_info().private/2**20
    while True:
        time.sleep(.10)
        now=headroom()
        current=interpreters()
        if current-known and now<5500:
            ALARM.touch()
            if now<5150:
                os._exit(75)
        # The separate absolute alarm includes our allocations. Only sudden
        # *external* increases require a second, predictive warning.
        outside=now+proc.memory_info().private/2**20
        if now<4700 and last-outside>128:
            ALARM.touch()
        last,known=outside,current


def worker(job):
    from threading import Thread
    from .phase130 import HandOff
    from importlib import import_module
    Thread(target=release_if_low,args=(4352,),daemon=True).start()
    if job!="tests":
        Thread(target=anticipate,daemon=True).start()
    kind,*args=job.split(".")
    with Monitor(ROOT,"13.1",resume=True) as p:
        try:
            if kind=="scores":
                from .phase131_probe import scores
                scores(p)
            elif kind in ("charts","viewer"):
                getattr(import_module(".phase131_analysis",__package__),kind)(p)
            elif kind=="register":
                lazy_import(True)
                from .phase131_train import register
                p.stage("aggregation",detail="全方式の抽出順・係数を事前固定")
                register()
            elif kind=="tests":
                p.stage("test",detail="回帰テストと補助課題の検証")
                lazy_import(True)
                import pytest
                return int(pytest.main(["-q"]))
            else:
                lazy_import(True)
                from .phase120 import configure
                module={"summary":"analysis","study":"train","verify":"train","pilot":"train","rescue":"eval",
                        "evaluate":"eval","recheck":"eval","probe":"probe","contrast":"branch","clips":"clips"}[kind]
                with configure("cpu" if kind in ("summary","clips") else "cuda",1):
                    getattr(import_module(".phase131_"+module,__package__),kind)(p,*args)
        except HandOff:
            return 76
        except Pause:
            return 75
    return 0


def run(job):
    import psutil
    with Progress(ROOT,"13.1",resume=True) as p:
        wait(p,job,requirement(job))
        p.stage("ready",detail=job+" 起動")
    ALARM.unlink(missing_ok=True)
    tag="Snake131-"+str(os.getpid())
    os.environ["SNAKE_TRANSFER"]=tag
    with mmap.mmap(-1,BUFFER,tagname=tag) as transfer:
        before=low=headroom()
        t=time.monotonic()
        child=subprocess.Popen([sys.executable,"-m","snake_learning_ai.phase131","worker",job])
        proc=psutil.Process(child.pid)
        peak=rss=0
        handoff=None
        while child.poll() is None:
            free=headroom()
            low=min(low,free)
            try:
                for sub in [proc,*proc.children()]:
                    info=sub.memory_info()
                    peak=max(peak,info.private/2**20)
                    rss=max(rss,info.rss/2**20)
            except psutil.Error:
                pass
            if free<4384 and not ALARM.exists():
                ALARM.write_text(str(free))
            if transfer[0:8]!=bytes(8) and handoff is None:
                handoff=time.monotonic()
            if handoff and time.monotonic()-handoff>25:
                # Recover only a fully verified snapshot from our own finished worker.
                extract(transfer)
                for sub in proc.children(recursive=True):
                    if "snake_learning_ai.phase131" in sub.cmdline() and job in sub.cmdline():
                        sub.terminate()
                child.wait(timeout=20)
                break
            time.sleep(.10)
        result=child.returncode
        if result==76 or transfer[:8]!=bytes(8):
            result=commit(transfer)
        with (ROOT/"watch.csv").open("a") as f:
            f.write(f"{job},{time.monotonic()-t:.4f},{before:.2f},{low:.2f},{peak:.2f},{rss:.2f},{result}\n")
        return result


def schedule(args):
    for j in args:
        if j=="formal":
            for n in TRIALS:
                if not (ROOT/n/"end.pt").exists():
                    yield "study."+n
                if not (ROOT/n/"exact.json").exists():
                    yield "verify."+n
        else:
            yield j


def main(args):
    with (ROOT/"run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for job in schedule(args):
            while True:
                code=run(job)
                if code==0:
                    break
                if code not in (74,75):
                    return code
                if code==75:
                    time.sleep(5)
    return 0


if __name__=="__main__":
    sys.modules["snake_learning_ai.phase131"]=sys.modules[__name__]
    os.environ["CUDA_MODULE_LOADING"]="LAZY"
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    if sys.argv[1]=="worker":
        status=worker(sys.argv[2])
        sys.stdout.flush()
        os._exit(status)
    sys.exit(main(sys.argv[1:]))
