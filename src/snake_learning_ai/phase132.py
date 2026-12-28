"""Phase 13.2. The lightweight parent owns the CUDA checkpoint handoff."""
import hashlib
import mmap
import msvcrt
import os
import struct
import subprocess
import sys
import time
from .phase130 import headroom, lazy_import, release_if_low, Monitor, Pause, BUFFER
from .phase132_inventory import ROOT, Progress, read
TRIALS=[f"Z{i}-{l}" for l in "ABCDE" for i in (1,2,3)]

ALARM = ROOT/"memory.low"


def guarded(p):
    if os.environ.get("SNAKE132_JOB")=="recheck" and ALARM.exists() and headroom()>=4640:
        # A one-off library allocation can raise a trend warning even when
        # the worker is at its measured steady-state size. Freeze inference
        # and require a stable recovery, or unwind to release the worker.
        initial=time.monotonic()
        stable=0
        while time.monotonic()-initial<6:
            free=headroom()
            if free<4640:
                break
            stable=stable+1 if free>=4800 else 0
            if stable>=6:
                ALARM.unlink(missing_ok=True)
                p.stage("evaluation",detail="再読込照合・安定回復")
                break
            p.wait(f"再照合・急減検知 残量{free:.0f}MiB 待機{time.monotonic()-initial:.1f}秒",
                   "4800MiBを連続6回確認、6秒以内に戻らなければ解放")
            time.sleep(.3)
    if ALARM.exists() or headroom()<4590:
        p.wait("コミット減少・保存点を保持","ワーカー解放後に再計測")
        raise Pause


def wait(p,job,need):
    if (ROOT/"defer.request").exists():
        (ROOT/"defer.request").unlink()
        raise SystemExit(77)
    if headroom()>=need:
        return
    t=time.monotonic()
    good=0
    while good<3:
        free=headroom()
        with (ROOT/"waiting.csv").open("a") as f:
            f.write(f"{job},{time.monotonic()-t:.1f},{free:.1f},{need}\n")
        p.wait(f"{job} コミット早期待機・残量{free:.0f}MiB・待機{time.monotonic()-t:.0f}秒",
               f"必要残量{need:.0f}MiB以上を連続3回・ワーカー解放済み")
        good=good+1 if free>=need else 0
        if good<3:
            time.sleep(6)
            if (ROOT/"defer.request").exists():
                (ROOT/"defer.request").unlink()
                raise SystemExit(77)


def requirement(job):
    # Use the previous private peak until a same-stage measurement is available.
    k=job.split(".")[0]
    # CPU staging reduced the captured Z3 training peak to 2023 MiB.
    # Include checkpoints and extra gradient probes above the measured peak.
    peaks=dict(panel=520,tests=1300,inventory=520,pre=570,summary=870,charts=300,viewer=300,
               clips=1040,check=950,bfs=270,probe=1250,scores=740,contrast=1690,
               register=980,pilot=2130,evaluate=1752,recheck=1752,staging=1570,baseline=2070)
    if k=="recheck":
        # Measure all five graph shapes and model reload before staged playback.
        runs=[r.split(",") for r in (ROOT/"watch.csv").read_text().splitlines()]
        staged=[float(r[4]) for r in runs if r[0]=="staging" and r[6]=="0"]
        if staged:
            peaks[k]=int(max(staged))+65
    if k in ("study","verify"):
        # The full historical peak in design includes interrupted attempts
        # with CUDA decoding. Size this run from successful CPU-staged workers.
        from math import ceil
        logs=[line.split(",") for line in (ROOT/"watch.csv").read_text().splitlines()]
        same=[float(r[4]) for r in logs if r[0].startswith(k+".") and r[6] in ("0","74")]
        calibration=[float(r[4]) for r in logs if r[0] in ("pilot","baseline") and r[6]=="0"]
        # A full set of model variants replaces the pilot-only autograd overhead.
        peak=ceil(max(same if len(same)>=6 else same+calibration))
    else:
        peak=peaks[k]
    return 4096+peak+560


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
    with Progress(ROOT,"13.2",resume=True) as p:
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


def load_torch():
    """Limit eager Windows DLL loading to core modules in this worker.

    Let the loader resolve the linked dependencies. Defer unused profilers,
    FFT and optional cuDNN libraries. Do not change the environment on disk.
    """
    import glob
    from pathlib import Path
    from unittest.mock import patch
    directory=Path(sys.prefix)/"Lib/site-packages/torch/lib"
    os.environ["PATH"]=str(directory)+os.pathsep+os.environ["PATH"]
    detect=glob.glob
    def files(pattern,*args,**kwargs):
        names=detect(pattern,*args,**kwargs)
        if Path(pattern)==directory/"*.dll":
            return [p for p in names if Path(p).name in
                    {"c10.dll","torch_cpu.dll","torch_cuda.dll","torch_python.dll"}]
        return names
    with patch.object(glob,"glob",files):
        import torch


def worker(job):
    from threading import Thread
    from .phase130 import HandOff
    from importlib import import_module
    os.environ["SNAKE132_JOB"]=job
    Thread(target=release_if_low,args=(4560,),daemon=True).start()
    kind,*args=job.split(".")
    with Monitor(ROOT,"13.2",resume=True) as p:
        try:
            if kind=="panel":
                from .phase132_panel import panel
                panel(p)
            elif kind=="inventory":
                from .phase132_inventory import inventory
                inventory(p)
            elif kind in ("pre","bfs"):
                getattr(import_module(".phase132_data",__package__),kind)(p)
            elif kind=="scores":
                from .phase132_probe import scores
                scores(p)
            elif kind in ("charts","viewer"):
                getattr(import_module(".phase132_analysis",__package__),kind)(p)
            elif kind=="register":
                lazy_import(True)
                from .phase132_train import register
                p.stage("aggregation",detail="全方式の抽出順・係数を事前固定")
                register()
            elif kind=="tests":
                p.stage("test",detail="回帰テストと補助課題の検証")
                lazy_import(True)
                import pytest
                return int(pytest.main(["-q"]))
            else:
                load_torch()
                from .phase120 import configure
                module={"summary":"analysis","study":"train","verify":"train","pilot":"train","baseline":"train",
                        "evaluate":"eval","recheck":"eval","staging":"eval","probe":"probe","contrast":"branch","clips":"clips"}[kind]
                with configure("cpu" if kind in ("summary","clips","probe") else "cuda",1):
                    getattr(import_module(".phase132_"+module,__package__),kind)(p,*args)
        except HandOff:
            return 76
        except Pause:
            return 75
    return 0


def run(job):
    import psutil
    with Progress(ROOT,"13.2",resume=True) as p:
        wait(p,job,requirement(job))
        p.stage("ready",detail=job+" 起動")
    ALARM.unlink(missing_ok=True)
    tag="Snake132-"+str(os.getpid())
    os.environ["SNAKE_TRANSFER"]=tag
    with mmap.mmap(-1,BUFFER,tagname=tag) as transfer:
        before=low=headroom()
        t=time.monotonic()
        child=subprocess.Popen([sys.executable,"-m","snake_learning_ai.phase132","worker",job])
        proc=psutil.Process(child.pid)
        peak=rss=0
        handoff=None
        # Sampling is outside the worker GIL. Estimate short-term demand from
        # successive observations, including demand not attributed to our worker.
        known=set(psutil.pids())
        last=before
        measured=0
        while child.poll() is None:
            free=headroom()
            low=min(low,free)
            try:
                if time.monotonic()-measured>.2:
                    measured=time.monotonic()
                    sub=next(iter(proc.children()),proc)
                    if job not in ("tests","inventory") and free<5600:
                        current=set(psutil.pids())
                        for pid in current-known:
                            if pid!=sub.pid and psutil.Process(pid).name().lower()=="python.exe":
                                ALARM.touch()
                        known=current
                    info=sub.memory_info()
                    peak=max(peak,info.private/2**20)
                    rss=max(rss,info.rss/2**20)
            except psutil.Error:
                pass
            if (free<4640 or free<5120 and last-free>100) and not ALARM.exists():
                ALARM.write_text(str(free))
            last=free
            if transfer[0:8]!=bytes(8) and handoff is None:
                handoff=time.monotonic()
            if handoff and time.monotonic()-handoff>25:
                # Recover only a fully verified snapshot from our own finished worker.
                extract(transfer)
                for sub in proc.children(recursive=True):
                    if "snake_learning_ai.phase132" in sub.cmdline() and job in sub.cmdline():
                        sub.terminate()
                child.wait(timeout=20)
                break
            time.sleep(.01)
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
    sys.modules["snake_learning_ai.phase132"]=sys.modules[__name__]
    os.environ["CUDA_MODULE_LOADING"]="LAZY"
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    if sys.argv[1]=="worker":
        status=worker(sys.argv[2])
        sys.stdout.flush()
        os._exit(status)
    sys.exit(main(sys.argv[1:]))
