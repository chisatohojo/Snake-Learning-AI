"""Phase 13.0 watchdog. The supervisor samples commit even during a busy worker."""
from collections import deque
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time
from .progress import Progress

ROOT = Path("outputs/phase13_0")
PUBLIC = Path("docs/phase13_0-results")
NEW = range(8231000,8231200)


class Pause(Exception):
    pass


class Monitor(Progress):
    def wait(self,reason,condition):
        super().wait(reason,condition)
        if "コミット" in reason:
            raise Pause


def headroom():
    class Info(ctypes.Structure):
        _fields_ = [("size",ctypes.c_ulong),("pages",ctypes.c_size_t*10),
                    ("counts",ctypes.c_ulong*3)]
    info = Info()
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info),ctypes.sizeof(info)):
        raise ctypes.WinError()
    return (info.pages[1]-info.pages[0])*info.pages[9]/2**20


ALARM = ROOT/"memory.low"


def guarded(p,extra=0):
    from .phase103 import guard,PLAN
    if ALARM.exists():
        p.wait("コミット変動を検知・直前の保存点を保持","ワーカー解放後に再判定")
    # PLAN already includes early_mib. Set the effective reserve exactly once.
    return guard(p,512+extra-PLAN["early_mib"])


def reserve(stage):
    kind,*args=stage.split(".")
    if kind in ("study","verify"):
        import json
        method=args[0][:2]
        spec=json.loads((ROOT/"pilot"/(method+"-limit.json")).read_text())
        # Eager fused Adam. Peak includes graph capture, two full optimizer
        # snapshots and a deserialize. Alarm leaves 224 MiB plus measured excess.
        return 4320+round(spec["peak_private"]+12)
    if kind=="pilot" and args[1]!="forward":
        # Controlled ramp, no competing GPU worker, measure each depth separately.
        return 4096+{"X0":2424,"X1":2470}[args[0]]+192
    return 4096+dict(panel=1650,inventory=960,prepare=1820,register=1600,dev=2200,evaluate=2200,
                     recheck=2200,pilot=2310).get(kind,2300)


def wait_for_memory(stage,resume,last_drop):
    required = reserve(stage)
    if not resume and headroom()>=required:
        return
    with Progress(ROOT,"13.0",resume=True) as p:
        start = time.time()
        p.wait(stage+" コミット早期待機・保存済み処理を維持",f"残量 {required:.0f} MiB 以上を3回連続で確認後に復帰")
        n = 0
        while n<3:
            free = headroom()
            with (ROOT/"commit.csv").open("a") as f:
                f.write(f"{time.time():.3f},waiting,{free:.3f},{required},0\n")
            p.update(commit_free_mib=free)
            n = n+1 if free>=required else 0
            if time.time()-start>45:
                if (ROOT/"yield.request").exists():
                    (ROOT/"yield.request").unlink()
                    raise SystemExit(77)
                p.update(waiting_reason=f"{stage} コミット不足 {max(0,required-free):.0f}MiB・計算ワーカー解放済み",
                         resume_condition=f"{required}MiB以上3回連続で復帰")
            if n<3:
                time.sleep(6)
        with (ROOT/"recovery.csv").open("a") as f:
            f.write(f"{stage},{start},{time.time()},{required},{free}\n")


BUFFER = 5*2**20


def stash(dest,state):
    """Verify an in-memory snapshot. Defer disk replacement until CUDA is gone."""
    import io,hashlib,mmap,struct,torch
    from . import phase120 as bc
    stream = io.BytesIO()
    torch.save(state,stream)
    stream.seek(0)
    bc.match(bc.load(stream),state)
    data = stream.getvalue()
    descriptor = str(dest.relative_to(ROOT)).encode()
    header = struct.pack("<II",len(data),len(descriptor))+hashlib.sha256(data).digest()
    assert len(header)+len(descriptor)+len(data)<BUFFER
    with mmap.mmap(-1,BUFFER,tagname=os.environ["SNAKE_TRANSFER"]) as f:
        f.write(header+descriptor)
        f.write(data)
    raise HandOff


def commit_stash(f):
    import struct,hashlib
    n,d = struct.unpack("<II",f[:8])
    target = ROOT/f[40:40+d].decode()
    payload = f[40+d:40+d+n]
    assert ROOT.resolve() in target.resolve().parents and target.suffix==".pt"
    assert hashlib.sha256(payload).digest()==f[8:40] and len(payload)==n
    with Progress(ROOT,"13.0",resume=True) as p:
        while headroom()<4864:
            p.wait("保存前にメモリ回復待ち","4GiB + 768MiB")
            time.sleep(6)
        p.stage("saving",detail=f"GPU解放後に保存 {target.name}")
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp = target.with_suffix(".buffer")
        tmp.write_bytes(payload)
        assert tmp.read_bytes()==payload
        for _ in range(10):
            try:
                tmp.replace(target)
                break
            except PermissionError:
                time.sleep(.2)
        else:
            raise PermissionError(target)
        p.update(checkpoint=str(target))
        return 0 if target.name.startswith("stage-") else 74


class HandOff(Exception):
    pass


def watch(stage):
    if not stage.startswith("study."):
        return worker_run(stage)
    import mmap
    tag = "Snake130-"+str(os.getpid())
    os.environ["SNAKE_TRANSFER"] = tag
    with mmap.mmap(-1,BUFFER,tagname=tag) as transfer:
        code,drop = worker_run(stage)
        if code==76:
            return commit_stash(transfer),drop
        return code,drop


def worker_run(stage):
    """One separate parent, no Torch. A 5 s high-water mark anticipates dips."""
    ALARM.unlink(missing_ok=True)
    before = headroom()
    child = subprocess.Popen([sys.executable,"-m","snake_learning_ai.phase130","worker",stage])
    import psutil
    worker = psutil.Process(child.pid)
    history = deque(maxlen=75)
    delta = 0
    start,begin = time.monotonic(),time.process_time()
    low,drop,n = before,0,0
    with (ROOT/"telemetry.csv").open("a") as log:
        while child.poll() is None:
            free = headroom()
            # Charge our own allocations once. A sudden external drop still raises the alarm.
            try:
                processes = [worker]+worker.children(recursive=True)
                private = sum(t.memory_info().private for t in processes)/2**20
            except psutil.Error:
                private = 0
            external = free+private
            history.append(external)
            delta = max(history)-external
            low,drop = min(low,free),max(drop,delta)
            training = stage.startswith(("study.","verify."))
            # Private bytes during DLL loading and teardown are not a good
            # predictor of outside demand. Keep the absolute alarm throughout.
            extra = max(0,delta-120) if not training or n>75 else 0
            threshold = (4320 if training else 4370 if stage.startswith("pilot.") else 4608)+min(384,extra)
            if free<threshold and not ALARM.exists():
                ALARM.write_text(str(free))
            if n%75==0 or free<threshold:
                log.write(f"{stage},{time.time():.2f},{free:.2f},{threshold:.2f},{delta:.2f}\n")
                log.flush()
            n += 1
            time.sleep(.06)
    cpu = time.process_time()-begin
    elapsed = time.monotonic()-start
    code = child.returncode
    with (ROOT/"watchdog.csv").open("a") as f:
        f.write(f"{stage},{n},{elapsed:.3f},{cpu:.5f},{low:.2f},{drop:.2f},{code}\n")
    with (ROOT/"workers.csv").open("a") as f:
        f.write(f"{stage},{time.time():.3f},{before:.1f},{headroom():.1f},{code}\n")
    return code,delta


class Recycle(Exception):
    """Hand off between inference and optimization without overlapping contexts."""


def release_if_low(limit=4800):
    # Last-resort escape from long CUDA calls. Only our worker exits. Atomic files
    # and the last completed save remain intact.
    while True:
        time.sleep(.01)
        if headroom()<limit:
            os._exit(75)


def lazy_import(limited=False):
    """Defer nonessential DLL preloads in isolated Windows workers.

    PyTorch normally loads all DLLs, including the unused Nsight host profiler.
    Leave dependency resolution and all numerical libraries entirely to PyTorch.
    """
    import glob
    from unittest.mock import patch
    original=glob.glob
    path=Path(sys.prefix)/"Lib/site-packages/torch/lib"
    def files(pattern,*args,**kwargs):
        found=original(pattern,*args,**kwargs)
        if Path(pattern)==path/"*.dll":
            skip={"nvperf_host.dll","nvperf_target.dll","cupti64_2024.3.2.dll"}
            if limited:
                skip.update(("cufft64_11.dll","curand64_10.dll","cusolverMg64_11.dll"))
            return [x for x in found if Path(x).name not in skip]
        return found
    with patch.object(glob,"glob",files):
        import torch


def execute(stage):
    from threading import Thread
    Thread(target=release_if_low,args=(4260,),daemon=True).start()
    with Monitor(ROOT,"13.0",resume=True) as p:
        try:
            if stage=="inventory":
                from .phase130_inventory import inventory
                inventory(p)
            else:
                if not stage.startswith("pilot.") or stage.endswith((".light",".limit")):
                    lazy_import(not stage.endswith(".light"))
                from .phase130_tasks import run
                run(p,stage)
        except HandOff:
            return 76
        except Recycle:
            return 74
        except Pause:
            return 75
    return 0


def schedule(stages):
    from .phase130_tasks import TRIALS,cp
    for stage in stages:
        if stage=="formal":
            for name in TRIALS:
                for i in range(1,18):
                    if not cp(name,i).exists():
                        yield f"study.{name}.{i}"
                    if not (ROOT/name/f"dev-{i:02d}.json").exists():
                        yield f"dev.{name}.{i}"
            for name in TRIALS:
                if not (ROOT/name/"verified.json").exists():
                    yield f"verify.{name}"
        else:
            yield stage


def dispatch(stages):
    for stage in schedule(stages):
        resume = False
        while True:
            wait_for_memory(stage,resume,0)
            code,_ = watch(stage)
            if code==0:
                break
            if stage.startswith('pilot.') and code==75:
                return code
            if code not in (74,75):
                return code
            resume = code==75
    return 0


def main(stages):
    import msvcrt
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"run.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        if not (ROOT/"status.json").exists():
            with Progress(ROOT,"13.0",total_trials=10,total_transitions=438091170,unit="標本") as p:
                p.stage("ready",detail="Phase 13.0 事前確認")
        return dispatch(stages)


if __name__=="__main__":
    sys.modules["snake_learning_ai.phase130"] = sys.modules[__name__]
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_MODULE_LOADING"] = "LAZY"
    if sys.argv[1]=="worker":
        result=execute(sys.argv[2])
        if result==76:
            # The verified checkpoint is in parent-owned shared memory. Once
            # Progress is closed no Python cleanup is needed for this CUDA job.
            sys.stdout.flush()
            os._exit(result)
        sys.exit(result)
    sys.exit(main(sys.argv[1:]))
