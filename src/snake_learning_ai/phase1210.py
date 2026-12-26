"""Phase 12.10 watchdog. The supervisor samples commit even during a busy worker."""
from collections import deque
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time
from .progress import Progress

ROOT = Path("outputs/phase12_10")
PUBLIC = Path("docs/phase12_10-results")
NEW = range(8130000,8130200)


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
    # Peak incremental process commitment + 4 GiB floor + operation margin.
    # Light stages have no CUDA allocation. GPU stages do not coexist.
    peak = dict(precache=1500,early=1930,frozen=1840,inventory=576,allocate=960,analyze=1856,study=2030,verify=1420,window=2424,
                pilot=2624,diagnostic=2432,correction=2100,qa=1900,novelty=2250,
                media=2150,audit=2500).get(stage,2050)
    return 4096+peak+(768 if stage=="pilot" else 512)


def wait_for_memory(stage,resume,last_drop):
    required = reserve(stage)
    if not resume and headroom()>=required:
        return
    with Progress(ROOT,"12.10",resume=True) as p:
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
                required = reserve(stage)
                p.update(resume_condition=f"急変から45秒経過・{required} MiB以上3回連続で復帰")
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
    with Progress(ROOT,"12.10",resume=True) as p:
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
        return 0 if target.name.startswith("round-") else 74


class HandOff(Exception):
    pass


def watch(stage):
    if stage!="window":
        return worker_run(stage)
    import mmap
    tag = "Snake1210-"+str(os.getpid())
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
    child = subprocess.Popen([sys.executable,"-m","snake_learning_ai.phase1210","worker",stage])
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
            threshold = (4550 if stage in ("stream_test","window") else 4864)+min(384,max(0,delta-192))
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
    # and the last completed 1024-update save remain intact.
    while True:
        time.sleep(.01)
        if headroom()<limit:
            os._exit(75)


def execute(stage):
    if stage in ("stream_test","window"):
        from threading import Thread
        Thread(target=release_if_low,args=(4380,),daemon=True).start()
    if stage in ("early","frozen","study","pilot","verify","evaluate","recheck","diagnostic","correction","contrast","novelty"):
        from threading import Thread
        Thread(target=release_if_low,daemon=True).start()
    with Monitor(ROOT,"12.10",resume=True) as p:
        try:
            if stage=="allocate":
                from .phase1210_seed import allocate
                allocate(p)
                return 0
            if stage=="inventory":
                from .phase1210_inventory import inventory
                inventory(p)
                return 0
            from . import phase1210_run as run
            device = "cpu" if stage in ("pack_test","analyze","novelty","qa","precache") else "cuda"
            if stage in ("pilot","profile","study","frozen"):
                # Limit this to the lifetime of our isolated collection worker.
                from . import phase128_data,phase127_run
                phase128_data.guarded = phase127_run.guarded = guarded
            with run.bc.configure(device,1):
                if stage=="analyze":
                    from .phase1210_analysis import analyze
                    from concurrent.futures import ProcessPoolExecutor
                    with ProcessPoolExecutor(max_workers=1) as pool:
                        analyze(p,pool)
                else:
                    from importlib import import_module
                    module = dict(window="stream",stream_test="stream",pack_test="stream",novelty="data",diagnostic="probe",correction="probe",
                                  precache="analysis",contrast="branch",media="media",qa="check").get(stage,"run")
                    getattr(import_module("snake_learning_ai.phase1210_"+module),stage)(p)
        except HandOff:
            return 76
        except Recycle:
            return 74
        except Pause:
            return 75
    return 0


def dispatch(stages):
    drop = 0
    for stage in stages:
        resume = False
        while True:
            pending = ROOT/"pending.json"
            job = "window" if stage in ("study","verify") and pending.exists() else stage
            wait_for_memory(job,resume,drop)
            code,drop = watch(job)
            if code==0 and job=="window":
                pending.unlink()
                resume = False
                continue
            if code==0:
                break
            if code==75 and stage=="stream_test":
                return code
            if code==74:
                resume = False
                continue
            if code!=75:
                return code
            resume = True
    return 0


def main(stages):
    import msvcrt
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"run.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        return dispatch(stages)


if __name__=="__main__":
    sys.modules["snake_learning_ai.phase1210"] = sys.modules[__name__]
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_MODULE_LOADING"] = "LAZY"
    sys.exit(execute(sys.argv[2]) if sys.argv[1]=="worker" else main(sys.argv[1:]))
