"""Phase 12.9 watchdog. The supervisor samples commit even during a busy worker."""
from collections import deque
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time
from .progress import Progress

ROOT = Path("outputs/phase12_9")
PUBLIC = Path("docs/phase12_9-results")
NEW = range(8129000,8129100)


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
    return guard(p,extra+max(0,512-PLAN["early_mib"]))


def reserve(stage):
    return dict(inventory=6500,plan=7200,analyze=6900,study=8250,verify=8150,
                pilot=8400,diagnostic=8150,correction=7700,qa=7400).get(stage,7700)


def wait_for_memory(stage,resume,last_drop):
    required = reserve(stage)+min(1024,max(0,last_drop-512))
    if not resume and headroom()>=required:
        return
    with Progress(ROOT,"12.9",resume=True) as p:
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


def watch(stage):
    """One separate parent, no Torch. A 5 s high-water mark anticipates dips."""
    ALARM.unlink(missing_ok=True)
    before = headroom()
    child = subprocess.Popen([sys.executable,"-m","snake_learning_ai.phase129","worker",stage])
    history = deque(maxlen=25)
    start,begin = time.monotonic(),time.process_time()
    low,drop,n = before,0,0
    with (ROOT/"telemetry.csv").open("a") as log:
        while child.poll() is None:
            free = headroom()
            history.append(free)
            delta = max(history)-free
            low,drop = min(low,free),max(drop,delta)
            threshold = 4608+min(640,max(0,delta-384))
            if free<threshold and not ALARM.exists():
                ALARM.write_text(str(free))
            if n%25==0 or free<threshold:
                log.write(f"{stage},{time.time():.2f},{free:.2f},{threshold:.2f},{delta:.2f}\n")
                log.flush()
            n += 1
            time.sleep(.2)
    cpu = time.process_time()-begin
    elapsed = time.monotonic()-start
    code = child.returncode
    with (ROOT/"watchdog.csv").open("a") as f:
        f.write(f"{stage},{n},{elapsed:.3f},{cpu:.5f},{low:.2f},{drop:.2f},{code}\n")
    with (ROOT/"workers.csv").open("a") as f:
        f.write(f"{stage},{time.time():.3f},{before:.1f},{headroom():.1f},{code}\n")
    return code,delta


def execute(stage):
    with Monitor(ROOT,"12.9",resume=True) as p:
        try:
            if stage=="inventory":
                from .phase129_inventory import inventory
                inventory(p)
                return 0
            from . import phase129_run as run
            with run.bc.configure("cuda",1):
                if stage=="analyze":
                    from .phase129_analysis import analyze
                    from concurrent.futures import ProcessPoolExecutor
                    with ProcessPoolExecutor(max_workers=1) as pool:
                        analyze(p,pool)
                else:
                    from importlib import import_module
                    module = dict(plan="plan",diagnostic="probe",correction="probe",
                                  contrast="branch",media="media",qa="check").get(stage,"run")
                    getattr(import_module("snake_learning_ai.phase129_"+module),stage)(p)
        except Pause:
            return 75
    return 0


def main(stages):
    drop = 0
    for stage in stages:
        resume = False
        while True:
            wait_for_memory(stage,resume,drop)
            code,drop = watch(stage)
            if code==0:
                break
            if code!=75:
                return code
            resume = True
    return 0


if __name__=="__main__":
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.exit(execute(sys.argv[2]) if sys.argv[1]=="worker" else main(sys.argv[1:]))
