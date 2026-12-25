"""Phase 12.6 stage supervisor. GPU state is released on an early memory pause."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time
from .progress import Progress

ROOT = Path("outputs/phase12_6")
PUBLIC = Path("docs/phase12_6-results")
NEW = range(8126000,8126100)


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


def wait_for_memory(stage,resume):
    # Include the library and CUDA context, a compact corpus, and save workspace.
    required = dict(pilot=8500,study=8200,verify=8200,diagnostic=8200,
                    analyze=6900,media=7900).get(stage,7800)
    if not resume and headroom()>=required:
        return
    with Progress(ROOT,"12.6",resume=True) as p:
        p.wait(stage+" 実験子プロセス解放済み",f"コミット残量 {required} MiB 以上を3回連続確認後に自動再開")
        n = 0
        while n<3:
            free = headroom()
            with (ROOT/"commit.csv").open("a") as f:
                f.write(f"{time.time():.3f},waiting,{free:.3f},{required},0\n")
            p.update(commit_free_mib=free)
            n = n+1 if free>=required else 0
            if n<3:
                time.sleep(6)


def execute(stage):
    from . import phase126_run as run
    # Single GPU worker. The legacy 1536 MiB reserve covered six parallel
    # searches. Measured resident growth was about 3 GiB, and the flattened
    # teacher prefix is now shared. Keep at least 1 GiB extra before saving.
    from . import phase103
    if stage in ("study","verify","evaluate","recheck","diagnostic"):
        early = 256 if stage in ("study","verify") else 640
        phase103.PLAN = dict(phase103.PLAN,early_mib=early)
    with Monitor(ROOT,"12.6",resume=True) as p:
        try:
            with run.bc.configure("cuda",1):
                if stage=="analyze":
                    from .phase126_analysis import analyze
                    from concurrent.futures import ProcessPoolExecutor
                    with ProcessPoolExecutor(max_workers=2) as pool:
                        analyze(p,pool)
                elif stage=="diagnostic":
                    from .phase126_probe import diagnostic
                    diagnostic(p)
                elif stage=="media":
                    from .phase126_media import media
                    media(p)
                else:
                    getattr(run,stage)(p)
        except Pause:
            return 75
    return 0


def main(stages):
    for stage in stages:
        resume = False
        while True:
            wait_for_memory(stage,resume)
            before = headroom()
            code = subprocess.call([sys.executable,"-m","snake_learning_ai.phase126","worker",stage])
            with (ROOT/"workers.csv").open("a") as f:
                f.write(f"{stage},{time.time():.3f},{before:.1f},{headroom():.1f},{code}\n")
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
