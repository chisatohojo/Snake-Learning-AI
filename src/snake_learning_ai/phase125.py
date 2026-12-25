"""Phase 12.5 entry point. Only the parent owns progress and CUDA."""
if __name__=="__main__":
    import os
    import sys
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from concurrent.futures import ProcessPoolExecutor
    from . import phase125_run as run
    with run.Progress(run.ROOT,"12.5",resume=True) as p,run.bc.configure("cuda",1):
        for stage in sys.argv[1:]:
            if stage in ("audit","pilot","study","analyze"):
                with ProcessPoolExecutor(max_workers=2) as pool:
                    if stage=="analyze":
                        from .phase125_analysis import analyze
                        analyze(p,pool)
                    else:
                        getattr(run,stage)(p,pool)
            elif stage=="diagnostic":
                from .phase125_probe import diagnostic
                diagnostic(p)
            elif stage=="media":
                from .phase125_media import media
                media(p)
            else:
                getattr(run,stage)(p)
