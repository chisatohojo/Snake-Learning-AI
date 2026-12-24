"""Phase 12.2 experiment driver. Workers only import spatial replay utilities."""
if __name__=="__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from . import phase122_run as run

    with run.Progress(run.ROOT,"12.2",resume=True) as p, run.bc.configure("cuda",1):
        with ProcessPoolExecutor(max_workers=4) as pool:
            for stage in sys.argv[1:]:
                if stage in ("audit","pilot","study","verify","evaluate","recheck"):
                    getattr(run,stage)(p,pool)
                elif stage=="media":
                    from .phase122_media import media
                    media(p)
                else:
                    from . import phase122_analysis
                    getattr(phase122_analysis,stage)(p,pool)
