"""Phase 12.3 offline imitation; workers never initialize a CUDA context."""
if __name__=="__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from .phase123_data import ROOT
    from .phase121_run import Progress,bc
    from . import phase123_run as run

    with Progress(ROOT,"12.3",resume=True) as p, bc.configure("cuda",1):
        for stage in sys.argv[1:]:
            with ProcessPoolExecutor(max_workers=2) as pool:
                if stage in ("audit","pilot","study","verify","evaluate","recheck"):
                    getattr(run,stage)(p,pool)
                elif stage=="media":
                    from .phase123_media import media
                    media(p)
                elif stage in ("protect","seed_check"):
                    from . import phase123_inventory
                    getattr(phase123_inventory,stage)(p,pool)
                else:
                    from . import phase123_analysis as analysis
                    getattr(analysis,stage)(p,pool)
