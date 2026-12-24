"""Phase 12.1 entry point. Spawned CPU workers do not import PyTorch."""
if __name__ == "__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from . import phase121_run as run
    from . import phase121_train as train

    with run.Progress(run.ROOT,"12.1",resume=True) as p, run.bc.configure("cuda",1):
        for stage in sys.argv[1:]:
            if stage=="audit":
                run.audit(p)
            elif stage in ("pilot","study"):
                run.guarded(p,1800)
                with ProcessPoolExecutor(max_workers=5 if stage=='pilot' else 3) as pool:
                    getattr(train,stage)(p,pool)
            else:
                from . import phase121_eval as evaluate
                getattr(evaluate,stage)(p)
