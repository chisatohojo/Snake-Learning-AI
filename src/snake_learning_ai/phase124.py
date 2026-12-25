"""Launch from the repository root. All steps use one shared status writer."""
if __name__=="__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from .phase124_inventory import ROOT,Progress
    from . import phase124_run as run

    with Progress(ROOT,"12.4",resume=True) as p,run.bc.configure("cuda",1):
        for stage in sys.argv[1:]:
            if stage in ("audit","pilot","study","verify","evaluate","recheck","development"):
                getattr(run,stage)(p)
            elif stage=="choices":
                from .phase124_choices import choices
                choices(p)
            elif stage=="media":
                from .phase124_media import media
                media(p)
            else:
                with ProcessPoolExecutor(max_workers=2) as pool:
                    if stage=="analyze":
                        from .phase124_analysis import analyze
                        analyze(p,pool)
                    elif stage=="diagnostic":
                        from .phase124_probe import diagnostic
                        diagnostic(p,pool)
                    else:
                        raise ValueError(stage)
