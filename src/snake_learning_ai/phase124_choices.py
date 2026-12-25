"""Measure actual choices separately from pre-action tail accessibility."""
from collections import Counter
from .phase121_label import replay,masks
from .phase124_run import METHODS,LABELS,read,path,rows,table,guarded
from .phase124_analysis import interval


def count(episodes):
    stats = Counter()
    for row in episodes:
        for _,b,d,f,h,free,a in replay(row):
            legal,routes = masks(b,d,f,free)
            kept = bool(routes & (1<<a))
            mixed = bool(routes and routes!=legal)
            stats["steps"] += 1
            stats["possible"] += bool(routes)
            stats["kept"] += kept
            stats["mixed"] += mixed
            stats["mixed_kept"] += mixed and kept
            if len(b)>=40:
                stats["long_mixed"] += mixed
                stats["long_kept"] += mixed and kept
    return stats


def choices(p):
    p.stage("aggregation",detail="M0 実行手の静的退路と選択機会",total_evaluations=3000,evaluated=0)
    data,paired = [],[]
    for split in ("fixed","new"):
        for m in METHODS:
            for l in LABELS:
                name = m+"-"+l
                guarded(p)
                v = count(read(path(8,split,name,"M0"))["rows"])
                data.append(dict(split=split,name=name,**v,all_steps=v["kept"]/v["steps"],
                                 available=v["kept"]/v["possible"],choice=v["mixed_kept"]/v["mixed"],
                                 long_choice=v["long_kept"]/v["long_mixed"] if v["long_mixed"] else None))
                p.update(detail=f"{name} {split} 退路維持手の検証",evaluated=100*len(data))
    table("choices",data)
    d = rows("diagnostic")
    c = rows("controls")
    metrics = {}
    for m in METHODS:
        for l in LABELS:
            name = m+"-"+l
            by_name = {}
            for x in data:
                if x["name"]==name:
                    for k in ("choice","long_choice","available"):
                        by_name[x["split"]+"_"+k] = x[k]
            for x in d:
                if x["formal"] and x["stage"]==2 and x["name"]==name and x["axis"]=="total":
                    for k in ("accuracy","retention"):
                        by_name["_".join((x["source"],x["band"],k))] = x[k]
            for x in c:
                if x["formal"] and x["stage"]==2 and x["name"]==name:
                    by_name[x["set"]] = x["both_rate"]
            metrics[m,l] = by_name
    for left,right in (("K1","K0"),("K1","K2"),("K2","K0")):
        for k in by_name:
            if any(metrics[m,l][k] is None for m in (left,right) for l in LABELS):
                continue
            diffs = {l:metrics[left,l][k]-metrics[right,l][k] for l in LABELS}
            paired.append(dict(comparison=left+"-"+right,metric=k,**diffs,**interval(list(diffs.values()))))
    table("diagnostic_pairs",paired)
