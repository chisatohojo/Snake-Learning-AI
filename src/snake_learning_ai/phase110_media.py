"""Replay verified policies. Compare observed examples, with no synthetic outcomes."""
from .phase90_media import viewer
from .phase106_media import track
from .phase110 import (PUBLIC, ROOT, METHODS, MODES, SEEDS, guard, load_protocol, records,
                       read, replace_result, table)


def select_examples(rows):
    lookup={(r["trial"],r["seed"],r["mode"]):r for r in rows}
    selections=[]
    def add(label,row,base=None,at=None):
        if row is None:
            selections.append(dict(label=label,trial=None,seed=None,left=None,right=None,focus=None))
            return
        mode=row["mode"]
        left=base or row["method"]+"-"+mode[:3]+"E0"
        selections.append(dict(label=label,trial=row["trial"],seed=row["seed"],left=left,
                               right=row["method"]+"-"+mode,focus=at if at is not None else row["first"] or 0))
    edited=[r for r in rows if r["interventions"]]
    add("退路介入で得点上昇",max((r for r in edited if r["delta"]>0),key=lambda r:r["delta"],default=None))
    add("退路介入で得点低下",min((r for r in edited if r["delta"]<0),key=lambda r:r["delta"],default=None))
    add("新規循環",min((r for r in edited if r["new_loop"]),key=lambda r:r["delta"],default=None))
    def ref(r,e):
        return lookup[r["trial"],r["seed"],r["mode"][:3]+e]
    add("全方向衝突を回避",max((r for r in edited if ref(r,"E0")["forced"] and r["life_delta"]>0),
                            key=lambda r:r["life_delta"],default=None))
    food=[]
    for r in rows:
        if not r["mode"].endswith("E3"):
            continue
        other=ref(r,"E2")
        if r["food_eaten"]>other["food_eaten"] and other["skipped"]:
            food.append((r["food_eaten"]-other["food_eaten"],r,other))
    if food:
        _,r,other=max(food,key=lambda x:x[0])
        d=records(r["trial"],r["seed"],[r["mode"],other["mode"]])
        a,b=d[r["mode"]][0],d[other["mode"]][0]
        i=next(j for j,(x,y) in enumerate(zip(a["action"],b["action"])) if x!=y)
        assert a[i]["reward"][a[i]["action"]]==1
        add("E3で餌を優先",r,r["method"]+"-"+other["mode"],i)
    else:
        add("E3で餌を優先",None)
    high=max((r for r in rows if r["length"]>=80),key=lambda x:x["steps"],default=None)
    add("体長80以上",high,at=high["steps"]-50 if high else None)
    for m in METHODS:
        for k in MODES:
            r=max((x for x in rows if x["method"]==m and x["mode"]==k),key=lambda x:x["food_eaten"])
            add(m+" "+k+" 最高得点",r,("AS2" if m=="AS1" else "AS1")+"-"+k,0)
    return selections


def clip(env,letter,seed):
    paths=[]
    for m in METHODS:
        name=m+"-"+letter
        unique={}
        for mode,(t,end) in records(name,seed,MODES).items():
            # U and Q are functions of this model's states, so identical actions share frames.
            key=t["action"].tobytes()
            if key in unique:
                row=dict(ref=unique[key],label=mode[:2],score=end["food_eaten"],
                         life=end["survival_steps"],end=end["end_reason"])
            else:
                unique[key]=len(paths)
                row=track(env,seed,mode[:2],t,end)
            row.update(key=m+"-"+mode,policy=mode,model=name)
            paths.append(row)
    return dict(condition="AS pair",cross=True,interventions=True,routes=True,trial=letter,
                transition=4000000,seed=seed,frames=paths,steps=max(len(x.get("frames",[])) for x in paths),
                score=max(x["score"] for x in paths))


def add_public(add,seen,item):
    # Different examples can highlight the same trial and environment.
    key=item["trial"],item["seed"]
    ref=seen.get(key)
    if ref is None:
        seen[key]=seen["count"]
    else:
        item["frames"]=[]
    add(dict(item,shared=ref))
    seen["count"]+=1


def publish(p):
    p.stage("replay",detail="同一seedで16条件を並列比較")
    rows=read(PUBLIC/"fixed.json")
    examples=select_examples(rows)
    table("examples",examples)
    library=ROOT/"library"
    links=[]
    seen={"count":0}
    with viewer(PUBLIC) as public,load_protocol().make_env() as env:
        for letter in "ABCDE":
            for part in range(5):
                folder=library/f"{letter}-{part}"
                seeds=SEEDS[20*part:20*(part+1)]
                with viewer(folder) as local:
                    for seed in seeds:
                        guard(p,768)
                        p.update(detail=f"16条件のリプレイ {letter} 環境seed {seed}")
                        item=clip(env,letter,seed)
                        local(dict(**item,example=f"環境 {seed}",left="AS1-F3-E0",right="AS1-F3-E3"))
                        for x in examples:
                            if x["trial"] and (x["trial"][-1],x["seed"])==(letter,seed):
                                add_public(public,seen,dict(**item,example=x["label"],left=x["left"],right=x["right"],focus=x["focus"]))
                links.append(f'<li><a href="{folder.name}/viewer.html">{letter} ・ {seeds[0]}～{seeds[-1]}</a></li>')
    tmp=library/"index.tmp"
    tmp.write_text('<!doctype html><meta charset=utf-8><title>Phase 11.0</title>'
                   '<style>body{font:17px/2 Meiryo;margin:4vw;background:#edf5f2}ul{columns:2}a{color:#07587b}</style>'
                   '<h1>退路維持・400万実遷移</h1>AS1とAS2、F0とF3、E0～E3の全16条件。<ul>'
                   +''.join(links)+'</ul>',encoding="utf8")
    replace_result(tmp,library/"viewer.html")
