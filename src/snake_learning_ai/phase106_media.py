"""Store compact paths for the shared Afterstate viewer. No hidden future food."""
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

from .phase90_media import viewer
from .phase106 import ROOT,PUBLIC,NAMES,BUDGETS,MODES,guard,load_protocol,read,replace_result
from .phase106_analysis import records


def track(env,seed,mode,t,end,*,start_obs=None):
    obs=env.reset(seed=seed)[0] if start_obs is None else start_obs
    rows=[]
    for i,row in enumerate(t):
        game=env.unwrapped._game
        a=int(row["action"])
        # Keep full precision in local traces. Seven decimals suffice for display.
        rows.append([int(obs["board"].argmax()),game.direction,a,int(row["raw"]),int(row["bounded"]),
                     int(row["origin"]),bool(row["tail"]),row["reward"].tolist(),
                     [round(float(x),7) for x in row["u"]],[round(float(x),7) for x in row["q"]],
                     [round(float(x),7) for x in row["bounded_q"]],int(row["free"]),
                     ((row["u"] < -1)&~row["terminal"]).tolist()])
        obs,r,done,cut,info=env.step(a)
        assert r==row["reward"][a] and (done or cut)==(i+1==len(t) and end["end_reason"] is not None)
    assert all(info[k]==v for k,v in end.items())
    return dict(label=mode,frames=rows,score=end["food_eaten"],life=end["survival_steps"],end=end["end_reason"])


def examples(rows,events,cycles):
    picks={}
    def add(label,pool,metric):
        if not pool:
            picks[label]=None
            return
        r=max(pool,key=lambda x:(metric(x),x["m"]))
        picks[label]=(r["m"],r["trial"],r["seed"],r["mode"])
    floor=[r for r in events if r["mode"]=="F1" and r["avoided"] and r["i"]==r["first_change"]]
    add("衝突回避・長期生存",floor,lambda r:r["survival"])
    add("回避直後に閉じ込め",[r for r in floor if r["forced_end"] and r["survival"]<=2],lambda r:-r["survival"])
    add("循環脱出・得点増",[r for r in cycles if r["escaped"] and r["mode"]=="F2"],lambda r:r["score_delta"])
    add("脱出後の再循環",[r for r in cycles if r["another"] and r["escaped"]],lambda r:r["later_interventions"])
    add("最高得点",rows,lambda r:r["food_eaten"])
    add("介入で得点低下",[r for r in rows if r["score_delta"]<0],lambda r:-r["score_delta"])
    add("介入で生存短縮",[r for r in rows if r["life_delta"]<0],lambda r:-r["life_delta"])
    add("AS1-Bの循環脱出",[r for r in cycles if r["m"]==4 and r["trial"]=="AS1-B" and r["mode"]=="F3" and r["escaped"]],lambda r:r["score_delta"])
    add("下限適用で同点",[r for r in events if r["mode"]=="F1" and r["tie"]],lambda r:r["secondary_diff"])
    return picks


def publish(p):
    from .phase106_analysis import table
    p.stage("replay",detail="介入・再訪位置と全候補の並列再生")
    rows=read(PUBLIC/"fixed.json")
    picks=examples(rows,read(PUBLIC/"events.json"),read(PUBLIC/"cycles.json"))
    table("examples",[dict(example=k,m=m,trial=t,seed=s,mode=f) for k,v in picks.items()
                       for m,t,s,f in [v or (None,)*4]])
    library=ROOT/"library"
    entries=[]
    with viewer(PUBLIC) as public, load_protocol().make_env() as env:
        for m in BUDGETS:
            for trial in NAMES:
                p.update(detail=f"リプレイ {m}M {trial}")
                group=[r for r in rows if r["trial"]==trial and r["m"]==m]
                selected=defaultdict(list)
                for label,item in picks.items():
                    if item and item[:2]==(m,trial):
                        selected[item[2]].append((label,item[3]))
                cases={r["seed"]:r["mode"] for r in group if r["cycles"] or r["low"]}
                best=max(group,key=lambda r:r["food_eaten"])
                cases[best["seed"]]=best["mode"]
                cases.update({s:labels[0][1] for s,labels in selected.items()})
                folder=library/f"{m}M-{trial}"
                with viewer(folder) as local:
                    for seed,default in sorted(cases.items()):
                        guard(p,768)
                        data=records(m,trial,seed)
                        tracks=[track(env,seed,f,*data[f]) for f in MODES]
                        clip=dict(condition="AS pair",interventions=True,trial=trial[-1],transition=m*1000000,
                                  seed=seed,steps=max(len(x["frames"]) for x in tracks),frames=tracks,
                                  score=max(x["score"] for x in tracks))
                        label="最高得点" if seed==best["seed"] else "介入診断"
                        local(dict(**clip,example=f"{label} {seed}",right=default if default!="F0" else "F3"))
                        for label,right in selected[seed]:
                            public(dict(**clip,example=label,right=right if right!="F0" else "F3"))
                entries.append(f'<li><a href="{escape(folder.name)}/viewer.html">{m}00万 {trial} ・ {len(cases)} 組</a></li>')
    tmp=library/"index.tmp"
    tmp.write_text('<!doctype html><meta charset=utf-8><title>AS1 介入診断</title>'
                   '<style>body{font:18px/2 Meiryo;margin:4vw;background:#edf5f2}ul{columns:2}a{color:#07587b}</style>'
                   '<h1>AS1 推論介入比較</h1>下限逸脱・循環を含む全組と各モデルの最高得点。各リンクで同じ環境seedの4方策を切り替えられます。<ul>'
                   +''.join(entries)+'</ul>',encoding="utf8")
    replace_result(tmp,library/"viewer.html")
