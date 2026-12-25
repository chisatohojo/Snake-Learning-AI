"""Simultaneous traces and fixed-input iteration probes."""
from statistics import mean
import numpy as np
import torch
from matplotlib.figure import Figure

from .phase107_plots import axes,label,FONT
from .phase90_media import viewer
from .phase121_label import replay
from .phase123_data import inputs
from .phase124_probe import features
from .phase121_media import bars,COLORS
from .phase124_run import (ROOT,PUBLIC,LABELS,METHODS,read,model,path,rows,
                           bc,train,replace_result,table,geometry,prior,guarded,ev,prev)


def figure(fig,name):
    tmp = ROOT/(name+".png")
    fig.savefig(tmp,dpi=150)
    replace_result(tmp,PUBLIC/tmp.name)


def plots():
    result = rows("results")
    def get(m,mode="M0",split="fixed",stage=2):
        return next(v for v in result if (v["method"],v["mode"],v["split"],v["stage"])==(m,mode,split,stage))
    fig,a,b = axes("Phase 12.4    |    M0 自律プレイと参考条件の平均得点")
    bars(a,["I  fixed","II  fixed","II  new"],{m:[get(m,stage=1)["score"],get(m)["score"],
         get(m,split="new")["score"]] for m in METHODS},"M0   マスクなし")
    bars(b,["M1","M2"],{m:[get(m,k)["score"] for k in ("M1","M2")] for m in METHODS},
         "固定環境   即時回避 / 退路維持補助")
    figure(fig,"scores")

    curve = rows("development")
    losses = rows("learning")+[dict(x,name="K"+x["name"][1:]) for x in prior("learning") if x["name"].startswith("N0")]
    fig,a,b = axes("学習の推移    |    各方式 5 試行平均")
    for ax,title,series,field in [(a,"開発 M0 平均得点",curve,"score"),(b,"学習中の交差エントロピー",losses,"loss")]:
        for method,color in zip(METHODS,COLORS):
            ax.plot(range(8),[mean(x[field] for x in series if x["block"]==k and x["name"].startswith(method))
                              for k in range(1,9)],"o-",color=color,label=method)
        ax.axvline(4.5,ls="--",color="#888888")
        ax.set_xticks(range(8),["E1","E2","E3","E4","E5","R1","R2","R3"])
        ax.legend(frameon=False)
        label(ax,title)
    figure(fig,"curve")

    diag = rows("diagnostic")
    strata = rows("bands")
    fig,a,b = axes("固定 M0 退路喪失と独立 D2 診断    |    第 2 段階")
    for m,c in zip(METHODS,COLORS):
        d = [r for r in strata if r["method"]==m and r["stage"]==2 and r["mode"]=="M0"
             and r["split"]=="fixed" and 10<=r["band"]<80 and r["opportunities"]]
        a.plot([r["band"] for r in d],[r["opportunity_loss"]*100 for r in d],"o-",label=m,color=c)
    a.legend(frameon=False)
    a.set_xlabel("Length band (lower edge)")
    label(a,"体長 10〜79　選択機会中の退路喪失率（%）")
    def rate(m,k):
        return 100*mean(x[k] for x in diag if x["formal"] and x["source"]=="D2" and x["band"]=="avoidable_loss"
                        and x["name"].startswith(m) and x["stage"]==2)
    bars(b,["B2 agreement","Tail path"],{m:[rate(m,k) for k in ("accuracy","retention")]
                                         for m in METHODS},"回避可能な喪失 514 盤面（%）")
    figure(fig,"retreat")

    fig = Figure(figsize=(11,10),layout="constrained")
    fig.suptitle("理論上の接続と入力勾配    |    第 2 段階・独立 D2 診断 256 盤面",fontproperties=FONT,fontsize=16)
    panels = fig.subplots(3,3)
    grad = rows("gradients")
    for i,m in enumerate(METHODS):
        spec = geometry(m)
        ax = panels[0,i]
        ax.set_title(f"{m}   {spec['rf']} × {spec['rf']}   /   {spec['input_cells']:.2f} cells")
        ax.imshow(spec['fields'],cmap="Blues",vmin=0,vmax=400)
        for j,output in enumerate(("conv4","margin"),1):
            x = np.mean([v["values"] for v in grad if v["stage"]==2 and v["name"].startswith(m)
                         and v["output"]==output],axis=0)
            panels[j,i].imshow(x,cmap="magma",vmin=0,vmax=.01)
        for ax in panels[:,i]:
            ax.set_xticks([]); ax.set_yticks([])
    for ax,title in zip(panels[:,0],("Conv4 grid / connected cells","Conv4 center / gradient","Logit margin / gradient")):
        ax.set_ylabel(title)
    figure(fig,"fields")


def examples():
    records = []
    for l in LABELS:
        scores = np.array([[r["food_eaten"] for r in read(path(8,"fixed",m+"-"+l,"M0"))["rows"]]
                            for m in METHODS])
        changes = scores[1:]-scores[0]
        for title,values,func in (("改善",changes,np.argmax),("悪化",changes,np.argmin),("最高得点",scores,np.argmax)):
            i,j = np.unravel_index(func(values),values.shape)
            item = int(values[i,j])
            if (title=="改善" and item<=0) or (title=="悪化" and item>=0):
                continue
            records.append(dict(trial=l,seed=bc.FIXED[int(j)],example=title,value=item,
                                subject=METHODS[i+int(title!="最高得点")],scores=scores[:,j].tolist()))
    for x in records:
        choose = min if x["example"]=="悪化" else max
        x["public"] = x is choose((y for y in records if y["example"]==x["example"]),key=lambda y:y["value"])
    return records




def sweep_plots():
    records = [v for v in rows("dynamics") if v["source"]=="D2" and v["stage"]==2]
    dev = rows("iteration_dev")
    fig,a,b = axes("重み固定    |    独立 D2 診断と開発環境の M0")
    fig2,c,d = axes("反復の挙動    |    独立 D2 診断・第 2 段階")
    for ax,source,key,title in ((a,records,"accuracy","教師一致率"),(b,dev,"score","開発平均得点"),
                                (c,records,"growth","特徴量ノルム / 初期ノルム"),(d,records,"relative","前段に対する変化の比")):
        for m,color in zip(METHODS[1:],COLORS[1:]):
            q = [v for v in source if v["name"].startswith(m)]
            steps = sorted(set(v["iteration"] for v in q))
            ax.plot(steps,[mean(r[key] for r in q if r["iteration"]==i) for i in steps],"o-",color=color,label=m)
        ax.axvline(4,ls="--",color="#888888")
        ax.set_xlabel("Spatial updates")
        ax.legend(frameon=False)
        label(ax,title)
    c.set_yscale("log")
    figure(fig,"iterations")
    figure(fig2,"features")
    fig,a,b = axes("固定 M0 と遠方対照    |    同一学習 seed を線で対応付け")
    pairs = rows("game_pairs")
    for i,l in enumerate(LABELS):
        vals = [next(r for r in pairs if r["name"]==m+"-"+l) for m in METHODS]
        a.plot(METHODS,[v["score"] for v in vals],"o-",label=l)
    for m,color in zip(METHODS,COLORS):
        group = [x for x in pairs if x["name"].startswith(m)]
        b.scatter([x["both_rate"]*100 for x in group],[x["score"] for x in group],color=color,label=m,s=48)
    a.legend(frameon=False,ncol=5)
    b.legend(frameon=False)
    b.set_xlabel("Correct on both boards (%)")
    b.set_ylabel("Fixed score")
    label(a,"各モデルの自律平均得点")
    label(b,"既存の対照 1,350 組と自律得点")
    figure(fig,"paired")


def fields(m):
    spec = geometry(m)
    radius = spec["rf"]//2
    records = []
    for y,x in np.ndindex(5,5):
        x0,y0 = max(0,4*x-radius),max(0,4*y-radius)
        x1,y1 = min(19,4*x+radius),min(19,4*y+radius)
        cells = spec["fields"][y][x]
        assert cells==(x1-x0+1)*(y1-y0+1)
        records.append(dict(x=x,y=y,x0=x0,x1=x1,y0=y0,y1=y1,cells=cells,gaps=[]))
    return records


def probes(letter):
    # Select using paired predictions on the same held-out input, never use for training.
    y,t = train.extra(["diagnostic-"+l for l in "ABC"],prev.old.ROOT)
    z = np.load(ROOT/"trace"/f"K1-{letter}-2.npy")
    actions = z[:,:,7:10].argmax(2)
    right = actions==y["act"]
    mixed = (y["tails"]!=0)&(y["tails"]!=y["legal"])
    out,indices = [],[]
    for initial,final in ((0,4),(4,8)):
        for ok in (True,False):
            case = (right[initial]!=ok)&(right[final]==ok)
            if not case.any():
                continue
            idx = np.flatnonzero(case&mixed if (case&mixed).any() else case)
            i = int(idx[y["length"][idx].argmax()])
            indices.append(i)
            out.append(dict(title=f"{initial}→{final}回 "+("改善" if ok else "悪化"),
                            number=i,teacher=int(y["act"][i]),mask=int(y["tails"][i]),models={}))
    data = train.append_boards(None,y,t)
    x = data.decode(torch.tensor(indices,device="cuda"))[0].detach().requires_grad_()
    for i,(b,d,f,h) in enumerate(inputs(y,t)):
        for j,v in enumerate(indices):
            if v==i:
                out[j].update(body=list(b),direction=d,food=f)
    for m in METHODS:
        net = model(m+"-"+letter,8)
        if m=="K0":
            sequence = [(net[:4](x),None,net(x))]
        else:
            sequence = features(net,x,16 if m=="K1" else 4)
        for k,(h,_,logits) in enumerate(sequence):
            top = logits.topk(2,dim=1).values
            grad = torch.autograd.grad((top[:,0]-top[:,1]).sum(),x,retain_graph=True)[0].abs().sum(1)
            heat = h.detach().norm(dim=1)
            for j,r in enumerate(out):
                act = int(logits[j].argmax())
                if m=="K1":
                    assert act==actions[k,indices[j]]
                def scale(matrix):
                    image = matrix[j].flatten()
                    return (image/image.max().clamp_min(1e-12)*255).round().int().tolist()
                r["models"].setdefault(m,[]).append(dict(action=act,prob=logits[j].softmax(0).tolist(),
                                                   feature=scale(heat),grad=scale(grad)))
    return out


@torch.inference_mode()
def track(net,episodes,seed,method,block,mode):
    """Replay stored trajectories in FP32, grouping positions by original batch size."""
    row = episodes[seed-bc.FIXED.start]
    assert row["seed"]==seed
    train.simulate(row)
    active = np.bincount([r["steps"] for r in episodes])
    remaining = 100-np.cumsum(active)
    board = np.empty((100,9,400),np.float32)
    moves,prob = [],[]
    def flush(n):
        x = torch.from_numpy(board[:n]).cuda().view(n,9,20,20)
        logits = net(x).cpu().numpy()
        for scores,(b,d,f,free,a) in zip(logits,moves):
            assert ev.choose(mode,scores,b,d,f,free)==a
            vals = np.exp(scores-scores.max())
            prob.append([round(float(v),6) for v in vals/vals.sum()])
        moves.clear()
    last = 0
    board.fill(0)
    for i,b,d,f,h,free,a in replay(row):
        n = next(k for k in (4,16,32,64,100) if remaining[i]<=k)
        if moves and (last!=n or len(moves)==n):
            flush(last)
        ev.encode(board[len(moves)],b,d,f,h)
        moves.append((b,d,f,free,a))
        last = n
    flush(last)
    assert len(prob)==row["steps"]
    return dict(key=method,stage=1 if block==5 else 2,mode=mode,steps=row["steps"],
                score=row["food_eaten"],end=row["end_reason"],actions=row["actions"],apples=row["apples"],
                logs=[],losses=row["losses"],probabilities=prob,first=row["diff_step"])


def media(p):
    p.stage("replay",detail="温存した軌跡の再生と反復の可視化",evaluated=0,total_evaluations=60)
    plots()
    sweep_plots()
    chosen = examples()
    table("examples",chosen)
    rf = [fields(m) for m in METHODS]
    count = 0
    with viewer(ROOT/"render") as public, viewer(ROOT/"detail") as local:
        for l in LABELS:
            guarded(p)
            selectors = [x for x in chosen if x["trial"]==l]
            windows = probes(l)
            clips = [dict(condition="AS pair",imitation=True,dagger=True,recovery=True,rf=rf,spatial=True,
                         forage=True,factorial=True,dynamic=True,cross=True,interventions=True,routes=True,
                         trial=l,seed=t["seed"],transition=0,frames=[],score=max(t["scores"]),windows=windows,
                         example=f"{l}　{t['subject']} {t['example']}（{t['value']:+}点）") for t in selectors]
            for block in (5,8):
                for m in METHODS:
                    name = m+"-"+l
                    net = model(name,block)
                    for mode in (("M0",) if block==5 else ev.MODES):
                        guarded(p)
                        episodes = read(path(block,"fixed",name,mode))["rows"]
                        for clip in clips:
                            clip["frames"].append(track(net,episodes,clip["seed"],m,block,mode))
                        count += 1
                        p.update(evaluated=count,detail=f"{name} {mode} 確率・実行行動の照合")
            for c,t in zip(clips,selectors,strict=True):
                c["steps"] = max(v["steps"] for v in c["frames"])
                local(c)
                if t["public"]:
                    public(c)
    for f in ("clips.csv","viewer.html"):
        replace_result(ROOT/"render"/f,PUBLIC/f)
    p.wait("分析とリプレイ生成完了","保全・テスト・報告書・Git照合へ")
