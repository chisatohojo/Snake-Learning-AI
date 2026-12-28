"""Join auxiliary readouts to the unmodified recorded M0 trajectories."""
from collections import defaultdict
import numpy as np
import torch
from .phase121_label import replay,masks
from .phase120_eval import encode
from .phase121_train import simulate
from .phase132_eval import model,path
from .phase132_data import ROOT,SEEDS,ALL,read,save
from .phase132 import guarded


def picks():
    scores=defaultdict(dict)
    for letter in SEEDS:
        for method in ALL:
            for s in ("newA","newB","fixed"):
                for row in read(path(method+"-"+letter,s,"M0"))["rows"]:
                    scores[letter,s,row["seed"]][method]=row["food_eaten"]
    choices={}
    def add(key,title,pub):
        item=choices.setdefault(key,dict(title=title,letter=key[0],split=key[1],seed=key[2],public=pub,tracks={}))
        item["public"]|=pub
    for method in ALL:
        add(max(scores,key=lambda x:scores[x][method]),method+" 最高得点",True)
    for s in ("newA","newB","fixed"):
        cases=sorted([x for x in scores if x[1]==s],key=lambda x:scores[x]["Z3"]-scores[x]["Z0"])
        add(cases[0],s+" 悪化",s=="fixed")
        add(cases[-1],s+" 改善",s=="fixed")
    for l in SEEDS:
        add(max([x for x in scores if x[0]==l],key=lambda x:sum(scores[x].values())),"高体長",False)
    return list(choices.values())


@torch.inference_mode()
def track(net,g):
    simulate(g)
    data=np.empty((100,9,400),"f4")
    labels=[]
    pred=[]
    ranks=[]
    for i,b,d,f,h,free,a in replay(g):
        legal,tails=masks(b,d,f,free)
        labels.append(legal+8*tails)
        encode(data[i%100],b,d,f,h)
        if i%100==99 or i+1==g["steps"]:
            x=torch.from_numpy(data[:i%100+1]).view(-1,9,20,20)
            if hasattr(net,"safe"):
                z,s,t=net.heads(x)
                prob=torch.cat([z.softmax(1),s.sigmoid(),t.sigmoid()],1)
            else:
                prob=net(x).softmax(1)
            if hasattr(net,"safe"):
                logits=t.cpu().numpy()
                for j,row in enumerate(logits,len(pred)):
                    ranks.append([1+sum(bool(row[k]>v and (labels[j]>>k)&1) for k in range(3))
                                  if labels[j]&(1<<a) else 0 for a,v in enumerate(row)])
            pred.extend((prob*10000).round().int().cpu().tolist())
    assert len(labels)==len(pred)==g["steps"]
    return dict(labels=labels,pred=pred,ranks=ranks,**{k:g[k] for k in ("actions","apples","losses","end_reason","food_eaten")})


def clips(p):
    cases=picks()
    p.stage("replay",detail="並列リプレイ・正解ラベルと予測",total_evaluations=len(cases)*6,evaluated=0)
    done=0
    for l in SEEDS:
        for method in ALL:
            net=model(method+"-"+l,device="cpu")
            for x in cases:
                if x["letter"]!=l:
                    continue
                guarded(p)
                g=next(r for r in read(path(method+"-"+l,x["split"],"M0"))["rows"] if r["seed"]==x["seed"])
                x["tracks"][method]=track(net,g)
                done+=1
                p.update(evaluated=done,detail=method+"-"+l+" "+x["title"])
    save(ROOT/"clips.json",cases)
