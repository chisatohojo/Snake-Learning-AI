"""Shared, frozen inference. Teacher labels are never used for control."""
from bisect import bisect_right
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import phase120 as bc
from . import phase120_eval as ev
from .phase113 import save, read, guarded, Progress
from .phase113_search import moves
from .phase103 import replace_result
from .comparison import write_table

ROOT = Path("outputs/phase12_1")
PUBLIC = Path("docs/phase12_1-results")
LOW = (3,10,20,30,40,50,70,100,150,200,300)
LABELS = dict(zip("ABC",bc.SEEDS))
MODES = ev.MODES
NEW = range(2500000,2500100)
METHODS = ("D0","D1","D2")
BATCH = 256
UPDATES = 4096
SAMPLES = UPDATES*BATCH


def table(name, rows):
    PUBLIC.mkdir(parents=True,exist_ok=True)
    write_table(ROOT/name,rows)
    for ext in (".csv",".json"):
        replace_result(ROOT/(name+ext), PUBLIC/(name+ext))


def checkpoint(name, r):
    if not r:
        return bc.ROOT/("I0-"+name[-1])/"cp-031226205.pt"
    return ROOT/name/f"round-{r}.pt"


def model(name, r):
    if not r:
        return ev.model_at("I0-"+name[-1],5)
    saved = bc.load(checkpoint(name,r))
    assert (saved["name"],saved["round"],saved["design"])==(name,r,read(ROOT/"design.json"))
    m = bc.network(LABELS[name[-1]])
    m.load_state_dict(saved["model"])
    return m.eval().cuda()


class Game(ev.Track):
    def __init__(self,seed,capture=False):
        super().__init__(seed,capture)
        self.spans = [[0]*4 for _ in LOW]
        self.first = {}
        self.losses = []
        self.tail = True
        self.events = []
        self.prefix = []
        self.scores = []
        self.safe = 0

    def advance(self, mode, scores):
        b,d,f = self.body,self.g.direction,self.food
        i = len(self.actions)+1
        band = self.spans[bisect_right(LOW,len(b))-1]
        band[0] += 1
        raw = int(scores.argmax())
        options = {a:(x,left,eat) for a,x,_,left,eat in moves(b,d,self.free,f)}
        self.safe = len(options)
        def mark(key):
            if key not in self.first:
                self.first[key] = (i,b[0],len(b),raw)
        if raw not in options:
            mark("danger")
        # Evaluate candidates in descending logit order, stopping at the first
        # retained path. A tie keeps the iteration order of moves().
        ranked = sorted(options,key=scores.__getitem__,reverse=True)
        actual = raw if mode=="M0" or not ranked else ranked[0]
        tail = False
        for candidate in (ranked if mode=="M2" else [actual] if actual in options else []):
            x,left,eat = options[candidate]
            if ev.tail_ok(x,b[-1 if eat else -2],left):
                actual,tail = candidate,True
                break
        self.actions.append(str(actual))
        if self.probabilities is not None:
            exp = np.exp(scores-scores.max())
            self.probabilities.append([round(float(x),6) for x in exp/exp.sum()])
        if actual!=raw:
            self.interventions += 1
            mark("intervene")
            band[1 if raw not in options else 2] += 1
        event = self.g.advance(actual)
        if actual in options and self.g.end_reason!='board_filled':
            x,left,eat = options[actual]
            self.body = (x,)+(b if eat else b[:-1])
            self.free = left
            if event=="food":
                self.food = int(self.g.board.argmax())
                self.apples.append(self.food)
            if self.tail and not tail:
                self.losses.append(i)
                band[3] += 1
                mark("loss")
            self.tail = tail
        if self.probabilities is not None:
            if not self.tail:
                self.events.append(i)
        # Independent diagnostic on the common prefix. Never feed it back.
        if "diff" not in self.first:
            if not self.prefix:
                self.prefix = ev.plan("B2",b,d,f,[])[::-1]
            teacher = self.prefix.pop()
            if actual!=teacher:
                mark("diff")
                self.scores = [teacher,actual,float(scores[actual]-scores[teacher]),
                               float(scores.max()-np.partition(scores,1)[1])]

    def result(self):
        row = super().result()
        hit = row["end_reason"].endswith("collision")
        fields = {}
        for key in ("danger","intervene","loss","diff"):
            for col,v in zip(("step","cell","length","raw"),self.first.get(key,(None,)*4)):
                fields[key+"_"+col] = v
        first = fields["loss_step"]
        fields.update(dict(zip(("teacher","executed","logit_gap","top_gap"),self.scores or [None]*4)))
        assert sum(b[1]+b[2] for b in self.spans)==self.interventions
        return dict(**row,**fields,bands=self.spans,losses=self.losses,events=self.events,
                    until_collision=row["steps"]-first if hit and first else None,
                    avoidable=int(hit and self.safe>0),trapped=int(hit and self.safe==0),
                    immediate=sum(x[1] for x in self.spans),retreat=sum(x[2] for x in self.spans))


def roll(agent,seeds,mode,p,tag,*,measure=True,capture=()):
    """Identical batch schedule to 12.0, including shrinking batches."""
    games = [(Game if measure else ev.Track)(s,s in capture) for s in seeds]
    active = games
    t = perf_counter()
    moves_done = 0
    latency = 0.
    for i in range(400*397):
        if not active:
            break
        if not i%500:
            guarded(p)
            p.update(detail=f"{tag} {i}手 残{len(active)}局",speed=moves_done/max(.001,perf_counter()-t))
        start = perf_counter()
        y = agent(active)
        latency += perf_counter()-start
        assert np.isfinite(y).all()
        moves_done += len(active)
        for g,v in zip(active,y,strict=True):
            g.advance(mode,v)
        active = [g for g in active if not g.g.end_reason]
    assert not active
    return dict(rows=[g.result() for g in games],seconds=perf_counter()-t,forward=latency,steps=moves_done)


def compact(r):
    return {k:v for k,v in r.items() if k not in ("actions","apples","probabilities","bands","losses","events")}


def audit(p):
    import csv
    with (bc.PUBLIC/"autonomous.csv").open(encoding="utf8") as fp:
        data = {(int(r["train_seed"]),int(r["seed"]),r["mode"]):r for r in csv.DictReader(fp)
                if r["split"]=="fixed" and r["name"].startswith("I0")}
    assert len(data)==900
    pairs = []
    for src,dst in [("M0","M1"),("M1","M2"),("M0","M2")]:
        a = [int(data[s,e,dst]["food_eaten"])-int(data[s,e,src]["food_eaten"])
             for s in bc.SEEDS for e in bc.FIXED]
        pairs.append(dict(source=src,target=dst,better=sum(x>0 for x in a),same=a.count(0),
                          worse=sum(x<0 for x in a),diff=mean(a)))
    interventions = [int(r["interventions"]) for k,r in data.items() if k[-1]=="M2"]
    print(pairs,sum(interventions),min(interventions),max(interventions),flush=True)
    table("prior_pairs",pairs)
    p.stage("evaluation",detail="I0 記録照合",evaluated=0,total_evaluations=900)
    rows = []
    clock = perf_counter()
    for l,s in LABELS.items():
        name = "I0-"+l
        policy = ev.BatchPolicy(model(name,0))
        for mode in MODES:
            tag = f"固定 {name} {mode} 第5周照合"
            file = ROOT/"audit"/f"{name}-{mode}.json"
            if not file.exists():
                save(file,roll(policy,bc.FIXED,mode,p,tag))
            records = read(file)
            for r,old in zip(records["rows"],read(ev.trace("fixed",name,5,mode))["rows"],strict=True):
                assert all(r[k]==v for k,v in old.items())
                line = data[s,r["seed"],mode]
                assert str(r["diff_step"] or "")==line["first"]
                rows.append(dict(name=name,mode=mode,**compact(r)))
            p.update(evaluated=len(rows),score=mean(x["food_eaten"] for x in records["rows"]),
                     remaining_s=(perf_counter()-clock)*(900-len(rows))/len(rows))
            print(tag,records["seconds"],flush=True)
        del policy
    table("prior",rows)


class Policy:
    """Ordered coordinates as last-visit timestamps, dense FP32 only on CUDA.

    Each active game advances exactly once between calls. Re-entering the
    vacating tail overwrites its timestamp. Growth leaves the old tail valid.
    """
    def __init__(self, net):
        self.net = net
        self.cache = {}
        self.cells = torch.arange(400,device="cuda")
        self.level = torch.tensor(ev.LEVELS,device="cuda")
        self.eye = torch.eye(4,device="cuda")

    def inputs(self, src):
        t,n,head,food,d,h = src[:,:6].long().unbind(1)
        order = (src[:,6:] - t[:,None] + n[:,None]).clamp(0,400)
        front = self.cells == head[:,None]
        parts = (front[:,None], ((order>0)&~front)[:,None],
                 (self.cells==food[:,None])[:,None],
                 self.eye[d,:,None].expand(-1,4,400), self.level[order][:,None],
                 self.level[h,None,None].expand(-1,1,400))
        return torch.cat(parts,1).view(-1,9,20,20)

    @torch.inference_mode()
    def __call__(self,games):
        size = next(n for n in (4,16,32,64,100) if len(games)<=n)
        if size not in self.cache:
            src = torch.zeros((size,406),device="cuda",dtype=torch.int32)
            cpu = torch.zeros_like(src,device="cpu",pin_memory=True)
            for _ in range(3):
                self.net(self.inputs(src))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                out = self.net(self.inputs(src))
            self.cache[size] = cpu,src,out,graph
        cpu,src,out,graph = self.cache[size]
        array = cpu.numpy()
        for i,g in enumerate(games):
            t = g.g.steps
            if t==0:
                g.stamps = np.full(400,-401,dtype=np.int32)
                g.stamps[208:210] = [-2,-1]
            g.stamps[g.body[0]] = t
            array[i,:6] = t,len(g.body),g.body[0],g.food,g.g.direction,g.g.steps_without_food
            array[i,6:] = g.stamps
        src.copy_(cpu,non_blocking=True)
        graph.replay()
        return out[:len(games)].cpu().numpy()
