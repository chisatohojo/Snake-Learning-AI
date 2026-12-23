"""Continue one Afterstate family. Training identity and external stop are independent."""
import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep, time

import numpy as np
import torch

from . import phase102 as old
from .afterstate import OrderObservation, Scorer
from .dqn import epsilon
from .phase3 import configure, load_state, read, save_model, verified_checkpoint
from .phase90 import fingerprint, same_state
from .phase101 import episode
from .progress import Progress
from .protocol import load_protocol
from .training import memory, resources, write_json

ROOT = Path("outputs/phase10_3")
PUBLIC = Path("docs/phase10_3-results")
PLAN = read(Path(__file__).with_name("configs")/"phase103.json")
NAMES = PLAN["seeds"]
START, STOP = PLAN["start"], PLAN["stop"]
BUDGET = STOP-START
PERIOD = PLAN["model_interval"]
STEPS = range(START+PERIOD,STOP+1,PERIOD)


def guard(p, extra=0, *, sample=memory, pause=sleep):
    """Wait before the next operation. Sample while idle and require sustained recovery."""
    threshold = PLAN["reserve_mib"]+PLAN["early_mib"]+extra
    before = p.state.copy()
    waiting = False
    recovered = 0
    low = float("inf")
    while True:
        reading = sample()
        free = reading["commit_free_mib"]
        low = min(low,free)
        now = time()
        if waiting or free<threshold or now-getattr(p,"last_record",0)>=PLAN["sample_seconds"]:
            with (p.folder/"commit.csv").open("a",encoding="ascii") as fp:
                fp.write(f"{now:.3f},{p.state['stage']},{free:.3f},{threshold},{reading['rss_mib']:.2f}\n")
            p.last_record = now
            p.update(commit_free_mib=free)
        if not waiting and free>=threshold:
            return low
        resume = threshold+PLAN["recovery_mib"]
        if not waiting:
            p.wait("コミット安全余裕の不足・処理を保留",f"残量 {resume} MiB 以上を3回連続確認")
            waiting = True
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        recovered = recovered+1 if free>=resume else 0
        if recovered>=PLAN["recovery_samples"]:
            p.stage(before["stage"],detail=before.get("detail"))
            return low
        pause(PLAN["sample_seconds"])


def replace_result(src,dest):
    """Retry transient Windows share violations without repeating the episode."""
    for attempt in range(12):
        try:
            src.replace(dest)
            return
        except PermissionError:
            if attempt==11:
                raise
            sleep(min(2.,.05*2**attempt))


def partial_result(part,seeds):
    current = read(part) if part.exists() else dict(rows=[],seconds=0.)
    tmp = part.with_suffix(".tmp")
    if tmp.exists():
        try:
            pending = read(tmp)
        except json.JSONDecodeError:
            return current
        rows = pending["rows"]
        if (len(rows)==len(current["rows"])+1 and rows[:-1]==current["rows"]
                and [r["seed"] for r in rows]==seeds[:len(rows)]
                and len(rows[-1]["actions"])==rows[-1]["steps"]):
            replace_result(tmp,part)
            return pending
        raise ValueError("Inconsistent evaluation cursor")
    return current


class Extension:
    """A fixed 1M extension. Only paths, plan and stop counters vary between phases."""

    def __init__(self, root, plan, previous, *, method="AS1"):
        if method not in old.CHANNELS or plan.get("method","AS1") != method:
            raise ValueError("Extension method mismatch")
        self.method = method
        self.channels = old.CHANNELS[method]
        self.parameters = {"AS1":244097, "AS2":244385}[method]
        if plan["seeds"] != {method+"-"+k:v for k,v in old.SEEDS.items()}:
            raise ValueError("Invalid family or training seeds")
        if previous is not old and previous.PLAN["seeds"] != plan["seeds"]:
            raise ValueError("Source family mismatch")
        self.root, self.plan, self.previous = root, plan, previous
        self.source = previous.ROOT
        self.origin = old.LIMIT if previous is old else previous.STOP
        self.names = plan["seeds"]
        self.start, self.stop = plan["start"], plan["stop"]
        self.period = plan["model_interval"]
        self.budget = self.stop - self.start
        self.steps = range(self.start+self.period, self.stop+1, self.period)
        assert self.start == self.origin and self.budget == 1_000_000
        assert self.period == 100_000 and plan["checkpoint_interval"] == 10_000
        assert all(plan[k] == PLAN[k] for k in ("save_mib","early_mib","reserve_mib",
                   "recovery_mib","recovery_samples","sample_seconds","additional"))

    def validate(self,name,config,network):
        if name not in self.names or config!=old.config(name) or config["method"]!=self.method:
            raise ValueError("Afterstate identity mismatch")
        if (network[0].in_channels!=self.channels or
                sum(x.numel() for x in network.parameters())!=self.parameters):
            raise ValueError("Afterstate architecture mismatch")

    def checkpoint(self,name,step):
        if name not in self.names or not self.start<=step<=self.stop:
            raise ValueError("Invalid extension source")
        return (self.source if step==self.start else self.root)/name/"checkpoints"/f"step-{step:07d}.pt"


    def load(self,name,step):
        if name not in self.names:
            raise ValueError(name)
        if step<=self.start:
            model = self.previous.load(name,step)
            self.validate(name,old.config(name),model)
            return model
        if step not in self.steps:
            raise ValueError(step)
        saved = load_state(self.root/name/"models"/f"model-{step:07d}.pt")
        assert (saved["name"],saved["seed"],saved["transition"],saved["config"])==(
            name,self.names[name],step,old.config(name))
        model = old.cnn_network(saved["config"])
        model.load_state_dict(saved["online"])
        self.validate(name,saved["config"],model)
        return model.cuda().eval().requires_grad_(False)


    def design(self):
        prior = read(self.source/"design.json")
        protocol = load_protocol()
        assert prior["protocol"]==protocol.settings and prior["plan"]==self.previous.PLAN
        assert self.names=={self.method+"-"+k:v for k,v in old.SEEDS.items()}
        assert self.budget*len(self.names)==self.plan["additional"] and self.origin==self.start
        for key,split in (("development","development"),("fixed","comparison")):
            s = protocol.seeds(split)
            assert [s[0],s[-1]]==self.plan[key]
        sources = {}
        for name in self.names:
            path = self.checkpoint(name,self.start)
            cfg = old.config(name)
            expected = prior["settings"][name] if self.previous is old else prior["sources"][name]["config"]
            assert cfg==expected and cfg["steps"]==old.LIMIT
            assert epsilon(self.start,cfg)==epsilon(self.stop,cfg)==.05
            assert read(self.source/name/"verified.json")["exact"]
            if self.method=="AS2" and self.previous is not old:
                # Phase 10.7 verifies all four frozen policies, per budget.
                audit=read(self.source/f"{self.start//1000000}M"/name/"reproduced.json")
                assert audit["verified"] and audit["episodes"]==400
            else:
                assert read(self.source/name/"reproduced.json")["exact"]
            sources[name] = dict(path=str(path),sha256=fingerprint(path),config=cfg,
                                 model_sha256=fingerprint(self.source/name/"models"/f"model-{self.start:07d}.pt"))
        return dict(plan=self.plan,protocol=protocol.settings,sources=sources,device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__),counterfactual=self.plan.get("branch",old.PLAN["counterfactual"]))


    @contextmanager
    def restore(self,p,name,step):
        path = self.checkpoint(name,step)
        guard(p,1024)
        t = old.trainer(name)
        try:
            t.restore(path)
            self.validate(name,t.config,t.online)
            self.validate(name,t.config,t.target)
            if t.channels!=self.channels or t.seed!=self.names[name]:
                raise ValueError("Restored trainer mismatch")
            assert t.steps==step and t.attempts==1+(step-10000)//4
            assert t.attempts==t.updates+t.skipped and t.config==old.config(name)
            yield t
        finally:
            t.env.close()


    def exact(self,p,t,path):
        guard(p,self.plan["save_mib"])
        with TemporaryDirectory(dir=self.root) as tmp:
            scratch = Path(tmp)/"roundtrip.pt"
            t.save(scratch)
            same_state(load_state(scratch),load_state(path))


    def preflight(self,p):
        p.stage("test",total_trials=5,total_transitions=self.plan["additional"],
                total_evaluations=self.plan.get("evaluations",3000),method=self.method+" DDQN",
                detail="元設定・復元元と評価条件を照合")
        spec = self.design()
        path = self.root/"design.json"
        if path.exists():
            assert read(path)==spec
        else:
            write_json(path,spec)
        for name,seed in self.names.items():
            folder = self.root/name
            folder.mkdir(exist_ok=True)
            if (folder/"restored.json").exists():
                continue
            p.stage("test",trial=name,seed=seed,detail=f"{self.start//10000}万 復元・再保存照合と独立した短時間延長試験")
            with self.restore(p,name,self.start) as t:
                self.exact(p,t,self.checkpoint(name,self.start))
                former = read(self.source/name/"finished.json")
                assert all(former[k]==v for k,v in t.checkpoint_extra().items())
                assert former["updates"]==t.updates==1+(self.start-10000)//4
                assert sum(x.numel() for x in t.online.parameters())==self.parameters
                torch.testing.assert_close(t.online.state_dict(),load_state(self.source/name/"models"/f"model-{self.start:07d}.pt")["online"],
                                           check_device=False,atol=0,rtol=0)
                g = t.env.unwrapped._game
                log = dict(name=name,step=t.steps,updates=t.updates,episode_seed=t.episode_seed,
                           game=g.info(),inference=3*t.greedy.calls,teacher=192*t.updates,
                           **t.checkpoint_extra())
                with OrderObservation(t.protocol.make_env()) as env:
                    obs,_ = env.reset(seed=t.episode_seed)
                    for a in t.actions:
                        obs = env.step(a)[0]
                    h = env.unwrapped._game
                    assert (g.info(),g.direction,g.snake,g.rng.bit_generator.state)==(
                        h.info(),h.direction,h.snake,h.rng.bit_generator.state)
                    np.testing.assert_array_equal(t.obs,obs)
                guard(p,512)
                start = perf_counter()
                t.advance(self.start+500)
                assert t.updates==1+(self.start+500-10000)//4
                write_json(folder/"restored.json",dict(log,exact=True,probe_s=perf_counter()-start))
                print(name,"restored",flush=True)
            del t


    def evaluate(self,p,name,step,offset,model,verify=False):
        dev = step!=0
        path = self.root/name/(f"dev-{step}.json" if dev else "fixed.json")
        label = "開発" if dev else "固定再現" if verify else "固定"
        dest = path.with_name("reproduced.json") if verify else path
        seeds = list(load_protocol().seeds("development" if dev else "comparison"))
        if not dest.exists():
            p.stage("test" if verify else "evaluation",trial=name,seed=self.names[name],evaluated=offset,
                    detail=f"{name} {label} {step or self.stop:,}")
            guard(p,768)
            reference = read(path)["rows"] if verify else None
            scorer = Scorer(model,"cuda")
            part = dest.with_suffix(".partial.json")
            current = partial_result(part,seeds)
            rows = current["rows"]
            assert [r["seed"] for r in rows]==seeds[:len(rows)]
            if verify:
                assert reference[:len(rows)]==rows
            else:
                p.update(evaluated=offset+len(rows))
            with OrderObservation(load_protocol().make_env()) as env:
                for seed in seeds[len(rows):]:
                    guard(p,256)
                    start = perf_counter()
                    r,_ = episode(env,seed,scorer)
                    current["seconds"] += perf_counter()-start
                    if verify:
                        assert r==reference[len(rows)],(name,seed)
                    else:
                        p.evaluation(r["food_eaten"])
                    rows.append(r)
                    tmp = part.with_suffix(".tmp")
                    tmp.write_text(json.dumps(current,allow_nan=False),encoding="utf8")
                    replace_result(tmp,part)
                    p.update(detail=f"{name} {label} {len(rows)}/{len(seeds)}")
            if verify:
                write_json(dest,dict(exact=True,n=len(rows),seconds=current["seconds"]))
            else:
                replace_result(part,dest)
            if verify:
                part.unlink(missing_ok=True)
        rows = read(path)["rows"]
        assert [r["seed"] for r in rows]==seeds
        score = sum(r["food_eaten"] for r in rows)/len(rows)
        if not verify:
            p.update(evaluated=offset+len(rows),score=score,latest_score=score)
        print(name,label,step or self.stop,score,flush=True)
        return score

    def counters(self,i,step):
        assert 0<=i<len(self.names) and self.start<=step<=self.stop
        return dict(done_trials=i,trial_steps=step-self.start,trial_total=self.budget,cumulative=step,
                    transitions=i*self.budget+step-self.start)


    def train_one(self,p,name,i):
        folder = self.root/name
        checkpoints = folder/"checkpoints"
        previous = sorted(checkpoints.glob("step-*.json"))
        step = read(previous[-1])["step"] if previous else self.start
        p.stage("test",trial=name,seed=self.names[name],method=self.method+" DDQN",checkpoint=str(self.checkpoint(name,step)),
                detail=f"完全復元 {step:,}",**self.counters(i,step))
        earlier = sum(read(self.root/n/"finished.json")["seconds"] for n in list(self.names)[:i])
        total = 0.
        for s in range(self.start+10000,step+1,10000):
            path = folder/f"log-{s}.json"
            if not path.exists():
                write_json(path,dict(read(self.checkpoint(name,s).with_suffix(".json")),save_s=None))
            total += read(path)["seconds"]
        with self.restore(p,name,step) as t:
            if step in self.steps:
                self.evaluate(p,name,step,500*i+50*(self.steps.index(step)),t.online)
            while t.steps<self.stop:
                p.stage("training",updates=t.updates,detail=f"{name} 累計{t.steps:,}",
                        evaluated=i*500+50*((t.steps-self.start)//self.period),**self.counters(i,t.steps))
                elapsed = 0.
                minimum = float("inf")
                episodes,metrics = [],[]
                prev = t.checkpoint_extra()
                for chunk in range(40):
                    minimum = min(minimum,guard(p,256))
                    before = perf_counter()
                    done,loss = t.advance(t.steps+250)
                    elapsed += perf_counter()-before
                    episodes.extend(done)
                    metrics.extend(r for r in loss if r is not None)
                    c = self.counters(i,t.steps)
                    speed = (chunk+1)*250/elapsed
                    avg = c["transitions"]/(earlier+total+elapsed)
                    eta = ((self.plan["additional"]-c["transitions"])*(1/avg+.00015)
                           + self.plan.get("post_train_eta_s",0))
                    inf,teach = 3*t.greedy.calls,192*t.updates
                    latest = p.state.get("latest_score")
                    label = "—" if latest is None else f"{latest:.2f}"
                    p.update(**c,updates=t.updates,speed=speed,average_speed=avg,remaining_s=eta,
                             inference_candidates=inf,teacher_candidates=teach,
                             detail=f"累計{t.steps:,} 平均{avg:.0f}/秒 推論{inf:,} 教師{teach:,} 開発{label}")
                step = t.steps
                total += elapsed
                assert t.attempts==1+(step-10000)//4 and epsilon(step,t.config)==.05
                p.stage("saving",detail=f"{name} {step:,} 完全保存・読戻し")
                minimum = min(minimum,guard(p,self.plan["save_mib"]))
                loss,u,grad = np.mean(metrics,axis=0).tolist()
                log = dict(name=name,step=step,updates=t.updates,epsilon=.05,seconds=elapsed,speed=10000/elapsed,
                           greedy=t.greedy.calls-prev["calls"],valid=t.valid-prev["valid"],
                           attempts=t.attempts-prev["attempts"],skipped=t.skipped-prev["skipped"],
                           loss=loss,prediction=u,grad=grad,min_commit_mib=minimum,**resources("cuda"))
                write_json(folder/f"train-{step}.json",episodes)
                before = perf_counter()
                if step in self.steps:
                    save_model(folder/"models",name,step,self.names[name],t.config,t.online)
                verified_checkpoint(t,checkpoints,log)
                log["save_s"] = perf_counter()-before
                write_json(folder/f"log-{step}.json",log)
                p.update(checkpoint=str(self.checkpoint(name,step)))
                if step in self.steps:
                    self.evaluate(p,name,step,500*i+50*self.steps.index(step),t.online)
            assert t.steps==self.stop and t.updates+t.skipped==1+(self.stop-10000)//4
            write_json(folder/"finished.json",dict(steps=t.steps,seconds=total,updates=t.updates,
                                                   end=time(),**t.checkpoint_extra()))
            p.update(done_trials=i+1)


    def train(self,p):
        self.preflight(p)
        if not (self.root/"start.json").exists():
            write_json(self.root/"start.json",dict(start=time()))
        for i,name in enumerate(self.names):
            if not (self.root/name/"finished.json").exists():
                self.train_one(p,name,i)
            assert read(self.root/name/"finished.json")["steps"]==self.stop
        p.stage("trained",detail="500万追加・開発2,500件完了",transitions=5000000,trial_steps=self.budget,
                done_trials=5,evaluated=2500)


    def verify(self,p):
        for name,seed in self.names.items():
            folder = self.root/name
            if (folder/"verified.json").exists():
                continue
            p.stage("test",trial=name,seed=seed,detail=f"{self.stop//10000-1}万→{self.stop//10000}万 再計算・全モデル読込")
            with self.restore(p,name,self.stop-10000) as t:
                rows = []
                for _ in range(40):
                    guard(p,256)
                    rows.extend(t.advance(t.steps+250)[0])
                assert rows==read(folder/f"train-{self.stop}.json")
                self.exact(p,t,self.checkpoint(name,self.stop))
                with self.restore(p,name,self.stop) as second:
                    np.testing.assert_array_equal(t.obs,second.obs)
                    g,h = t.env.unwrapped._game,second.env.unwrapped._game
                    assert (g.info(),g.snake,g.direction,g.rng.bit_generator.state)==(
                        h.info(),h.snake,h.direction,h.rng.bit_generator.state)
                for step in self.steps:
                    net = self.load(name,step)
                torch.testing.assert_close(t.online.state_dict(),net.state_dict(),atol=0,rtol=0)
                write_json(folder/"verified.json",dict(start=self.stop-10000,end=self.stop,exact=True,models=list(self.steps)))
                print(name,"exact",flush=True)


    def fixed(self,p):
        for verify_only in (False,True):
            for i,name in enumerate(self.names):
                assert read(self.root/name/"verified.json")["exact"]
                guard(p,768)
                self.evaluate(p,name,0,3000 if verify_only else 2500+100*i,self.load(name,self.stop),verify_only)
        p.update(evaluated=3000)


RUN = Extension(ROOT, PLAN, old)
checkpoint, counters, load = RUN.checkpoint, RUN.counters, RUN.load
train, verify, fixed = RUN.train, RUN.verify, RUN.fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=["train","verify","fixed","analysis","report","replay"])
    args = parser.parse_args()
    with Progress(ROOT,"10.3",resume=(ROOT/"status.json").exists()) as p:
        guard(p,3200)
        with configure("cuda",1):
            for stage in args.stages:
                if stage in ("train","verify","fixed"):
                    {"train":train,"verify":verify,"fixed":fixed}[stage](p)
                else:
                    from . import phase103_analysis
                    getattr(phase103_analysis,stage)(p)


if __name__=="__main__":
    main()
