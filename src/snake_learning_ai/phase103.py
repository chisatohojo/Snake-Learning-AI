"""Continue AS1 only. Training identity and the external stopping point are independent."""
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


def checkpoint(name,step):
    if name not in NAMES or not START<=step<=STOP:
        raise ValueError("Invalid extension source")
    return (old.ROOT if step==START else ROOT)/name/"checkpoints"/f"step-{step:07d}.pt"


def load(name,step):
    if name not in NAMES:
        raise ValueError(name)
    if step<=START:
        return old.load(name,step)
    if step not in STEPS:
        raise ValueError(step)
    saved = load_state(ROOT/name/"models"/f"model-{step:07d}.pt")
    assert (saved["name"],saved["seed"],saved["transition"],saved["config"])==(
        name,NAMES[name],step,old.config(name))
    model = old.cnn_network(saved["config"])
    model.load_state_dict(saved["online"])
    return model.cuda().eval().requires_grad_(False)


def design():
    prior = read(old.ROOT/"design.json")
    protocol = load_protocol()
    assert prior["protocol"]==protocol.settings and prior["plan"]==old.PLAN
    assert NAMES=={"AS1-"+k:v for k,v in old.SEEDS.items()}
    assert BUDGET*len(NAMES)==PLAN["additional"] and old.LIMIT==START
    for key,split in (("development","development"),("fixed","comparison")):
        s = protocol.seeds(split)
        assert [s[0],s[-1]]==PLAN[key]
    sources = {}
    for name in NAMES:
        path = checkpoint(name,START)
        cfg = old.config(name)
        assert cfg==prior["settings"][name] and cfg["steps"]==START
        assert epsilon(START,cfg)==epsilon(STOP,cfg)==.05
        assert read(old.ROOT/name/"verified.json")["exact"]
        assert read(old.ROOT/name/"reproduced.json")["exact"]
        sources[name] = dict(path=str(path),sha256=fingerprint(path),config=cfg,
                             model_sha256=fingerprint(old.model_path(name,START)))
    return dict(plan=PLAN,protocol=protocol.settings,sources=sources,device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),counterfactual=old.PLAN["counterfactual"])


@contextmanager
def restore(p,name,step):
    guard(p,1024)
    t = old.trainer(name)
    try:
        t.restore(checkpoint(name,step))
        assert t.steps==step and t.attempts==1+(step-10000)//4
        assert t.attempts==t.updates+t.skipped and t.config==old.config(name)
        yield t
    finally:
        t.env.close()


def exact(p,t,path):
    guard(p,PLAN["save_mib"])
    with TemporaryDirectory(dir=ROOT) as tmp:
        scratch = Path(tmp)/"roundtrip.pt"
        t.save(scratch)
        same_state(load_state(scratch),load_state(path))


def preflight(p):
    p.stage("test",total_trials=5,total_transitions=PLAN["additional"],total_evaluations=3000,
            detail="元設定・復元元と評価条件を照合")
    spec = design()
    path = ROOT/"design.json"
    if path.exists():
        assert read(path)==spec
    else:
        write_json(path,spec)
    for name,seed in NAMES.items():
        folder = ROOT/name
        folder.mkdir(exist_ok=True)
        if (folder/"restored.json").exists():
            continue
        p.stage("test",trial=name,seed=seed,detail="100万 復元・再保存照合と独立した短時間延長試験")
        with restore(p,name,START) as t:
            exact(p,t,checkpoint(name,START))
            former = read(old.ROOT/name/"finished.json")
            assert all(former[k]==v for k,v in t.checkpoint_extra().items())
            assert former["updates"]==t.updates==247501
            assert sum(x.numel() for x in t.online.parameters())==244097
            torch.testing.assert_close(t.online.state_dict(),load_state(old.model_path(name,START))["online"],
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
            t.advance(START+500)
            assert t.updates==247626
            write_json(folder/"restored.json",dict(log,exact=True,probe_s=perf_counter()-start))
            print(name,"restored",flush=True)
        del t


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


def evaluate(p,name,step,offset,model,verify=False):
    dev = step!=0
    path = ROOT/name/(f"dev-{step}.json" if dev else "fixed.json")
    label = "開発" if dev else "固定再現" if verify else "固定"
    dest = path.with_name("reproduced.json") if verify else path
    seeds = list(load_protocol().seeds("development" if dev else "comparison"))
    if not dest.exists():
        p.stage("test" if verify else "evaluation",trial=name,seed=NAMES[name],evaluated=offset,
                detail=f"{name} {label} {step or STOP:,}")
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
    print(name,label,step or STOP,score,flush=True)
    return score

def counters(i,step):
    assert 0<=i<len(NAMES) and START<=step<=STOP
    return dict(done_trials=i,trial_steps=step-START,trial_total=BUDGET,cumulative=step,
                transitions=i*BUDGET+step-START)


def train_one(p,name,i):
    folder = ROOT/name
    checkpoints = folder/"checkpoints"
    previous = sorted(checkpoints.glob("step-*.json"))
    step = read(previous[-1])["step"] if previous else START
    p.stage("test",trial=name,seed=NAMES[name],method="AS1 DDQN",checkpoint=str(checkpoint(name,step)),
            detail=f"完全復元 {step:,}",**counters(i,step))
    earlier = sum(read(ROOT/n/"finished.json")["seconds"] for n in list(NAMES)[:i])
    total = 0.
    for s in range(START+10000,step+1,10000):
        path = folder/f"log-{s}.json"
        if not path.exists():
            write_json(path,dict(read(checkpoint(name,s).with_suffix(".json")),save_s=None))
        total += read(path)["seconds"]
    with restore(p,name,step) as t:
        if step in STEPS:
            evaluate(p,name,step,500*i+50*(STEPS.index(step)),t.online)
        while t.steps<STOP:
            p.stage("training",updates=t.updates,detail=f"{name} 累計{t.steps:,}",
                    evaluated=i*500+50*((t.steps-START)//PERIOD),**counters(i,t.steps))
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
                c = counters(i,t.steps)
                speed = (chunk+1)*250/elapsed
                avg = c["transitions"]/(earlier+total+elapsed)
                eta = (PLAN["additional"]-c["transitions"])*(1/avg+.00015)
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
            minimum = min(minimum,guard(p,PLAN["save_mib"]))
            loss,u,grad = np.mean(metrics,axis=0).tolist()
            log = dict(name=name,step=step,updates=t.updates,epsilon=.05,seconds=elapsed,speed=10000/elapsed,
                       greedy=t.greedy.calls-prev["calls"],valid=t.valid-prev["valid"],
                       attempts=t.attempts-prev["attempts"],skipped=t.skipped-prev["skipped"],
                       loss=loss,prediction=u,grad=grad,min_commit_mib=minimum,**resources("cuda"))
            write_json(folder/f"train-{step}.json",episodes)
            before = perf_counter()
            if step in STEPS:
                save_model(folder/"models",name,step,NAMES[name],t.config,t.online)
            verified_checkpoint(t,checkpoints,log)
            log["save_s"] = perf_counter()-before
            write_json(folder/f"log-{step}.json",log)
            p.update(checkpoint=str(checkpoint(name,step)))
            if step in STEPS:
                evaluate(p,name,step,500*i+50*STEPS.index(step),t.online)
        assert t.steps==STOP and t.updates+t.skipped==497501
        write_json(folder/"finished.json",dict(steps=t.steps,seconds=total,updates=t.updates,
                                               end=time(),**t.checkpoint_extra()))
        p.update(done_trials=i+1)


def train(p):
    preflight(p)
    if not (ROOT/"start.json").exists():
        write_json(ROOT/"start.json",dict(start=time()))
    for i,name in enumerate(NAMES):
        if not (ROOT/name/"finished.json").exists():
            train_one(p,name,i)
        assert read(ROOT/name/"finished.json")["steps"]==STOP
    p.stage("trained",detail="500万追加・開発2,500件完了",transitions=5000000,trial_steps=BUDGET,
            done_trials=5,evaluated=2500)


def verify(p):
    for name,seed in NAMES.items():
        folder = ROOT/name
        if (folder/"verified.json").exists():
            continue
        p.stage("test",trial=name,seed=seed,detail="199万→200万 再計算・全モデル読込")
        with restore(p,name,STOP-10000) as t:
            rows = []
            for _ in range(40):
                guard(p,256)
                rows.extend(t.advance(t.steps+250)[0])
            assert rows==read(folder/f"train-{STOP}.json")
            exact(p,t,checkpoint(name,STOP))
            with restore(p,name,STOP) as second:
                np.testing.assert_array_equal(t.obs,second.obs)
                g,h = t.env.unwrapped._game,second.env.unwrapped._game
                assert (g.info(),g.snake,g.direction,g.rng.bit_generator.state)==(
                    h.info(),h.snake,h.direction,h.rng.bit_generator.state)
            for step in STEPS:
                net = load(name,step)
            torch.testing.assert_close(t.online.state_dict(),net.state_dict(),atol=0,rtol=0)
            write_json(folder/"verified.json",dict(start=STOP-10000,end=STOP,exact=True,models=list(STEPS)))
            print(name,"exact",flush=True)


def fixed(p):
    for verify_only in (False,True):
        for i,name in enumerate(NAMES):
            assert read(ROOT/name/"verified.json")["exact"]
            guard(p,768)
            evaluate(p,name,0,3000 if verify_only else 2500+100*i,load(name,STOP),verify_only)
    p.update(evaluated=3000)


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
