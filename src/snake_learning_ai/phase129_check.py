"""Validate exported tables, episode playback and the interactive controls in Edge."""
import json,csv,tempfile,subprocess
import numpy as np
from pathlib import Path
from PIL import Image
from snake_learning_ai.phase120_data import GameConfig,SnakeGame,read
from .phase129 import guarded,ROOT,PUBLIC

def edge(html,branches=False):
    script="""
try{
for(let i=0;i<clips.length;i++){
 el("clip").value=i;select()
 for(let v of ["1","2","3"]) for(let m of ["M0","M1","M2"]){
  el("asStep").value=v;el("asStep").onchange()
  el("spMode").value=m;el("spMode").onchange()
  if(el("asBoards").querySelectorAll("canvas").length!==6)throw Error("canvases")
  for(let n of ["0","12","24","-1"]){
   el("asModel").value=n;el("asModel").onchange()
   if(el("asBoards").textContent.includes("undefined")||!el("asBoards").textContent.includes("%"))throw Error("annotation")
  }
  if(clip.frames.map(t=>t.key).join()!=="K2,V0,V1,V2,V3,B2"||clip.frames.slice(1,5).some(t=>t.mode!==m||t.stage!==+v))throw Error("tracks")
  for(let [id,key] of [["asWall","wall"],["asFirstLoss","initialLoss"],["asRepeatLoss","again"],["asRecovered","recovered"]]){
    if(!el(id).disabled){el(id).click();if(!clip.frames.some(t=>t.frames[index]?.[key]))throw Error(id)}
  }
  if(!el("asDiff").disabled){
    el("asDiff").click()
    if(!clip.frames.some(t=>t.frames[index]?.lost))throw Error("loss")
  }
  if(!el("asFood").disabled){
    el("asFood").click()
    if(!clip.frames.some(t=>t.frames[index]?.crash))throw Error("crash")
  }
  jump(clip.steps-1)
  el("afterPlay").click();el("afterPlay").click()
 }
}
document.title="Phase129Passed"
}catch(e){document.title="ERROR "+e.stack}
el("data").remove();document.currentScript.remove()
"""
    if branches:
        html = html.replace("change()\n</script>","change()\nselect()\n</script>")
        script = """
try{
 for(let i of [0,data.length-1]){
  $('choose').value=i;change()
  if(document.querySelectorAll('canvas').length<2)throw Error("branch")
  $('cursor').value=$('cursor').max;draw()
  if($('cards').textContent.includes('undefined'))throw Error("result")
  $('reset').click();$('play').click();$('play').click()
 }
 document.title="Phase129Passed"
}catch(e){document.title="ERROR "+e.stack}
$('data').remove();document.currentScript.remove()
"""
        script = "function select(){}\n"+script
    test=ROOT/"qa.html"
    test.write_text(html.replace("select()\n</script>","select()\n"+script+"\n</script>"),encoding="utf8")
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as profile:
        result=subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe","--headless","--disable-gpu","--no-first-run","--user-data-dir="+str(Path(profile).resolve()),"--disable-background-networking","--dump-dom",test.resolve().as_uri()],capture_output=True,timeout=640,creationflags=subprocess.CREATE_NO_WINDOW)
        assert b"<title>Phase129Passed</title>" in result.stdout,result.stdout[:720]
    print("Edge OK")

def resources():
    from .comparison import write_table
    from .phase103 import replace_result
    samples = (ROOT/"commit.csv").read_text().splitlines()
    readings = [s.split(",") for s in samples]
    waits = []
    stats = []
    for stage in sorted({s[1] for s in readings}):
        data = [s for s in readings if s[1]==stage]
        low = min(data,key=lambda s:float(s[2]))
        stats.append(dict(stage=stage,n=len(data),min_free_mib=float(low[2]),
                    min_at_utc_epoch=float(low[0]),max_worker_rss_mib=max(float(s[4]) for s in data)))
    for s in (ROOT/"workers.csv").read_text().splitlines():
        stage,t,before,after,exitcode = s.split(",")
        if exitcode=="75":
            low = next(v for v in reversed(readings) if float(v[0])<=float(t))
            waits.append(dict(worker=stage,paused_at=float(t),free_mib=float(low[2]),
                         threshold_mib=float(low[3]),after_exit_mib=float(after)))
    monitoring = []
    for entry in (ROOT/"watchdog.csv").read_text().splitlines():
        stage,n,t,cpu,low,delta,exitcode = entry.split(",")
        monitoring.append(dict(stage=stage,probes=int(n),seconds=float(t),cpu_seconds=float(cpu),
            min_free_mib=float(low),drop_mib=float(delta),exitcode=int(exitcode)))
    recovered = []
    log = ROOT/"recovery.csv"
    if log.exists():
        for entry in log.read_text().splitlines():
            stage,start,end,required,free = entry.split(",")
            recovered.append(dict(stage=stage,waiting_at=float(start),resumed_at=float(end),
                             required_mib=float(required),free_mib=float(free)))
    for name,rows in (("memory",stats),("pauses",waits),("monitoring",monitoring),("resumes",recovered)):
        if rows:
            write_table(ROOT/name,rows)
            for suffix in (".csv",".json"):
                replace_result(ROOT/(name+suffix),PUBLIC/(name+suffix))


def check_draws(p):
    """Audit frozen indices from the raw per-round archives, independently of the planner."""
    from .phase129_run import (rows,table,digest,sha,LABELS,prev,bc,ALL,NEW)
    from .phase128_mix import OFFSET,spatial,TRAIN,pool
    from .phase129_plan import materialize
    assert not set(NEW)&(set(bc.DEV)|set(bc.FIXED))
    assert rows("design")["draws"]==sha(PUBLIC/"draws.json")
    assert len(rows("verified"))==15 and all(x["exact"] for x in rows("verified"))
    learned = [x for x in rows("learning") if not x["name"].startswith("V0")]
    assert len(rows("learning"))==len(rows("development"))==60 and len(learned)==45
    assert sum(x["samples"] for x in learned)==47185920
    assert sum(x["updates"] for x in learned)==184320
    assert len(rows("recheck"))==65 and len(rows("trials"))==80
    keys = bc.dataset(bc.TRAIN)[0]["key"].copy()
    audit = []
    p.stage("test",detail="全60抽出列の再構築",evaluated=0,total_evaluations=60)
    for l in LABELS:
        n = len(pool(l,3)[0])
        allowed = set()
        raw = []
        for r in range(1,4):
            root = prev.archive(f"U2-{l}-{r}")
            seeds = set(read(root/"seeds.json"))
            assert not seeds&allowed and len(seeds)==1024 and min(seeds)>=0 and max(seeds)<1000000
            allowed.update(seeds)
            with np.load(root/"labels.npz") as f:
                data = f["rows"]
                assert set(data["seed"])<=seeds
                raw.append(data[data["outcome"]==0])
            orig,y,b = materialize("U2-"+l,r)
            assert np.array_equal(y[n:],np.concatenate(raw))
            keys_by_id = np.concatenate([keys,np.zeros(OFFSET-TRAIN,np.int64),spatial(y,b)])
            assert np.all(y["outcome"]==0)
            prior = orig
            for m in ALL:
                guarded(p,384)
                name = m+"-"+l
                key = f"{name}-{r}"
                rec = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
                with np.load(ROOT/"draws"/(key+".npz")) as ar:
                    idx = ar["idx"]
                assert (digest(idx),digest(y),digest(b))==(rec["sha256"],rec["labels"],rec["body"])
                assert idx.shape==(4096,256) and np.array_equal(idx[:,:248],orig[:,:248])
                assert (idx[:,:240]<TRAIN).all() and (idx[:,240:]>=OFFSET).all()
                assert (idx[:,240:248]<OFFSET+n).all() and (idx[:,248:]>=OFFSET+n).all()
                assert not (np.diff(np.sort(keys_by_id[idx],axis=1),axis=1)==0).any()
                peak = int(np.bincount(idx.ravel()).max())
                assert peak<=8
                assert np.array_equal(idx[prior!=orig],prior[prior!=orig])
                z = y[idx[:,248:]-OFFSET]
                safe = (z["legal"]&(1<<z["student"]))>0
                keep = (z["tails"]&(1<<z["student"]))>0
                teacher = (z["tails"]&z["legal"]&(1<<z["act"]))>0
                focus = safe&~keep&teacher&(z["act"]!=z["student"])
                assert int(focus.sum())==rec["focus"]
                changed = idx[:,248:]!=orig[:,248:]
                assert focus[changed].all() and int(changed.sum())==rec["changed"]
                removed = y[orig[:,248:][changed]-OFFSET]
                assert (removed["student"]==removed["act"]).all()
                assert (removed["tails"]!=removed["legal"]).all()
                assert ((removed["tails"]&(1<<removed["act"]))>0).all()
                edges = [30,40,50,60,70,80]
                assert np.array_equal(np.digitize(removed["length"],edges),np.digitize(z["length"][changed],edges))
                audit.append(dict(name=name,round=r,rows=len(y),max_row=peak,batches=len(idx),
                                  target=int(focus.sum()),matched=int(changed.sum()),verified=True))
                prior = idx
                p.update(evaluated=len(audit),detail=key+" 学習データ照合")
            del y,b,keys_by_id
    table("audit",audit)


def check_branches(p,directory):
    from .phase128_branch import restore,metrics,masks
    from .phase129_run import path,bc
    html = (directory/"branches.html").read_text(encoding="utf8")
    cases = json.loads(html.split('id="data">')[1].split('</script>')[0])
    active = None
    for name,seed,_,group in cases:
        if active!=name:
            episodes = read(path("fixed",name,"M0"))["rows"]
            active = name
            guarded(p,0)
        row = episodes[seed-bc.FIXED.start]
        assert row["seed"]==seed
        assert {x["teacher"] for x in group}|{x["student"] for x in group} <= {x["action"] for x in group}
        for x in group:
            g = restore(row,x)
            for step,f in enumerate(x["frames"]):
                assert f["b"]==list(g.body) and f["f"]==g.food and not g.g.end_reason
                legal,tails = masks(g.body,g.g.direction,g.food,g.free)
                assert f["a"]==(np.argmax(f["p"]) if step else x["action"])
                assert f["path"]==bool(tails&(1<<f["a"])) and f["safe"]==bool(legal&(1<<f["a"]))
                g.advance("M0",np.eye(3)[f["a"]])
            assert len(x["frames"])==x["duration"]<=100
            assert (g.g.end_reason or "horizon")==x["end"]
            assert metrics(x)["gain"]==g.g.info()["food_eaten"]-x["length"]+3
    print("checked",len(cases),"interventions",flush=True)
    edge(html,True)


def summarize_recovery():
    """A path can be recovered only after losing it. Do not assign zeros to kept arms."""
    from collections import defaultdict
    from statistics import mean
    from .phase129_plan import rows,table
    groups = defaultdict(lambda:defaultdict(list))
    for row in rows("branches"):
        if row["recovered"] is not None:
            assert not row["kept"] and row["legal"]&(1<<row["action"])
            for kind,chosen in (("any_drop",True),("student_drop",row["student"]==row["action"])):
                if chosen:
                    groups[row["context"],row["model"][:2],kind][row["model"],row["seed"]].append(row)
    out = []
    for (context,method,kind),states in sorted(groups.items()):
        def average(key):
            return mean(mean(a[key] for a in arms) for arms in states.values())
        out.append(dict(context=context,method=method,kind=kind,states=len(states),
            branches=sum(map(len,states.values())),recovery=average("recovered"),
            self_collision=average("self_hit"),wall_collision=average("wall"),gain=average("gain")))
    table("recovery",out)


def qa(p):
    p.stage("test",detail="CSV・JSON・全代表再生検証")
    resources()
    check_draws(p)
    summarize_recovery()
    for f in PUBLIC.glob("*.png"):
        with Image.open(f) as image:image.verify()
    for f in PUBLIC.glob("*.csv"):
        if f.with_suffix(".json").exists():
            with f.open(encoding="utf8") as fp:
                for raw,r in zip(csv.DictReader(fp),read(f.with_suffix(".json")),strict=True):
                    assert raw=={k:"" if v is None else str(v) for k,v in r.items()},f
    p.update(evaluated=0,total_evaluations=2)
    for i,directory in enumerate((PUBLIC,ROOT/"detail"),1):
        guarded(p,1500)
        p.update(detail=f"{directory} 全トラックを再生")
        html=(directory/"viewer.html").read_text(encoding="utf8")
        tracks=0
        for c in json.loads(html.split('id="data">')[1].split("</script>")[0]):
            guarded(p,0)
            for r in c["frames"]:
                tracks+=1
                g=SnakeGame(GameConfig(),np.random.default_rng(c["seed"]))
                assert len(r["actions"])==r["steps"]==len(r["paths"])
                if r["key"]!="B2":
                    assert len(r["probabilities"])==r["steps"]
                    assert np.allclose(np.sum(r["probabilities"],axis=1),1)
                for a in r["actions"]:g.advance(int(a))
                assert g.end_reason==r["end"] and g.info()["food_eaten"]==r["score"]
        print(directory,tracks,flush=True)
        guarded(p,1500)
        edge(html)
        p.update(evaluated=i)
        del html
        guarded(p,1000)
        check_branches(p,directory)
    p.wait("再生確認完了","次の工程")
