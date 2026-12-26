"""Validate exported tables, episode playback and the interactive controls in Edge."""
import json,csv,tempfile,subprocess
import numpy as np
from pathlib import Path
from PIL import Image
from snake_learning_ai.phase120_data import GameConfig,SnakeGame,read
from .phase1210 import guarded,ROOT,PUBLIC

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
   if(window.gc)window.gc()
   if(el("asBoards").textContent.includes("undefined")||!el("asBoards").textContent.includes("%"))throw Error("annotation")
  }
  if(clip.frames.map(t=>t.key).join()!=="K2,W0,W1,W2,W3,B2"||clip.frames.slice(1,5).some(t=>t.mode!==m||t.stage!==+v))throw Error("tracks")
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
document.title="Phase1210Passed"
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
 document.title="Phase1210Passed"
}catch(e){document.title="ERROR "+e.stack}
$('data').remove();document.currentScript.remove()
"""
        script = "function select(){}\n"+script
    test=ROOT/"qa.html"
    test.write_text(html.replace("select()\n</script>","select()\n"+script+"\n</script>"),encoding="utf8")
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as profile:
        result=subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe","--headless","--js-flags=--expose-gc","--disable-gpu","--no-first-run","--user-data-dir="+str(Path(profile).resolve()),"--disable-background-networking","--dump-dom",test.resolve().as_uri()],capture_output=True,timeout=640,creationflags=subprocess.CREATE_NO_WINDOW)
        assert b"<title>Phase1210Passed</title>" in result.stdout,result.stdout[:720]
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
    releases = []
    with (ROOT/"workers.csv").open() as f:
        for stage,t,before,after,code in csv.reader(f):
            releases.append(dict(stage=stage,ended=float(t),before_mib=float(before),
                                 after_mib=float(after),exitcode=int(code)))
    dips = []
    with (ROOT/"telemetry.csv").open() as f:
        for stage,t,free,alarm,delta in csv.reader(f):
            if float(free)<4096:
                dips.append(dict(stage=stage,observed=float(t),free_mib=float(free),
                                 alarm_mib=float(alarm),drop_mib=float(delta)))
    profile = read(PUBLIC/"profile.json") if (PUBLIC/"profile.json").exists() else []
    if (ROOT/"profile.csv").exists():
        with (ROOT/"profile.csv").open() as f:
            for _,t,mark,free,private,rss,gpu in csv.reader(f):
                profile.append(dict(mark=mark,observed=float(t),free_mib=float(free),
                                    private_mib=float(private),rss_mib=float(rss),reserved_mib=float(gpu)))
        profile = list({(r["observed"],r["mark"]):r for r in profile}.values())
    staging = ROOT/"resource_tables"
    staging.mkdir(exist_ok=True)
    for name,rows in (("memory",stats),("pauses",waits),("monitoring",monitoring),("resumes",recovered),
                      ("worker_exits",releases),("dips",dips),("profile",profile)):
        if rows:
            write_table(staging/name,rows)
            for suffix in (".csv",".json"):
                replace_result(staging/(name+suffix),PUBLIC/(name+suffix))


def check_draws(p):
    from .phase1210_run import (rows,table,digest,LABELS,bc,NEW,cp,train,partition)
    from .phase1210_mix import OFFSET,TRAIN,spatial,materialize,segments,collection
    assert not set(NEW)&(set(bc.DEV)|set(bc.FIXED))
    assert len(rows("verified"))==15 and all(x["exact"] for x in rows("verified"))
    learned = rows("learning")
    assert len(learned)==len(rows("development"))==45
    assert sum(x["samples"] for x in learned)==47185920
    assert sum(x["updates"] for x in learned)==184320
    assert len(rows("recheck"))==85 and len(rows("trials"))==120
    keys = bc.dataset(bc.TRAIN)[0]["key"].copy()
    audit = []
    p.stage("test",detail="全45抽出列の再構築",evaluated=0,total_evaluations=45)
    for i,l in enumerate(LABELS):
        n,j = [len(y) for _,(y,_) in segments("W1-"+l,3)]
        for r in range(1,4):
            allowed = set(partition()["train"][3072*i:3072*i+1024*r])
            for m in ("W1","W2","W3"):
                guarded(p,384)
                name = m+"-"+l
                rec = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
                idx,y,b = materialize(name,r)
                assert (digest(idx),digest(y),digest(b))==(rec["draws"],rec["labels"],rec["bodies"])
                assert (y["outcome"]==0).all()
                assert set(y[n+j:]["seed"])<=allowed and not set(y[:n+j]["seed"])&allowed
                if m=="W1":
                    first = idx
                if m=="W2":
                    twin = idx
                if m=="W3" and r==1:
                    assert np.array_equal(twin,idx)
                    a,z = (bc.load(cp(t+"-"+l,r)) for t in ("W2","W3"))
                    bc.match({k:a[k] for k in train.STATE},{k:z[k] for k in train.STATE})
                    del a,z
                assert idx.shape==(4096,256) and np.array_equal(idx[:,:252],first[:,:252])
                offsets = [0,OFFSET,OFFSET+n,OFFSET+n+j]
                for k,(start,end) in enumerate(((0,240),(240,248),(248,256 if m=="W1" else 252),(252,256))):
                    if k==3 and m=="W1":
                        break
                    low,high = offsets[k],(TRAIN,OFFSET+n,OFFSET+n+j,OFFSET+len(y))[k]
                    assert idx[:,start:end].min()>=low and idx[:,start:end].max()<high
                key = np.concatenate([keys,np.zeros(OFFSET-TRAIN,np.int64),spatial(y,b)])
                assert (np.diff(np.sort(key[idx],axis=1),axis=1)!=0).all()
                peak = int(np.bincount(idx.ravel()).max())
                assert peak<=8
                audit.append(dict(name=name,round=r,rows=len(y),max_row=peak,batches=len(idx),verified=True))
                p.update(evaluated=len(audit),detail=f"{name} R{r} 学習データ照合")
                del key,y,b
    table("audit",audit)


def check_branches(p,directory):
    from .phase128_branch import restore,metrics,masks
    from .phase1210_branch import shared_cases,original
    html = (directory/"branches.html").read_text(encoding="utf8")
    cases = json.loads(html.split('id="data">')[1].split('</script>')[0])
    games = {x["seed"]:x for f in (shared_cases,original) for x,_ in f()}
    assert len(games)==400
    for name,seed,_,group in cases:
        guarded(p,0)
        row = games[seed]
        assert [x["action"] for x in group]==[group[0]["student"],group[3]["student"]]*2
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


def qa(p):
    p.stage("test",detail="CSV・JSON・全代表再生検証")
    resources()
    effect_charts()
    check_draws(p)
    for f in PUBLIC.glob("*.png"):
        with Image.open(f) as image:image.verify()
    for f in PUBLIC.glob("*.csv"):
        if f.with_suffix(".json").exists():
            with f.open(encoding="utf8") as fp:
                for raw,r in zip(csv.DictReader(fp),read(f.with_suffix(".json")),strict=True):
                    # Sparse counters omit undefined metrics in JSON. Their
                    # column in the union CSV header must still be blank.
                    assert r.keys()<=raw.keys(),f
                    assert raw=={k:"" if r.get(k) is None else str(r[k]) for k in raw},f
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
        # Isolate long games so Edge never holds all trajectories together.
        prefix,packed=html.split('id="data">',1)
        packed,suffix=packed.split("</script>",1)
        del html
        decoder=json.JSONDecoder()
        start=packed.index("[")+1
        while start<len(packed):
            start+=len(packed[start:start+80])-len(packed[start:start+80].lstrip())
            if packed[start]=="]":
                break
            clip,end=decoder.raw_decode(packed,start)
            del clip
            guarded(p,1120)
            edge(prefix+'id="data">['+packed[start:end]+']</script>'+suffix)
            start=end
            while start<len(packed) and packed[start] in " ,\r\n\t":
                start+=1
        del packed
        p.update(evaluated=i)
        guarded(p,1000)
        check_branches(p,directory)
    p.wait("再生確認完了","次の工程")


def effect_charts():
    from .phase1210_media import axes,figure,rows,label,bars
    fig,a,b = axes("平均得点の対応差と95%参考区間    |    新規200環境・M0")
    intervals = [x for x in rows("intervals") if x["metric"]=="score" and
                 x["mode"]=="M0" and x["split"]=="combined"]
    for ax,data,title in ((a,intervals,"5学習seed・3,125通り"),
            (b,[x for x in rows("crossed") if x["split"]=="combined"],"学習seed × 環境seed・50,000回")):
        ax.axvline(0,color="#aaa",lw=1)
        for j,x in enumerate(data):
            color = "#b04829" if not j else "#22657c"
            ax.plot([x["lower"],x["upper"]],[j,j],color=color,lw=2)
            ax.scatter([x["mean"]],[j],s=34,color=color)
        ax.set_yticks(range(len(data)),[x["comparison"] for x in data])
        ax.set_xlim(-3.5,4.5)
        ax.set_ylim(5.5,-.5)
        label(ax,title)
    figure(fig,"paired_scores")
    fig,a,b = axes("独立 U2 診断    |    W0からの判断変化・18,205盤面 × 5学習seed")
    data = [x for x in rows("correction") if x["source"]=="U2" and x["axis"]=="heldout_total" and x["band"]=="all"]
    for ax,key,title in ((a,"corrected","退路喪失から維持へ"),(b,"worse","退路維持から喪失へ")):
        bars(ax,["R1","R2","R3"],{m:[sum(x[key] for x in data if x["name"].startswith(m)
             and x["round"]==r) for r in (1,2,3)] for m in ("W1","W2","W3")},title)
    figure(fig,"changes")
