"""Validate exported tables, episode playback and the interactive controls in Edge."""
import json,csv,tempfile,subprocess
import numpy as np
from pathlib import Path
from PIL import Image
from snake_learning_ai.phase120_data import Progress,guarded,GameConfig,SnakeGame,read
ROOT=Path('outputs/phase12_7')
PUBLIC=Path('docs/phase12_7-results')

def edge(html):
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
  if(clip.frames.map(t=>t.key).join()!=="K2,T0,T1,T2,T3,B2"||clip.frames.slice(1,5).some(t=>t.mode!==m||t.stage!==+v))throw Error("tracks")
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
document.title="Phase127Passed"
}catch(e){document.title="ERROR "+e.stack}
el("data").remove();document.currentScript.remove()
"""
    test=ROOT/"qa.html"
    test.write_text(html.replace("select()\n</script>","select()\n"+script+"\n</script>"),encoding="utf8")
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as profile:
        result=subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe","--headless","--disable-gpu","--no-first-run","--user-data-dir="+str(Path(profile).resolve()),"--disable-background-networking","--dump-dom",test.resolve().as_uri()],capture_output=True,timeout=640,creationflags=subprocess.CREATE_NO_WINDOW)
        assert b"<title>Phase127Passed</title>" in result.stdout,result.stdout[:720]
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
    for name,rows in (("memory",stats),("pauses",waits)):
        if rows:
            write_table(ROOT/name,rows)
            for suffix in (".csv",".json"):
                replace_result(ROOT/(name+suffix),PUBLIC/(name+suffix))


def synthesize():
    """Cross-link the actual 16-slot exposures, independent tasks and R3 outcomes."""
    from statistics import mean
    from .phase127_data import rows,table,ALL

    diag = [x for x in rows("diagnosis") if x["round"]==3 and x["axis"].startswith("heldout")]
    controls = [x for x in rows("controls") if x["subset"]=="heldout" and x["round"]==3]
    frequency = rows("frequency")
    valid = rows("forgetting")
    trials = rows("trials")
    report = []
    for x in trials:
        if x["mode"]!="M0":
            continue
        name = x["name"]
        split = x["split"]
        tag = dict(name=name,split=split,score=x["score"],early=x["under30"],
                   high_trap1k=x["high_trap1k"],high_repeat1k=x["high_repeat1k"])
        slots = [v for v in frequency if v["name"]==name]
        n = sum(v["n"] for v in slots)
        assert n==196608
        tag["high"] = sum(v["high"] for v in slots)
        tag["high_share"] = tag["high"]/n
        tag["student_disagreement"] = sum(v["disagree"] for v in slots)/n
        tag["full_validation"] = next(v["full_validation"] for v in valid if v["name"]==name and v["round"]==3)
        for axis,band,k in (("total","all","overall"),("total","mixed_safe","mixed"),
                            ("length","3","early3"),("event","first_loss","first"),("event","repeat_loss","repeat")):
            sub = [v for v in diag if v["name"]==name and v["source"]=="K2" and v["band"]==band
                   and (axis=="event" or v["axis"]=="heldout_"+axis)]
            assert len(sub)==1
            d = sub[0]
            tag[k+"_acc"] = d["accuracy"]
            tag[k+"_retention"] = d["retention"]
            tag[k+"_confidence"] = d["p_max"]
            tag[k+"_confident_error"] = d["confident_errors"]/d["n"]
        for v in controls:
            if v["name"]==name:
                tag["paired_"+v["source"]] = v["both_rate"]
        report.append(tag)
    table("linkage",report)

    def corr(part,k):
        a = np.array([x[k] for x in part])
        y = np.array([x["score"] for x in part])
        return float(np.corrcoef(a,y)[0,1]) if np.ptp(a) and np.ptp(y) else None

    links = []
    for split in ("fixed","new"):
        data = [x for x in report if x["split"]==split]
        for key in ("overall_acc","full_validation","high_share","repeat_retention","paired_original"):
            # Center each four-way comparison to remove initialization-specific level differences.
            differences = []
            for l in "ABCDE":
                sub = [x for x in data if x["name"].endswith(l)]
                for x in sub:
                    differences.append({k:x[k]-mean(v[k] for v in sub) for k in (key,"score")})
            links.append(dict(split=split,metric=key,models=len(data),pearson=corr(data,key),
                              within_seed=corr(differences,key)))
    table("descriptive_links",links)

    # Confirm that the addition is a replacement of four slots, and never
    # silently reuses rows from a later prefix or a different initial seed.
    from .phase127_data import ROOT
    from .phase127_mix import OFFSET,pool,fresh
    from .phase123_data import inputs
    from .phase125_run import digest
    history = rows("draws")
    counts = []
    width = rows('design')['width']
    for l in "ABCDE":
        for r in (1,2,3):
            y,b,_ = pool(l,r)
            states = set(inputs(y,b))
            sources = {}
            for m in ALL[1:]:
                name = m+"-"+l
                extra,body = fresh(name,r)
                with np.load(ROOT/"draws"/f"{name}-{r}.npz") as d:
                    idx = d["idx"]
                ref = next(row for row in history if row["name"]==name and row["round"]==r)
                assert digest(idx)==ref["draws"]
                col = idx[:,-width:].ravel()-OFFSET-len(y)
                assert col.min()>=0 and col.max()<len(extra) and np.bincount(col).max()<=8
                eligible = set(inputs(extra,body))
                # Later J2 archives can revisit earlier fresh observations.
                assert len(eligible)==len(extra)
                sources[m] = eligible
            counts.append(dict(trial=l,round=r,t1=len(sources["T1"]),t2=len(sources["T2"]),t3=len(sources["T3"]),
                               t12=len(sources["T1"]&sources["T2"]),t23=len(sources["T2"]&sources["T3"]),
                               t13=len(sources["T1"]&sources["T3"]),
                               **{m+"_J2":len(v&states) for m,v in sources.items()}))
    table("cross_source",counts)

def verify(p):
    p.stage("test",detail="CSV・JSON・全代表再生検証")
    guarded(p,2048)
    subprocess.run([__import__("sys").executable,"-c",
        "from snake_learning_ai.phase127_check import synthesize; synthesize()"],check=True)
    resources()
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
    p.wait("再生確認完了","次の工程")

if __name__=="__main__":
    with Progress(ROOT,"12.7",resume=True) as monitor:
        verify(monitor)
