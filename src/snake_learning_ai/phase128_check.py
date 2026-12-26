"""Validate exported tables, episode playback and the interactive controls in Edge."""
import json,csv,tempfile,subprocess
import numpy as np
from pathlib import Path
from PIL import Image
from snake_learning_ai.phase120_data import Progress,guarded,GameConfig,SnakeGame,read
ROOT=Path('outputs/phase12_8')
PUBLIC=Path('docs/phase12_8-results')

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
  if(clip.frames.map(t=>t.key).join()!=="K2,U0,U1,U2,U3,B2"||clip.frames.slice(1,5).some(t=>t.mode!==m||t.stage!==+v))throw Error("tracks")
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
document.title="Phase128Passed"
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
 document.title="Phase128Passed"
}catch(e){document.title="ERROR "+e.stack}
$('data').remove();document.currentScript.remove()
"""
        script = "function select(){}\n"+script
    test=ROOT/"qa.html"
    test.write_text(html.replace("select()\n</script>","select()\n"+script+"\n</script>"),encoding="utf8")
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as profile:
        result=subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe","--headless","--disable-gpu","--no-first-run","--user-data-dir="+str(Path(profile).resolve()),"--disable-background-networking","--dump-dom",test.resolve().as_uri()],capture_output=True,timeout=640,creationflags=subprocess.CREATE_NO_WINDOW)
        assert b"<title>Phase128Passed</title>" in result.stdout,result.stdout[:720]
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


def check_draws(p):
    """Rebuild each contribution against source hashes and disjoint seed sets."""
    from .phase128_run import partition, rows, table, digest, archive, path, cp, LABELS, sha
    from .phase128_mix import materialize, OFFSET, spatial, TRAIN, bc, pool
    from .phase128_media import branches
    all_ids = partition()
    assert rows("design")["partition"]==sha(ROOT/"partition.json")
    assert len(rows("verified"))==15 and all(x["exact"] for x in rows("verified"))
    assert len(rows("learning"))==len(rows("development"))==45
    assert sum(x["samples"] for x in rows("learning"))==47185920
    assert sum(x["updates"] for x in rows("learning"))==184320
    assert len(rows("recheck"))==65 and len(rows("trials"))==80
    assert len(rows("collections"))==30
    collection = {x["key"]:x for x in rows("collections")}
    keys = bc.dataset(bc.TRAIN)[0]["key"].copy()
    audit = []
    p.stage("test",detail="全45抽出列の再構築",evaluated=0,total_evaluations=45)
    for j,l in enumerate(LABELS):
        n = len(pool(l,3)[0])
        for r in range(1,4):
            base = mix = None
            start = (3*j+r-1)*1024
            expected = all_ids["train"][start:start+1024]
            for m in ("U1","U2","U3"):
                guarded(p,384)
                name = m+"-"+l
                key = f"{name}-{r}"
                rec = next(x for x in rows("draws") if x["name"]==name and x["round"]==r)
                assert rec["fresh_slots"]==(0 if m=="U1" else 8)
                idx,y,b = materialize(name,r)
                assert (digest(idx),digest(y),digest(b))==(rec["draws"],rec["labels"],rec["bodies"])
                assert (idx[:,:240]<TRAIN).all() and (idx[:,240:]>=OFFSET).all()
                prefix = digest(idx[:,:248])
                if base is None:
                    base = prefix
                assert base==prefix==rec["shared_hash"]
                joint = np.concatenate([keys,np.zeros(OFFSET-TRAIN,np.int64),spatial(y,b)])
                assert not (np.diff(np.sort(joint[idx],axis=1),axis=1)==0).any()
                peak = int(np.bincount(idx.ravel()).max())
                assert peak<=8
                local = idx[:,240:]-OFFSET
                assert (local[:,:8]<n).all()
                if m!="U1":
                    assert (local[:,8:]>=n).all()
                    root = archive(key)
                    assert read(root/"seeds.json")==expected
                    if r==1:
                        assert sha(root/"roll.json")==sha(archive("U2-"+l+"-1")/"roll.json")
                    with np.load(root/"labels.npz") as ar:
                        assert all(digest(ar[k])==collection[key][v] for k,v in
                            (("rows","labels"),("body","bodies"),("flags","flags")))
                        assert set(ar["rows"]["seed"])==set(expected)
                    length = y["length"][local[:,8:]].ravel()
                    counts = np.histogram(length,[3,30,40,50,60,70,80,401])[0]
                    if mix is None:
                        mix = counts
                    assert np.array_equal(mix,counts)
                else:
                    assert (local<n).all()
                assert np.all(y["outcome"][local]==0)
                audit.append(dict(name=name,round=r,rows=len(y),max_row=peak,batches=len(idx),
                                  prefix=prefix,verified=True))
                del idx,y,b,joint
                p.update(evaluated=len(audit),detail=key+" 学習データ照合")
    table("audit",audit)
    branches()


def check_branches(p,directory):
    from .phase128_branch import restore,metrics,masks
    from .phase128_run import path,bc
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


def verify(p):
    p.stage("test",detail="CSV・JSON・全代表再生検証")
    resources()
    check_draws(p)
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

if __name__=="__main__":
    with Progress(ROOT,"12.8",resume=True) as monitor:
        verify(monitor)
