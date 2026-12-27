"""Verify frozen training inputs, all reloads, controls and both replay editions."""
import csv,json,subprocess,tempfile
from pathlib import Path
from statistics import mean
import numpy as np
from PIL import Image
from .phase130_tasks import TRIALS,ROOT,PUBLIC,SEEDS,read,rows,guarded,table,sha,SAMPLES,UPDATES
from .phase130_train import load,archive,same,STATE,bc
from .phase130_model import Depth


def edge(html,branches=False):
    script="""
try{
 for(let i=0;i<clips.length;i++){
  $('clip').value=i
  for(let v=0;v<5;v++){
   $('stage').value=v;reset()
   if(tracks.length!=2||tracks[1].method!='X1')throw Error('pair')
   $('loss').click();$('last').click();$('next').click();$('prev').click()
   if(document.querySelectorAll('canvas').length!=2||$('area').textContent.includes('undefined'))throw Error('content')
  }
 }
 $('play').click();$('play').click()
 show(1);if(!scenes.length||document.querySelectorAll('canvas').length!=2)throw Error('pairs')
 show(2);if(document.querySelectorAll('canvas').length!=4)throw Error('map')
 document.title="Phase130Passed"
}catch(e){document.title="ERROR "+e.stack}
$('data').remove();document.currentScript.remove()
"""
    if not branches:
        html=html.replace("show(0);\n</script>","show(0);\nselect()\n</script>")
        script="function select(){}\n"+script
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
 document.title="Phase130Passed"
}catch(e){document.title="ERROR "+e.stack}
$('data').remove();document.currentScript.remove()
"""
        script = "function select(){}\n"+script
    test=ROOT/"qa.html"
    test.write_text(html.replace("select()\n</script>","select()\n"+script+"\n</script>"),encoding="utf8")
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as profile:
        result=subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe","--headless","--js-flags=--expose-gc","--disable-gpu","--no-first-run","--user-data-dir="+str(Path(profile).resolve()),"--disable-background-networking","--dump-dom",test.resolve().as_uri()],capture_output=True,timeout=640,creationflags=subprocess.CREATE_NO_WINDOW)
        assert b"<title>Phase130Passed</title>" in result.stdout,result.stdout[:720]
    print("Edge OK")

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



def evidence(p):
    originals=rows("inputs")
    for key,digest in read(ROOT/"maps.json").items():
        assert sha(ROOT/"maps"/key)==digest
    logs=[]
    for name in TRIALS:
        guarded(p)
        base=Depth(SEEDS[name[-1]],name[:2])
        start=bc.weights_id(base)
        prior=start
        for i in range(1,18):
            state=load(name,i)
            meta=state["record"]
            src=archive(name[-1],i)
            ref=next(t for t in originals if t["letter"]==name[-1] and t["block"]==i)
            assert ref["checkpoint"]==sha(src)
            assert meta["start"]==prior and meta["draws"]==ref["draws"]
            assert meta["updates"]==UPDATES[i-1] and meta["samples"]==SAMPLES[i-1]
            base.load_state_dict(state["model"])
            prior=bc.weights_id(base)
            assert prior==meta["finish"]
            row=dict(name=name,block=i,draws=ref["draws"],restored=True,start=meta["start"],finish=prior)
            if name[:2]=="X0":
                original=bc.load(src)
                row.update({k:same(original[k],state[k]) for k in STATE})
                row["games"]=read(ROOT/name/f"dev-{i:02d}.json")["record"]["exact_games"]
            logs.append(row)
        assert read(ROOT/name/"verified.json")["finish"]==prior
        p.update(evaluated=len(logs),detail=f"{name} 重み、Adam、乱数、教師列を照合")
    assert len(logs)==170
    table("restores",logs)
    assert len(rows("recheck"))==80
    for a,b in zip(rows("timing"),rows("recheck"),strict=True):
        assert {k:v for k,v in a.items() if k not in ("seconds","forward")}=={k:v for k,v in b.items() if k not in ("seconds","forward")}


def resources():
    stages=[]
    for row in (ROOT/"watchdog.csv").read_text().splitlines():
        stage,n,t,cpu,low,delta,code=row.split(",")
        stages.append(dict(worker=stage,seconds=float(t),cpu=float(cpu),probes=int(n),minimum=float(low),drop=float(delta),code=int(code)))
    table("watchdog",stages)
    table("memory_paths",[dict(path=path,**read(ROOT/"pilot"/f"{method}-{path}.json"))
                 for method in ("X0","X1") for path in ("train","lean","light","limit")])
    totals=[]
    for key in sorted({x["worker"].split(".")[0] for x in stages}):
        group=[v for v in stages if v["worker"].split(".")[0]==key]
        totals.append(dict(stage=key,workers=len(group),minimum=min(t["minimum"] for t in group),
          exits=sum(t["code"]==75 for t in group),seconds=sum(t["seconds"] for t in group)))
    table("memory",totals)


def check(p):
    p.stage("test",detail="全保存点と代表リプレイ照合",evaluated=0,total_evaluations=174)
    evidence(p)
    resources()
    for f in PUBLIC.glob("*.png"):
        with Image.open(f) as image:
            image.verify()
    for f in PUBLIC.glob("*.csv"):
        with f.open(encoding="utf8",newline="") as stream:
            assert len(list(csv.DictReader(stream)))==len(read(f.with_suffix(".json")))
    for j,d in enumerate((PUBLIC,ROOT/"detail")):
        guarded(p)
        p.update(detail=f"{d.name} 5段階の表示と再生を確認",evaluated=170+2*j)
        edge((d/"viewer.html").read_text(encoding="utf8"))
        p.update(detail=f"{d.name} 反実仮想の盤面を再構成",evaluated=171+2*j)
        check_branches(p,d)
    p.update(evaluated=174)
