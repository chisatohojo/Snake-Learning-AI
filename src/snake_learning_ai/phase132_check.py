"""Offline replay smoke tests. Use a fresh, temporary Edge profile on Windows."""
from pathlib import Path
import subprocess
import tempfile

from .phase132 import wait
from .phase132_inventory import Progress, PUBLIC, ROOT, save


SMOKE = """
function check(ok){if(!ok)throw Error('replay mismatch')}
for (let i=0;i<clips.length;i++){
  $('clip').value=i;
  for(let left=0;left<names.length;left++){
    $('left').value=left;
    $('right').value=(left+1)%names.length;
    reset();
    for (const [k,g] of tracks){
      check(k==="X0" || g.ranks.length===g.states.length);
      check(g.states.length===g.labels.length && g.pred.length===g.labels.length);
      check(g.states.at(-1)[0].length===3+g.food_eaten);
      check(g.states.every(([b,f,a],t)=>b.length===new Set(b).size && !b.includes(f) && g.pred[t].length===(k==='X0'?3:9) && a>=0 && a<3));
    }
    for (const id of ['play','play','next','prev','loss','danger','last','last']) $(id).click();
    check(document.querySelectorAll('canvas').length===2);
    check(document.querySelectorAll('table').length===2);
    check(document.querySelectorAll('.chosen').length===2);
    check(!/NaN|undefined/.test($('area').textContent));
    check(+$('seek').value===+$('seek').max);
  }
}
$('data').remove();
document.title='Passed132';
document.currentScript.remove();
"""


def check(p, file):
    wait(p,"Edge",5500)
    p.update(detail="並列リプレイとジャンプの動作確認 "+str(file))
    html=file.read_text(encoding="utf8")
    assert html.count("</script></html>")==1
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as directory:
        path=Path(directory).resolve()
        check_file=path/"check.html"
        check_file.write_text(html.replace("</script></html>",SMOKE+"</script></html>"),encoding="utf8")
        cmd=[r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             "--headless","--disable-gpu","--no-first-run","--user-data-dir="+str(path/"profile"),
             "--disable-background-networking","--dump-dom",check_file.as_uri()]
        result=subprocess.run(cmd,capture_output=True,timeout=300,creationflags=subprocess.CREATE_NO_WINDOW)
        assert b"<title>Passed132</title>" in result.stdout,result.stdout[:300]
    print(file,"OK",flush=True)


def verify(p):
    import csv
    from .phase132_data import rows,table,sha,read,TRIALS
    p.update(detail="保存点・抽出列・再評価・公開ファイルの照合")
    spec=read(ROOT/"design.json")
    assert spec==read(PUBLIC/"design.json")
    assert len(set(spec["fixed"]+spec["newA"]+spec["newB"]))==300
    logs=rows("learning")
    initial={v["name"][-1]:v["initial"] for v in rows("baseline") if v["exact"]}
    assert set(initial)==set("ABCDE")
    matched=[]
    for name in TRIALS:
        folder=ROOT/name
        exact=read(folder/"exact.json")
        assert exact["name"]==name and exact["updates"]==1024 and exact["exact"]
        assert exact["initial"]==initial[name[-1]]
        assert exact["sha"]==sha(folder/"end.pt")
        for i,h in enumerate(spec["draw_hashes"][name[-1]],1):
            group=[x for x in logs if x["name"]==name and x["round"]==i]
            assert sum(t["count"] for t in group)==4096 and all(t["draws"]==h for t in group)
        matched.append(exact)
    table("verified",matched)
    before,after=rows("timing"),rows("recheck")
    assert len(before)==len(after)==150
    keys=set()
    for a,b in zip(before,after,strict=True):
        key=a["name"],a["split"],a["mode"]
        assert key not in keys
        keys.add(key)
        assert all(b[k]==a[k] for k in a if k!="seconds")
        assert sha(ROOT/"games"/("-".join(key)+".json"))==a["hash"]
    assert sum(x["steps"] for x in before)==sum(x["steps"] for x in rows("episodes"))
    for file in PUBLIC.glob("*.csv"):
        with file.open(encoding="utf8",newline="") as f:
            assert sum(1 for _ in csv.DictReader(f))==len(rows(file.stem)),file
    print("15 checkpoints and 150 paired evaluation blocks verified",flush=True)


if __name__=="__main__":
    with Progress(ROOT,"13.2",resume=True) as progress:
        progress.stage("test",detail="リプレイ表示確認")
        verify(progress)
        for source in (PUBLIC,ROOT/"detail"):
            check(progress,source/"viewer.html")
        save(ROOT/"viewer_test.json",dict(edge=True,public=True,detail=True))
