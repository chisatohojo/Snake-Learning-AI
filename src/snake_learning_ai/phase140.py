"""Draw Phase 14.0 from archived actions and apples only. No model or environment."""
import csv
import json
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw
from .progress import Progress, atomic_json

ROOT = Path("artifacts/phase14-0")
RUN = Path("outputs/phase14_0")
DIRS = [ROOT] + [ROOT/f"{i:02}-{k}" for i,k in enumerate(
    "learning best clear comparison shorts images transparent graphs data delivery".split(),1)]
NAVY = "#060e1c"
TILE = "#0d1d30"
GRID = "#172b41"
DIR = (-20,1,20,-1)
FILES = RUN/"media.json"
TOTAL_FRAMES = 137333
HERO = 2000099
ALT = 2000090
BEST = 8351166


def read(file):
    return json.loads(Path(file).read_text(encoding="utf-8-sig"))


def csvfile(file,data):
    with Path(file).open("w",encoding="utf-8-sig",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def record(seed,mode):
    split="newB" if seed==BEST else "fixed"
    src=f"outputs/phase13_2/games/Z2-C-{split}-{mode}.json"
    row=next(x for x in read(src)["rows"] if x["seed"]==seed)
    return dict(row,model="Z2-C",mode=mode,source=src)


def trajectory(row):
    b=(210,209,208)
    d=1
    fruit=row["apples"]
    frames=[(b,d,fruit[0])]
    hits=[0]
    for i,a in enumerate(row["actions"],1):
        facing=(d+(0,-1,1)[int(a)])%4
        cell=b[0]+DIR[facing]
        if i==len(row["actions"]) and row["end_reason"].endswith("collision"):
            frames.append(frames[-1])
            break
        d=facing
        eat=cell==frames[-1][2]
        b=(cell,)+(b if eat else b[:-1])
        if eat:
            hits.append(i)
        frames.append((b,d,fruit[len(b)-3] if len(b)<400 else None))
    if len(b)-3!=row["food_eaten"]:
        raise ValueError("Score mismatch "+str(row["seed"]))
    return frames,hits


def mix(a,b,f):
    return tuple(round(u+(v-u)*f) for u,v in zip(a,b))


@lru_cache(maxsize=6000)
def sprite(size,part,links=(),tone=0):
    n=384
    s=n/100
    art=Image.new("RGBA",(n,n))
    d=ImageDraw.Draw(art)
    def box(x,y,r,t,color,radius=0):
        d.rounded_rectangle(tuple(round(s*i) for i in (x,y,r,t)),round(radius*s),fill=color)
    def disk(x,y,r,color):
        d.ellipse(tuple(round(s*i) for i in (x-r,y-r,x+r,y+r)),fill=color)
    def line(pts,color,width):
        d.line([(round(s*x),round(s*y)) for x,y in pts],fill=color,width=round(width*s),joint="curve")
    if part=="apple":
        line([(49,31),(51,17),(57,7)],"#ffd297",6)
        d.polygon([(x*s,y*s) for x,y in [(53,20),(61,10),(72,5),(84,6),(78,16),(67,22),(56,23)]],fill="#adf55b")
        for x in (37,63):
            disk(x,50,27,"#fa374b")
            disk(x+(3 if x<50 else -3),67,23,"#fa374b")
        box(25,37,75,81,"#fa374b",12)
        line([(23,48),(25,41),(30,37),(35,36)],"#ffcfba",6)
        disk(22,55,2.7,"#ffcfba")
    else:
        head=part=="head"
        c=(192,252,84) if head else mix((49,228,130),(39,202,247),tone/63)
        for side in links:
            box(*[(24,-1,76,43),(57,24,101,76),(24,57,76,101),(-1,24,43,76)][side],c)
        if head:
            box(3,3,97,97,c,29)
            for x in (28,72):
                disk(x,34,16,"#f9fff2")
                disk(x,30,10.5,"#061626")
                disk(x-3,26,3.3,"white")
            disk(43,12,2,"#4c8d2a")
            disk(57,12,2,"#4c8d2a")
            art=art.rotate(-90*tone)
        else:
            box(7,7,93,93,c,19 if len(links)==2 else 31)
            box(20,12,80,16,mix(c,(255,255,255),.28),2)
    return art.resize((size,size),Image.Resampling.LANCZOS)


def tiles(state):
    body,d,food=state
    if food is not None:
        yield food,("apple",)
    yield body[0],("head",(2,),d)
    for i in range(1,len(body)):
        links=tuple(sorted(DIR.index(x-body[i]) for x in body[i-1:i+2:2]))
        yield body[i],("body",links,round(63*(i-1)/(len(body)-2)))


def base(size,transparent=False):
    pic=Image.new("RGBA",(size*20,)*2,(0,0,0,0) if transparent else TILE)
    draw=ImageDraw.Draw(pic)
    for k in range(21):
        for coords in ((k*size,0,k*size,20*size),(0,k*size,20*size,k*size)):
            draw.line(coords,fill=GRID,width=max(1,size//50))
    return pic


def still(state,size,part="board"):
    if part=="grid":
        return base(size,True)
    pic=base(size) if part=="board" else Image.new("RGBA",(size*20,)*2)
    for i,desc in tiles(state):
        if part=="snake" and desc[0]=="apple":
            continue
        pic.alpha_composite(sprite(size,*desc),(i%20*size,i//20*size))
    return pic


def setup():
    for folder in [*DIRS,RUN]:
        folder.mkdir(parents=True,exist_ok=True)

class Canvas:
    """Reuse antialiased opaque tiles. Only changed cells need repainting."""
    def __init__(self,size):
        self.size=size
        self.blank=base(size).convert("RGB")
        self.board=self.blank.copy()
        self.prev={}
        self.cache={}

    def render(self,state):
        n=self.size
        now=dict(tiles(state))
        for j in self.prev.keys()|now.keys():
            key=now.get(j)
            if self.prev.get(j)==key:
                continue
            if key not in self.cache:
                im=self.blank.crop((0,0,n,n))
                if key:
                    part=sprite(n,*key)
                    im.paste(part,mask=part)
                self.cache[key]=im
            self.board.paste(self.cache[key],(j%20*n,j//20*n))
        self.prev=now
        return self.board


class Reporter:
    def __init__(self,progress):
        self.p=progress
        self.meta=read(FILES) if FILES.exists() else {}
        self.rate=70
        self.t=0

    def notify(self,path,i,n,stage="replay",force=False):
        now=time.time()
        if not force and now-self.t<2:
            return
        self.t=now
        finished=len(self.meta)
        elapsed=int(now-self.p.state["started"])
        secs=sum(m["frames"] for m in self.meta.values())
        video_frames=secs+i if stage=="replay" else secs
        if stage=="replay":
            rate=secs/max(.1,sum(v["seconds"] for v in self.meta.values())) if secs else self.rate
            eta=max(90,(TOTAL_FRAMES-video_frames)/rate+120)
            pct=min(89,video_frames/TOTAL_FRAMES*89)
        else:
            pct=90+6*i/n
            eta=max(30,120*(1-i/n)+60)
        detail=(f"全工程 {pct:.1f}%　経過 {timedelta(seconds=elapsed)}　残り約 {timedelta(seconds=int(eta))}　"
                f"予定 {datetime.fromtimestamp(now+eta):%m/%d %H:%M}\n"
                f"{Path(path).name}　{i/n:.1%}　映像{finished}本完成　{ROOT}")
        self.p.stage(stage,workflow_done=pct,workflow_total=100,workflow_eta=now+eta,
                     method="素材書き出し",trial=Path(path).name,trial_steps=i,trial_total=n,
                     done_trials=finished,total_trials=38,transitions=video_frames,total_transitions=TOTAL_FRAMES,
                     unit="フレーム",remaining_s=eta,detail=detail)


def film(report,folder,name,rows,lo,hi,hz,note,hold=0,zoom=False):
    import av
    name+=".mp4"
    path=(DIRS[folder] if folder else RUN)/name
    if name in report.meta and path.exists():
        return
    tmp=path.with_suffix(".part.mp4")
    sources=[trajectory(r)[0] for r in rows]
    vertical=folder==5
    w,h=(1080,1920) if vertical else (1920,1080)
    side=96 if zoom else 46 if len(rows)>1 else 52
    frame=Image.new("RGB",(w,h),NAVY)
    boards=[Canvas(side) for r in rows]
    repeat=60//hz
    total=(hi-lo+1)*repeat+hold
    report.notify(path,0,total,force=True)
    start=time.monotonic()
    with av.open(str(tmp),"w",options={"movflags":"+faststart"}) as container:
        enc=container.add_stream("libx264",rate=60)
        enc.width,enc.height=w,h
        enc.pix_fmt="yuv420p"
        enc.thread_count=6
        enc.options={"crf":"17","preset":"veryfast","g":"120","tune":"animation"}
        seq=0
        for i in range(lo,hi+1):
            for j,(board,src) in enumerate(zip(boards,sources)):
                state=src[min(i,len(src)-1)]
                pic=board.render(state)
                y=(h-pic.height)//2
                if zoom:
                    heads=[src[t][0][0]//20 for t in range(max(0,i-5),min(i+6,len(src)))]
                    y=int(np.clip(h/2-side*(np.mean(heads)+.5),h-pic.height,0))
                center=w//2 if len(rows)==1 else (1+2*j)*w//4
                frame.paste(pic,(center-pic.width//2,y))
            fr=av.VideoFrame.from_image(frame).reformat(format="yuv420p")
            for _ in range(repeat+(hold if i==hi else 0)):
                fr.pts=seq
                for pkt in enc.encode(fr):
                    container.mux(pkt)
                seq+=1
            report.notify(path,seq,total)
        for pkt in enc.encode(None):
            container.mux(pkt)
    tmp.replace(path)
    dt=time.monotonic()-start
    print(name,total,round(dt,2),"s",round(total/dt,1),"fps",flush=True)
    report.rate=total/dt
    if folder:
        data=dict(path=str(path.resolve()),note=note,frames=total,width=w,height=h,hz=hz,lo=lo,hi=hi,hold=hold,
                  duration=round(total/60,4),seconds=round(dt,2),tracks=[])
        for row in rows:
            data["tracks"].append({k:row[k] for k in ("model","mode","seed","source","steps","food_eaten","end_reason")})
        report.meta[name]=data
        atomic_json(FILES,report.meta)


def safe(report,*args,**kwargs):
    try:
        film(report,*args,**kwargs)
    except Exception:
        error=traceback.format_exc()
        print(error,flush=True)
        with (RUN/"skipped.txt").open("a",encoding="utf8") as f:
            f.write(str(args[1])+"\n"+error+"\n")


def first(report):
    row=record(HERO,"M2")
    n=row["steps"]
    _,hits=trajectory(row)
    if not FILES.exists():
        safe(report,0,"sample",[row],n-599,n,60,"速度計測")
    safe(report,3,"snake-clear-397-uncut",[row],1,n,60,"397点完全制覇・NN＋静的退路維持補助・全手",300)
    for count in (10,4):
        safe(report,3,f"snake-clear-last-{count}-apples",[row],hits[397-count],n,20,f"最後のリンゴ{count}個・M2",120)
    safe(report,3,"snake-clear-last-100-slow",[row],n-99,n,5,"最後の100手・5手/秒",180)
    safe(report,3,"snake-clear-closeup",[row],n-79,n,10,"制覇直前の拡大・上下を追尾",180,True)
    best=record(BEST,"M0")
    for suffix,hz in [("",20),("-fast",60)]:
        safe(report,2,"snake-nn-best-134"+suffix,[best],1,best["steps"],hz,"NN単独134点・全手・新規B群",60)
    alt=record(ALT,"M2")
    safe(report,3,"snake-clear-397-backup",[alt],1,alt["steps"],60,"予備・397点完全制覇・M2",300)


if __name__=="__main__":
    setup()
    with Progress(RUN,"14.0",resume=(RUN/"status.json").exists()) as prog:
        first(Reporter(prog))
