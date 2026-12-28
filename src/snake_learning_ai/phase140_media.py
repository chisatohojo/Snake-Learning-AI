"""Clip selection and still frames. All timing is derived from archival actions."""
import sys
from PIL import Image
from .phase140 import (ALT,BEST,HERO,NAVY,DIRS,RUN,read,safe,record,trajectory,
                       setup,Reporter,Progress,sprite,still,atomic_json,csvfile)


def archive(model,path):
    raw=read(path)
    g=max(raw["rows"],key=lambda x:x["food_eaten"]) if "rows" in raw else raw
    if "apples" not in g:
        # Early replay format records only an initial seed and the complete
        # action list. Decode it once via the original deterministic simulator.
        import numpy as np
        from .game import SnakeGame,GameConfig
        game=SnakeGame(GameConfig(),np.random.default_rng(g["seed"]))
        apples=[int(game.board.argmax())]
        for action in g["actions"]:
            if game.advance(int(action))=="food":
                apples.append(int(game.board.argmax()))
        g=dict(g,apples=apples)
        if "food_eaten" not in g:
            g.update(game.info())
        elif g["food_eaten"]!=game.info()["food_eaten"]:
            raise ValueError("Incompatible archive")
    return dict(g,model=model,mode="M0",source=path)


def selected():
    return [
        archive("DDQN-A 10k","docs/phase3-results/replays/DDQN-A-development-10000.json"),
        archive("DDQN-D 50k","docs/phase3-results/replays/DDQN-D-development-50000.json"),
        archive("DQN-A 100k","docs/phase2-results/replays/DQN-A-development-100000.json"),
        archive("DDQN-A 100k","docs/phase3-results/replays/DDQN-A-development-100000.json"),
        archive("CNN-A 1M","docs/phase3-results/replays/CNN-A-development-1000000.json"),
        archive("AS1-A 1M","outputs/phase10_2/AS1-A/fixed.json"),
        archive("I0-A","outputs/phase12_0/autonomous/fixed-I0-A-5-M0.json"),
        archive("D2-A","outputs/phase12_1/autonomous/fixed-D2-A-M0.json"),
        archive("K2-A","outputs/phase12_4/games/8-fixed-K2-A-M0.json"),
        archive("Y3-A","outputs/phase13_1/games/Y3-A-fixed-M0.json"),
        record(BEST,"M0"),
    ]


def events(a,b):
    first=next(i for i,(x,y) in enumerate(zip(a["actions"],b["actions"]),1) if x!=y)
    return dict(seed=a["seed"],diverge=first,first_assist=b["intervene_step"],
                first_immediate=b["danger_step"],collision=a["steps"],m0_score=a["food_eaten"],
                m2_score=b["food_eaten"],m2_steps=b["steps"],interventions=b["interventions"],
                m0_turn=int(a["actions"][first-1]),m2_turn=int(b["actions"][first-1]))


def more(report):
    seq=selected()
    labels=["学習初期の壁衝突","初期のリンゴ1個と無餌終了","DQN初期","DDQN初期","盤面入力のCNN-DDQN",
            "移動後の盤面を評価するAS1","通常模倣I0","DAgger D2","残差CNN K2","マルチタスクY3","Z2の134点到達区間"]
    names="wall first-apple dqn ddqn cnn afterstate imitation dagger residual multitask z2".split()
    for i,g in enumerate(seq):
        hz=(1,10,15,15,20,30,60,30,60,60,30)[i]
        safe(report,1,f"{i+1:02}-{names[i]}",[g],max(0,g["steps"]-hz*57),g["steps"],hz,labels[i],300 if not i else 90)
    points=[]
    for s in (HERO,ALT):
        a,b=record(s,"M0"),record(s,"M2")
        info=events(a,b)
        points.append(info)
        j,k=info["diverge"],info["collision"]
        prefix=str(s)+"-"
        for name,tr,desc in [("both",[a,b],"左M0・右M2"),("left-m0",[a],"NN単独"),
                             ("right-m2",[b],"退路維持補助")]:
            safe(report,4,prefix+name,tr,0,k+60,30,"同一環境からの比較・"+desc+"・M0終了時は静止",60)
        for name,t,desc in [("intervene",j,"最初の行動分岐と退路維持介入"),("crash",k,"M0自己衝突とM2の継続")]:
            safe(report,4,prefix+name,[a,b],t-100,t+60,10,desc+"・左M0・右M2",60)
        safe(report,4,prefix+"m0-full",[a],1,k,20,"比較用NN単独の全手",60)
    csvfile(DIRS[9]/"comparison-events.csv",points)
    best,clear,solo=seq[-1],record(HERO,"M2"),record(ALT,"M0")
    n=clear["steps"]
    _,hits=trajectory(clear)
    shorts=[
        ("early",seq[0],0,seq[0]["steps"],2,"初期の失敗"),
        ("best",best,1,best["steps"],60,"NN単独134点の全手"),
        ("growth",solo,1600,2200,30,"長い身体で成長を続けるNN"),
        ("escape",clear,830,1070,10,"940手目の退路維持介入"),
        ("ten",clear,hits[387],n,20,"残り10マスから制覇"),
        ("four",clear,hits[393],n,10,"残り4マスから制覇"),
        ("filled",clear,n-59,n,5,"制覇直前の60手と満杯盤面")]
    for i,(name,g,lo,hi,hz,note) in enumerate(shorts,1):
        safe(report,5,f"{i:02}-{name}",[g],lo,hi,hz,note,180)


def pictures(report):
    a=record(BEST,"M0")
    b=record(HERO,"M2")
    w,one=selected()[:2]
    e=record(HERO,"M0")
    A,ax=trajectory(a)
    B,bx=trajectory(b)
    W,_=trajectory(w)
    O,ox=trajectory(one)
    E,_=trajectory(e)
    # A real late-game corridor with occupied cells on both sides.
    corridor=next(i for i in range(bx[350],bx[390]) if all(
        B[i][0][0]+k in B[i][0] for k in ((1,-1) if B[i][1]%2==0 else (20,-20)))
        and 0<B[i][0][0]%20<19 and 0<B[i][0][0]//20<19)
    shots=[("start","初期配置",w,W,0),("apple","初期モデルの初取得",one,O,ox[1])]
    for n in (10,50,100,134,200,300,350,390,396,397):
        shots.append((f"score-{n:03}",f"{n}点到達",a,A,ax[n]) if n<=134 else
                     (f"score-{n:03}",f"{n}点到達",b,B,bx[n]))
    shots.extend([("self","自己衝突直前",a,A,len(A)-2),("wall","壁衝突直前",w,W,len(W)-2),
                  ("corridor","両脇が胴体の狭い通路",b,B,corridor),("decision","退路喪失の直前",e,E,939)])
    items=[]
    def save(pic,folder,stem,note,g,t):
        file=DIRS[folder]/(stem+".png")
        report.notify(file,len(items)+1,43,"aggregation",True)
        pic.save(file,compress_level=4)
        items.append(dict(path=str(file.resolve()),note=note,width=pic.width,height=pic.height,
                     model=g["model"] if g else "",seed=g["seed"] if g else "",mode=g["mode"] if g else "",
                     step=t,source=g["source"] if g else "sprite"))
    for i,(stem,note,g,frames,t) in enumerate(shots,1):
        sq=still(frames[t],108).convert("RGB")
        wide=Image.new("RGB",(3840,2160),NAVY)
        wide.paste(sq,(840,0))
        save(wide,6,f"{i:02}-{stem}-4k",note,g,t)
        save(sq,6,f"{i:02}-{stem}-square",note,g,t)
    save(sprite(2048,"apple"),7,"01-apple","リンゴ",None,None)
    save(sprite(2048,"head",(),1),7,"02-head","頭",None,None)
    for i,(stem,note,g,frames,t,mode) in enumerate([
        ("short","短い身体",w,W,0,"snake"),("medium","中体長",a,A,ax[42],"snake"),
        ("long","NN単独134点",a,A,ax[134],"snake"),("almost","制覇直前",b,B,bx[396],"snake"),
        ("clear","満杯の身体",b,B,bx[397],"snake"),("grid","盤面グリッド",None,W,0,"grid"),
        ("play","ヘビとリンゴ",a,A,ax[90],"both"),("before","対比用・学習初期",w,W,0,"both"),
        ("after","対比用・NN単独最高",a,A,ax[134],"both")],3):
        im=still(frames[t],150,mode)
        if stem=="short":
            im=im.crop(im.getbbox()).resize((3000,985),Image.Resampling.LANCZOS)
        save(im,7,f"{i:02}-{stem}",note,g,t)
    atomic_json(RUN/"pictures.json",items)


if __name__=="__main__":
    setup()
    with Progress(RUN,"14.0",resume=True) as p:
        r=Reporter(p)
        if "pictures" not in sys.argv:
            more(r)
        pictures(r)
