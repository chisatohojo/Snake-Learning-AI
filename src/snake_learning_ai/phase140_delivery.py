"""Offline editor handoff. No external content and no policy evaluation."""
import html
from pathlib import Path
import math
import time
import zipfile
from datetime import datetime

from PIL import Image,ImageDraw,ImageFont

from .phase140 import DIRS,ROOT,RUN,FILES,HERO,ALT,BEST,read,csvfile,Progress,record,trajectory,atomic_json
from .phase140_data import graphs,tc
from .phase140_media import events

DEL=DIRS[10]
ZIP_NAMES=["Snake-AI-thumbnail-assets.zip","Snake-AI-thumbnail-selection.zip","Snake-AI-research-data.zip"]
HANDOFF="""はんだねこさんへ

Snake-Learning-AI の編集素材をお渡しします。最初に 10-delivery/index.html をブラウザで開いてください。01〜10のフォルダをひとまとめにしておくと、映像と画像を直接プレビューできます。

見せ場は、同じAIが自力で134点を記録したプレイと、退路を守る補助を併用して400マスを埋めたプレイです。NN単独では完全制覇していません。397点を紹介する場面では「AI＋退路維持補助」と明記してください。2つの記録は別の初期環境です。

最初に 04-comparison/2000099-intervene.mp4 を見ると、同じ盤面で進路が分かれます。左がNN単独、右が補助あり。分岐は映像の10秒地点です。その先は 2000099-crash.mp4、完全制覇の瞬間は 03-clear/snake-clear-last-100-slow.mp4 が便利です。ノーカット版は 03-clear/snake-clear-397-uncut.mp4、NN単独記録は 02-best/snake-nn-best-134.mp4 です。

文字、音声、ロゴは入れていません。映像は60fps。上下に余白のある縦素材は05、静止画は06、透過パーツは07、グラフは08にあります。09-data/research-summary.md に数字の出典と解説、event-timecodes.csv に取得・分岐・終了フレームがあります。素材選びには10のコンタクトシートをお使いください。
"""
RESEARCH="""# 編集用の研究メモ

## スコアの読み方

20×20の盤面には400マス。最初は頭を含めて3マスで、リンゴを1個食べるたびに1マス伸びて1点入ります。残り397個を食べると全マスがヘビで埋まり、397点で完全制覇です。体長は得点＋3です。進める方向は直進、左折、右折。壁や自分の身体に当たると終了します。ただし伸びない手で今の尻尾が動いて空ける場所には進めます。リンゴを取らずに400手進んでも終了します。

## 学び方を変えてきた理由

- **DQN** は直進・左折・右折の先でどれだけ報酬を得られそうかを経験から予測します。**Double DQN** は次に進む方向を選ぶ役と、その方向の価値を見積もる役を分け、過大評価を抑えます。
- **CNN** は盤面を格子のまま読み、頭、身体、リンゴの位置関係を学びます。Baseは広域CNN。残差CNNは何層も処理を重ねる途中で元の特徴も足し戻します。
- **Afterstate** は一歩動いた後の候補盤面を作って比べます。食べて伸びた直後は次のリンゴがまだ出ていない状態で評価します。移動規則や即時報酬を使えるため通常のDDQNと情報条件が違います。
- **模倣学習** はお手本のプレイで「この場面ではどちらへ行ったか」を学習します。**DAgger** は自分で動いて困った盤面でもお手本に判断を聞き、練習問題に加える方法。実際に自分が出会う失敗を学びやすくします。
- **補助学習** は正しい方向に加えて、各方向が「今ぶつからないか」「移動後も頭から尻尾に通じる道があるか」を練習します。Phase 13.2では失う手、判断が分かれる盤面、候補の順位に注目しました。予測が良くなっても得点まで上がるとは限りません。

## 補助学習とプレイ中の補助を言い分ける

M0は学習済みネットの行動出力だけで方向を選びます。補助問題の答えで選び直すことはありません。M1は今ぶつかる方向を避けます。M2はさらに移動後の身体を固定して、空きマスを通り尻尾まで行ける方向を優先します。該当する方向がなければ即時安全な方向を優先し、それもなければ元の出力順に戻ります。将来も必ず逃げられる保証はありません。

最初の記録では10手目に壁に当たります。別の初期記録ではリンゴを1個取れますが、そのあと400手取れずに終了。長くなるにつれて、自分の身体が壁になり、一歩は安全でも行き止まりに入る危険があります。04の左右は同じ初期盤面と同じモデルで、右だけ退路維持補助を使います。分岐後は空きマスも変化するため、その後のリンゴ位置が異なるのは元の記録どおりです。

## 引用できる数字

|出典・評価群|対象|記録|
|---|---|---|
|Phase 13.1 当時の新規200環境|Y3・NN単独|平均61.175点|
|Phase 13.2 別の新規200環境|Z2・NN単独|平均60.340点、最高134点|
|Phase 13.2 同じ新規200環境|通常BFS|平均59.475点|
|過去の固定100環境|通常BFS|平均59.84点|
|Phase 13.2 固定100環境|Z2・NN単独|平均61.806点、最高109点|
|Phase 13.2 固定100環境|Z2・退路維持補助あり|平均359.300点、完全制覇50/500局（10%）|

新規200環境ではNNは5モデルで計1,000局、BFSは200局。BFSは近道を順に探す経路探索で、同じ初期環境での平均差は＋0.865点でした。この差だけでNNの優位が確定したとは言えません。61.175点と60.340点は評価環境も方式も異なります。最高記録と平均は区別してください。

**134点はNN単独、397点は退路維持補助を併用した完全制覇です。** 134点はZ2-C・新規B群8351166、397点の本編はZ2-C・固定2000099。初期から最終までの素材は複数のモデルの実例です。1体のAIが連続して同じゲームで育った記録ではありません。先頭の素材は学習1万手時点です。

## 出典

各集計の元CSVは research-scores.csv と learning-curves.csv に記載しました。正式評価を再利用し、既存の正式評価15,000局のうち再読込後の照合は5,900局で一致、残り9,100局は未実施です。今回の書き出しでは再評価していません。

- [Phase 13.1 報告書](https://github.com/chisatohojo/Snake-Learning-AI/blob/6e1e3dfd614595f80591bec689873ee4f0a4e3f7/docs/PHASE13_1_REPORT.md)
- [Phase 13.2 報告書](https://github.com/chisatohojo/Snake-Learning-AI/blob/6e1e3dfd614595f80591bec689873ee4f0a4e3f7/docs/PHASE13_2_REPORT.md)
"""

def contact(files,name,cols):
    small=name=="transparent"
    w,h=(415,335) if small else (500,316)
    sheet=Image.new("RGB",(w*cols+48,h*math.ceil(len(files)/cols)+136),"#060e1c")
    draw=ImageDraw.Draw(sheet)
    large=ImageFont.truetype("segoeuib.ttf",39)
    font=ImageFont.truetype("segoeuib.ttf",22)
    draw.text((36,24),"SNAKE    /    "+name.upper()+"    ·    14.0",fill="#b8f45a",font=large)
    for i,f in enumerate(files):
        x,y=36+i%cols*w,104+i//cols*h
        ow,oh=w-24,h-56
        draw.rounded_rectangle((x,y,x+ow,y+oh),10,"#243950" if small else "#0c1726")
        with Image.open(f) as image:
            image.thumbnail((ow,oh),Image.Resampling.LANCZOS)
            sheet.paste(image,(x+(ow-image.width)//2,y+(oh-image.height)//2),image if small else None)
        draw.text((x,y+oh+5),f.stem,fill="#d6e6ff",font=font)
    sheet.save(DEL/("contact-"+name+".png"))


def highlight(m):
    z=[]
    for r in m["tracks"]:
        seed=r["seed"]
        if r["model"]=="Z2-C" and seed in (ALT,HERO,BEST):
            row=record(seed,r["mode"])
            _,ticks=trajectory(row)
            if seed!=BEST:
                a=record(seed,"M0")
                z.extend([(record(seed,"M2")["intervene_step"],"初の介入・分岐"),(a["steps"],"M0自己衝突")])
            z.append((ticks[-1],str(r["food_eaten"])+"点"))
        z.append((r["steps"],r["end_reason"]))
    return " ／ ".join(tc((t-m["lo"])*(60//m["hz"]))+" "+desc for t,desc in sorted(set(z)) if m["lo"]<=t<=m["hi"])


def movie_log():
    import av
    catalog=[]
    for name,m in read(FILES).items():
        path=Path(m["path"])
        with av.open(str(path)) as c:
            s=c.streams.video[0]
            sample=next(c.decode(video=0))
            status=f"{s.codec_context.name} {s.width}×{s.height} {s.average_rate}fps {s.frames}f"
            if name=="snake-clear-397-uncut.mp4":
                c.seek(int((s.frames-60)/60/s.time_base),stream=s)
                end=next(c.decode(video=0)).to_image()
                end.thumbnail((960,540))
                end.save(RUN/"clear-end.png")
        tr=m["tracks"]
        catalog.append(dict(path=str(path),note=m["note"],model=tr[0]["model"],seed=tr[0]["seed"],
                  mode=" / ".join(x["mode"] for x in tr),seconds=m["duration"],resolution=f'{m["width"]}×{m["height"]}',
                  step_from=m["lo"],step_to=m["hi"],rate=m["hz"],hold_frames=m["hold"],
                  timecodes=highlight(m),source=" | ".join(x["source"] for x in tr),video=status))
    return catalog


def index(items):
    import json
    listing=[]
    for x in items:
        path=Path(x["path"])
        listing.append(dict(file=path.relative_to(ROOT.resolve()).as_posix(),note=x["note"],
                   model=x.get("model"),mode=x.get("mode"),seed=x.get("seed"),
                   cue=x.get("timecodes"),seconds=x.get("seconds"),res=x.get("resolution")))
    template=Path(__file__).with_name("phase140.html").read_text(encoding="utf8")
    (DEL/"index.html").write_text(template.replace("__DATA__",json.dumps(listing,ensure_ascii=False)),encoding="utf8")


def handoff():
    videos=movie_log()
    pic=read(RUN/"pictures.json")
    csvfile(DIRS[9]/"selected-clips.csv",videos)
    contact(sorted(DIRS[6].glob("*-4k.png")),"stills",4)
    contact(sorted(DIRS[7].glob("*.png")),"transparent",4)
    (DEL/"handoff.md").write_text(HANDOFF,encoding="utf-8")
    (DIRS[9]/"research-summary.md").write_text(RESEARCH,encoding="utf-8")
    header="""# Snake AI　編集用素材

全編無音、H.264、60fps固定、CRF17、横1920×1080／縦1080×1920。20×20の正方形盤面。文字のない素材です。Z2-CのM0はNN単独、M2は即時衝突回避と静的退路維持補助を併用しています。

- 01 は段階ごとの実例。短い初期記録は速度を落とし、最後の静止画を長めにしています。最後のZ2は終盤の抜粋。
- 02 はNN単独の134点。全3,487手、毎秒20手と60手の2版です。
- 03 は補助付き397点。全21,523手は358.717秒、完全制覇後に5秒保持します。予備は23,278手です。最後の100手は毎秒5手、拡大版は頭を追います。
- 04 は左がM0、右がM2。bothとleft/rightは同じ時刻で並べられます。M0終了後は左を静止し、右は60手進みます。右側の制覇までの全編は03、左の全編は04のm0-fullです。interveneとcrashは該当イベントが10秒地点に来ます。
- 05 は縦の未編集素材。06 は同じ場面の4K横と正方形。07 は透過PNG、08 はグラフ。09 は出典、CSV、解説。10 は素材一覧、コンタクトシート、ZIPとブラウザ用目次です。
- タイムコードはゼロ始まり HH:MM:SS:FF（60fps、ノンドロップ）。ノーカット版の最初のフレームは第1手後。開始前を含める素材では0手目が最初のフレーム。衝突時はゲーム仕様で身体が動かず、最後の安全位置が映ります。画像の初期配置は学習前に最も近い保存例です。
- asset-list.csv の絶対パスは書き出し元の環境用、相対パスは移動先用。プレビューHTMLはネット接続不要です。ZIPにはMP4は含めません。

## 採用クリップ

"""
    header+="\n".join(f'- **{Path(v["path"]).name}**　{v["note"]}　{v["seconds"]:.2f}秒　{v["timecodes"]}' for v in videos)
    (DEL/"README.md").write_text(header+"\n",encoding="utf8")
    return videos,pic

def package(videos,pic):
    desc={
        "phase-mean_score":"主要段階の平均得点・固定環境","phase-maximum":"主要段階の最高得点・固定環境",
        "assistance":"NN単独と補助・固定環境","learning":"開発環境の学習曲線","bfs":"同一新規200環境でのBFS比較",
        "best-timeline":"134点までの時間推移","clear-timeline":"397点までの時間推移",
        "learning-curves":"10万手ごとの開発得点","event-timecodes":"全リンゴ取得と注目イベントの正確な時刻",
        "research-scores":"正式記録の得点表・出典","research-summary":"研究とルールの日本語解説",
        "selected-clips":"映像台帳","score-by-time":"1秒ごとの各映像の得点","comparison-events":"分岐・介入・衝突の手数",
        "contact-stills":"4K一覧","contact-transparent":"透過一覧","handoff":"はんだねこさんへの引き継ぎ",
        "index":"オフラインプレビュー","README":"編集ガイドと見どころ","asset-list":"全素材台帳",
        "Snake-AI-thumbnail-assets":"全静止画と透過素材","Snake-AI-thumbnail-selection":"静止画とパーツの抜粋",
        "Snake-AI-research-data":"研究資料とグラフ"}
    items=videos[:]
    for a in pic:
        items.append(dict(a,resolution=f'{a["width"]}×{a["height"]}'))
    extras=[DEL/"index.html",DEL/"asset-list.csv",*[DEL/n for n in ZIP_NAMES]]
    for f in sorted(set(extras).union(*(d.iterdir() for d in DIRS[8:]))):
        if not f.is_file() and f not in extras:
            continue
        res=""
        if f.suffix==".png":
            with Image.open(f) as im:
                res=f"{im.width}×{im.height}"
        items.append(dict(path=str(f.resolve()),note=desc.get(f.stem,f.stem),resolution=res))
    keys="relative path note model seed mode resolution seconds timecodes step step_from step_to rate hold_frames source video".split()
    for a in items:
        a["relative"]=Path(a["path"]).relative_to(ROOT.resolve()).as_posix()
    csvfile(DEL/"asset-list.csv",[{k:x.get(k,"") for k in keys} for x in items])
    index(items)
    sheets=list(DEL.glob("contact-*.png"))
    allpics=sorted(DIRS[6].glob("*.png"))+sorted(DIRS[7].glob("*.png"))
    picks=[f for f in allpics if (f.name.startswith(("01-","02-","06-","12-","13-","15-","16-")) and
            not f.name.endswith("-square.png")) or (f.parent==DIRS[7] and f.name[:2] in ("03","05","07","09"))]
    for k,members in enumerate([allpics+sheets,picks+sheets,sorted(DIRS[8].iterdir())+sorted(DIRS[9].iterdir())]):
        file=DEL/ZIP_NAMES[k]
        with zipfile.ZipFile(file.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
            for f in members+[DEL/"README.md",DEL/"handoff.md",DEL/"asset-list.csv"]:
                archive.write(f,f.relative_to(ROOT))
        file.with_suffix(".tmp").replace(file)
    print("assets",len(items),"films",len(videos),"pictures",len(pic),flush=True)


def main():
    with Progress(RUN,"14.0",resume=True) as p:
        for i,(label,fn) in enumerate([("得点データとグラフ",graphs),("素材台帳とコンタクトシート",handoff),
                                        ("プレビュー・引き渡しZIP",lambda:package(*data))]):
            p.stage("aggregation",workflow_done=97+i*.7,workflow_total=100,workflow_eta=time.time()+90-i*20,
                    detail=f"全工程 {97+i*.7:.1f}%　{label}　{ROOT}",trial=label,trial_steps=i,trial_total=3,
                    remaining_s=90-i*20,done_trials=len(read(FILES)),total_trials=38)
            result=fn()
            if i==1:
                data=result


if __name__=="__main__":
    main()
