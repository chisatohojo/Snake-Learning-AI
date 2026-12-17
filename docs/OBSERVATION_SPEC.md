# 学習用観測仕様

O1〜O3 は `SnakeGrid-v0` の外側で使う Gymnasium `ObservationWrapper` です。`reset()` と `step()` の観測を変換し、行動空間、報酬、終了フラグ、`info` とリプレイ形式は基礎環境と共通です。個々の環境にラッパーを 1 つ適用してからベクトル化でき、`gym.make(env.spec)` でラッパーの設定を含めて再構成できます。[Gymnasium 1.2.3 観測ラッパー](https://gymnasium.farama.org/v1.2.3/api/wrappers/observation_wrappers/)

## O1　低次元特徴量

`FeatureObservation` は長さ 11 の `float32` ベクトルを返します。横軸は東、縦軸は南が正です。

| 添字 | 入力 | 値域 |
| --- | --- | --- |
| 0, 1, 2 | 直進、左折、右折の直後の衝突危険度 | 0 安全、1 衝突 |
| 3, 4, 5, 6 | 北、東、南、西の進行方向 | one-hot、0 または 1 |
| 7 | 餌の相対 X 座標 `(food_x - head_x) / (幅 - 1)` | −1〜1 |
| 8 | 餌の相対 Y 座標 `(food_y - head_y) / (高さ - 1)` | −1〜1 |
| 9 | 餌までのマンハッタン距離 `(|dx| + |dy|) / (幅 + 高さ - 2)` | 0〜1 |
| 10 | 盤面占有率 `体長 / (幅 × 高さ)` | 0〜1 |

衝突危険度は、次の手で空く尻尾を判定するために内部の尻尾座標を読み取ります。O2・O3 の入力との比較では、この補助情報が O1 に含まれることを考慮します。クリアで餌がなくなった観測では添字 7〜9 がすべて 0 になります。

## O2　盤面と方向のチャネル

`BoardObservation` は `(7, 高さ, 幅)` の CHW 順、`float32`、値域 0〜1 の配列を返します。先頭の 3 チャネルは頭、体、餌のマスクです。残りは北、東、南、西の順で、現在の方向に対応するチャネル全体を 1 にします。CNN には CHW のまま渡せ、MLP には平坦化して渡せます。既定盤面では `(7, 20, 20)`、平坦化すると 2,800 要素です。

## O3　HUD なしの RGB 画像

`RGBObservation(env, height=84, width=84)` は `(画像高さ, 画像幅, 3)` の HWC 順、`uint8`、値域 0〜255 の画像を返します。空きマス、頭、体、餌にはそれぞれ固定 RGB 色を割り当て、最近傍サンプリングで指定サイズに変換します。HUD と方向の追加チャネルを持たず、ゲーム表示用のウィンドウや SDL を使いません。

画像寸法を盤面寸法以上にすると全セルが画素に残ります。CNN が CHW を取る場合は軸を並べ替えます。フレームワークが画素を自動で正規化する場合は、入力を `uint8` のまま渡して正規化を一度だけ行います。

```python
from snake_learning_ai.observations import BoardObservation, FeatureObservation, RGBObservation
from snake_learning_ai.protocol import load_protocol

protocol = load_protocol()
with RGBObservation(protocol.make_env(), height=84, width=84) as env:
    image, info = env.reset(seed=1000000)
    print(image.shape, image.dtype)
```

## 処理速度の測定

```powershell
.\.venv\Scripts\python.exe -m snake_learning_ai benchmark-observations --steps 10000 --height 84 --width 84 --output outputs/phase1/observation-benchmark
```

開発用 seed の先頭で B5 の行動列を作り、同じ列を基礎環境と O1〜O3 に適用します。環境ステップと観測変換を含む全体速度を測り、変換だけの時間も記録します。方策の実行、初期化、ファイル出力の時間は含めません。基礎環境の表には盤面配列の形状を記録します。方向は辞書の別フィールドです。[Phase 1 実測結果](PHASE1_REPORT.md)
