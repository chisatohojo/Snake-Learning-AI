# ロードマップ

## Phase 0　環境と検証

- `SnakeGrid-v0` のルール、盤面観測、外部設定可能な学習報酬
- キーボード操作、ヘッドレス実行、RGB フレーム、seed と行動列によるリプレイ
- ランダム方策によるヘッドレス評価、CSV・JSON 出力、pytest による検証

## Phase 1　評価プロトコルとベースライン

- [共通評価プロトコル](EVALUATION_PROTOCOL.md) に盤面、打ち切り条件、用途別の seed 範囲を定義
- 6 方策の固定比較評価と、seed 別の結果・集計・代表リプレイの出力
- 低次元特徴量、盤面、HUD なし RGB の [学習用観測ラッパー](OBSERVATION_SPEC.md) と処理速度測定

## Phase 2　DQN と Double DQN の比較

- O1、各 100 万遷移、3 組の学習 seed での [対応比較](PHASE2_REPORT.md)
- 学習再開、開発評価、最終重みの固定比較、各段階のリプレイ出力

## Phase 3　O1-DDQN と O2-CNN-DDQN の比較

- 5 組の学習 seed での [固定比較と学習曲線](PHASE3_REPORT.md)
- 盤面の可逆圧縮、直近 2 世代の保存、モデル単体からのリプレイ作成

## Phase 4.0〜4.1　長期生存とネットワーク構造

- [体長別の衝突頻度と回避行動](PHASE4_0_REPORT.md) を診断し、盤面と Q 値を再生
- O2 を共通入力とする [既存 CNN・MLP・広域認識 CNN の比較](PHASE4_1_REPORT.md)

## Phase 4.2〜4.3　延長学習と衝突回避補助

- 開発評価で選定した広域 CNN の [100 万から 200 万遷移への延長](PHASE4_2_REPORT.md)
- モデルを固定し、開発 seed 限定で [盤面のみと尻尾考慮の衝突回避](PHASE4_3_REPORT.md) を比較
- 本格的な動画編集と最終評価用の 500 seed は後工程に残します。
