# Phase 5.0　Windows 実験進捗モニター

基準コミットは `4d69a2de1e6de512ae2c7e4d0dc11f968e484748`。Windows 版の Tkinter で、実験プロセスから独立して動く読み取り専用 GUI を実装した。ローカルに参考リポジトリが見つからなかったため、GitHub の [Tetris 進捗モニター](https://github.com/chisatohojo/Tetris-Learning-AI/blob/6d6e8df5c601df56af32ab498714e3fe306288fa/falling_blocks/evolution_monitor.py) を参照した。項目名と値の 2 列表示、進捗バー、出力先指定、単発表示を踏襲し、全体と現試行の進捗を別々に表示する。

## 起動と操作

[README のセットアップ](../README.md)を終えてから、ルートの **progress-monitor.bat** をダブルクリックする。作業ディレクトリはバッチの場所に切り替わり、`.venv` の `pythonw.exe` で GUI が起動する。通常の起動に学習モデルや CUDA は不要。右上の一覧から出力先を固定するか「フォルダー…」から選択できる。自動選択に戻すと通知元の変更を追跡する。

| 操作 | PowerShell |
|---|---|
| 自動追跡 | `.\progress-monitor.bat` |
| Phase 番号で固定 | `.\progress-monitor.bat --phase 5.0` |
| 任意の出力先で固定 | `.\progress-monitor.bat --output "outputs\phase5_0"` |
| 1 回だけ JSON 表示 | `.\progress-monitor.bat --once` |

- 状態を約 1 秒ごとに再読込する。通知元は工程変更時および約 6 秒ごとに書き込む。未起動時は「起動待ち」、破損時は「エラー」とし、次の正常な読込で復帰する。
- 実行中に更新が 20 秒を超えて途絶えたときや、通知元の終了・PID 再利用を検知したときは「更新途絶」とする。PID を照会できない場合は時刻で判定する。待機・完了・エラーは通知元の終了後も保持する。通知の生存確認だけでは内部処理の停滞までは判定できない。
- 学習速度は 1 秒以上の計測区間の増分から算出する。学習の残り時間は全体の残り遷移数を現在の速度で割った概算で、後続の評価やテスト時間は含まない。推定できない場合は「未確定」。経過時間は実行 ID 発行時からの実時間で、再開までの待機時間も含む。
- CPU、RAM、Windows コミット残量、対象ドライブの空き、GPU 使用率・温度・VRAM を約 5 秒ごとに取得する。RAM の空きは利用可能量。GPU は `nvidia-smi` の先頭デバイスで、取得不能な項目は「—」。成果物容量は選択先のファイルサイズ合計を約 10 秒ごとに計測する。リソース取得は GUI の別スレッドで行う。

## 通知の契約

実験側の [Progress](../src/snake_learning_ai/progress.py) が各出力先の `status.json` と、起動時の `outputs/current.json` を管理する。一時ファイルを書き終えてから同一ディレクトリで置換する。Windows で置換と読込が競合したときは短時間再試行する。更新の I/O エラーは `last_error` に記録し、学習更新を再実行しない。GUI は実験ファイルを書き換えない。

自動選択は最後に通知を開始した出力先を優先する。ポインターが利用できないときは `outputs/*/status.json` のうち更新時刻が最新のものを使う。並行実験は出力先を分け、各出力先の通知元は一つにする。旧 Phase のログは変換していない。

| v1 の主なフィールド | 意味 |
|---|---|
| `phase, run_id, pid, process_started, started, updated, ended` | Phase、実行 ID、通知元 PID と生成時刻、開始・最終更新・終了時刻。時刻は Unix 秒 |
| `stage, detail, waiting_reason, resume_condition, error` | 工程、補足、待機理由、再開条件、失敗内容 |
| `method, trial, seed, done_trials, total_trials` | 学習方式、試行名、学習 seed、完了・予定試行数 |
| `transitions, total_transitions, trial_steps, trial_total` | 全体と現試行それぞれの実績・予定。累積値で渡す |
| `unit, generation, updates, speed, remaining_s` | 単位、世代、現試行の最適化更新回数、毎秒の処理量、推定残り秒数 |
| `evaluated, total_evaluations, score, best, checkpoint` | 評価済み件数、予定数、直近・最高のエピソードスコア、最新保存先 |

新しい実験は専用フォルダーで `with Progress(...)` を開始する。学習の開始・再開ごとに `training` を呼ぶ。`completed_steps` は完了済み試行の合計に限定し、現試行の絶対値を `steps` に渡す。中断後は `resume=True` で通知の実行 ID を引き継ぐ。学習状態の復元は完全チェックポイントから行い、通知と保存時点がずれた場合も復元したカウンタを優先する。

```python
from snake_learning_ai.progress import Progress
from snake_learning_ai.training import evaluate

# trainer は初期化済み、または完全チェックポイントを復元済み
with Progress(folder, phase, resume=resuming, method="DDQN", total_trials=1,
              total_transitions=budget, total_evaluations=len(dev_seeds)) as p:
    p.training(name, seed, completed_steps=0, steps=trainer.steps,
               budget=budget, updates=trainer.updates, done_trials=0)
    trainer.advance(budget, progress=p)
    p.stage("saving")
    trainer.save(path)
    p.stage("trained", checkpoint=str(path), done_trials=1)
    p.stage("evaluation")
    rows, replay = evaluate(trainer, name, dev_seeds, progress=p)
    p.wait("評価終了", "集計ジョブの開始")
```

`Trainer.advance` は 32 遷移ごとと区間末にカウンタを渡す。評価は 1 エピソードごとに `evaluation(score)` を呼ぶ。独自のループでも `tick(steps, updates)` と `update(...)` を使える。GA・NEAT では例えば `unit="個体"` とし、評価済み個体数と `generation` を通知する。実験の乱数は通知に利用しない。

テストや集計など独立コマンドの間も通知を継続できる。次の例では専用の新しい出力先で開始し、同じ実行 ID で終了を記録する。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m snake_learning_ai.progress --phase demo --output outputs/monitor_test --stage test -- $py -m pytest -q
if ($LASTEXITCODE -eq 0) {
    & $py -m snake_learning_ai.progress --phase demo --output outputs/monitor_test --resume --stage done
}
```

コマンドの異常終了時は終了コードを伝播し、成功時は次工程待ちになる。`pilot / training / saving / trained / evaluation / aggregation / replay / test / commit / push` を必要に応じて切り替える。`waiting` は理由と再開条件が必須。学習進捗 100% でも全工程が終わるまで `done` を送らない。通知機能を内蔵したジョブを同じ出力先の通知コマンドで二重に包まない。

## Windows 動作確認

Python 3.10.6、Tk 8.6、RTX 3050 搭載環境で確認した。短時間の CPU 試験だけを実施し、本学習は開始していない。再試験には `.[test]` を導入し、次を実行する。[試験スクリプト](../examples/monitor_smoke.py)は毎回新しい `outputs/monitor_smoke_*` を作成する。

```powershell
.\progress-monitor.bat
.\.venv\Scripts\python.exe examples\monitor_smoke.py
```

| 確認項目 | 結果 |
|---|---|
| バッチ起動と表示 | 自動選択で 10,000 / 40,000 遷移、全体 25%、現試行 50% を確認 |
| 終了の独立性 | 1 万遷移時点で GUI を閉じても、別プロセスの CPU DDQN は 2 試行各 2 万遷移、開発評価各 5 件を完走 |
| 復元 | 1 万遷移で完全保存し再構築。各試行 2 万遷移で 4,873 更新を確認 |
| 自動更新と異常系 | 評価への切替、待機理由・再開条件、破損と復帰、Windows 読込競合、更新途絶、PID 再利用、GPU 取得不能、外部コマンド失敗をテスト |
| 結果の独立性 | 短い CPU 回帰試験で通知なし連続実行と通知あり復元実行の重み、損失、バッファ、評価リプレイが一致。Python、NumPy、PyTorch の乱数状態を確認 |
| 自動テスト | 作業前 84 件合格。実装後は既存 84 件と [新規 15 件](../tests/test_progress.py)の計 99 件合格、スキップなし |
| 保存データ | `outputs/phase2`、`phase3`、`phase4`、`phase4_2` 配下の 8,772 ファイルについて、相対パス、SHA-256、更新時刻が作業前後で一致 |
