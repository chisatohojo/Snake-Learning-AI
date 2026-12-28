# Snake-Learning-AI

複数の AI 手法を同じルール、seed、評価指標で比較するためのオリジナル Snake 環境です。Gymnasium 環境 `SnakeGrid-v0`、手動プレイ、リプレイに加え、6 種類のベースラインと 3 種類の学習用観測を提供します。

## 研究対象

学習・評価・操作は本リポジトリの内部シミュレータ `SnakeGrid-v0` で完結します。外部ゲームへの応用、画面キャプチャー、外部入力制御は研究対象外です。Phase 8.0 の RGB 画像学習は実施しません。内部描画、RGB フレーム出力、O3 観測と既存テストは維持します。

## Phase 14.0　動画編集用素材

研究と学習はPhase 13.2で終了しました。[素材の構成と書き出し手順](docs/PHASE14_0.md)をまとめています。ローカルの `artifacts/phase14-0/10-delivery/index.html` からプレビューできます。NN単独の最高は134点、397点の完全制覇映像は退路維持補助を併用した記録です。素材本体はGit管理外です。

## Phase 13.2　静的退路の重み付けと順位学習

同じ教師データと初期状態から、退路の補助損失を変えた15試行を比較しました。新規200環境のNN単独平均は、現行Z0が60.166点、喪失候補を重くしたZ1が59.300点、混在盤面を重くしたZ2が60.340点、順位学習Z3が59.231点です。Z3は混在盤面での退路順位を改善しましたが、自律得点の改善は確認できませんでした。

[研究報告](docs/PHASE13_2_REPORT.md) ・ [評価表](docs/phase13_2-results/results.csv) ・ [並列リプレイ](docs/phase13_2-results/viewer.html)（保存してブラウザで開けます）

正式評価15,000局のうち、再読込で5,900局の一致を確認しました。残り9,100局の再評価は打ち切りました。[対象の内訳](docs/phase13_2-results/verification_scope.csv)を公開しています。

## Phase 13.1　3行動の安全性と静的退路の補助学習

4段残差CNNを20試行で比較しました。新規200環境のNN単独平均は、通常模倣の継続で59.337点、両補助を加えると**61.175点**でした。対応差は＋1.838点で、5学習seedによる95%参考区間は−0.076〜＋4.149点です。補助ヘッドを削除しても正式評価12,500局の行動列と結果が一致しました。

[報告書](docs/PHASE13_1_REPORT.md) ・ [並列再生](docs/phase13_1-results/viewer.html) ・ [成績](docs/phase13_1-results/results.csv) ・ [対応比較](docs/phase13_1-results/effects.csv)

## Phase 13.0　残差CNNの4段と6段

同じ教師・同じ抽出順で各5試行を学習しました。新規200環境でのNN単独平均は4段56.596点、6段55.615点。体長70に達した局のうち80まで伸びた割合は42.76%と35.25%でした。6段は遠方の入力に強く反応しましたが、全方向衝突は減りませんでした。

[報告書](docs/PHASE13_0_REPORT.md) ・ [並列再生](docs/phase13_0-results/viewer.html) ・ [初手と後続の比較](docs/phase13_0-results/branches.html) ・ [集計表](docs/phase13_0-results/results.csv)

## Phase 12.10　U2の継続学習と新規教師の効果

新規200環境のNN単独平均は、U2が55.882点、保存済み教師での継続が57.264点、凍結U2による収集が57.603点、反復DAggerが57.048点でした。主比較の反復収集と保存済み教師による継続の差は−0.216点です。新しい経験を増やすだけで高体長の閉じ込めを防げる証拠は得られませんでした。

[研究報告とメモリ監視記録](docs/PHASE12_10_REPORT.md) · [並列リプレイ](docs/phase12_10-results/viewer.html) · [初手と後続方策の比較](docs/phase12_10-results/branches.html)

## Phase 12.9　退路を失った判断の訂正学習

U2が集めた盤面を固定し、退路を失った生徒に教師が別の退路維持手を示した標本を1〜2倍に増やしました。1.5倍のV2はNN単独で固定54.558点、新規55.744点でした。基準V0との差は固定−1.194点、新規＋2.256点です。重点化で独立診断の退路維持率は上がりましたが、得点向上は両環境で再現しませんでした。

[研究報告](docs/PHASE12_9_REPORT.md) ・ [対応比較](docs/phase12_9-results/intervals.csv) ・ [並列リプレイ](docs/phase12_9-results/viewer.html) ・ [初手の反実仮想比較](docs/phase12_9-results/branches.html)（HTMLを同じフォルダに保存すると相互に移動できます）

## Phase 12.8　L1のDAgger延長と退路判断

残差CNNのL1から学習を再開し、既存データの継続、新しい自律プレイの通常収集、退路を保つ手と失う手が混在する盤面の重点収集を比較しました。NN単独の平均は通常収集U2が固定55.752点・新規55.722点、重点収集U3が固定55.730点・新規56.572点でした。混在盤面の診断ではU3が改善しましたが、高体長の全方向衝突はU2のほうが少なくなりました。

[研究報告](docs/PHASE12_8_REPORT.md) ・ [対応比較](docs/phase12_8-results/intervals.csv) ・ [並列リプレイ](docs/phase12_8-results/viewer.html) ・ [初手の反実仮想比較](docs/phase12_8-results/branches.html)（HTMLは同じフォルダへ保存して開けます）

## Phase 12.7　高体長・退路喪失前の教師データ拡充

K2残差CNNの追加教師16枠のうち4枠を、通常、高体長、退路喪失前の未使用盤面に置換して比較しました。NN単独の固定平均は既存L1が54.176点、通常52.452点、高体長52.040点、退路重点51.338点でした。体長60以上の衝突を手数で補正した結果からも、現状はL1を維持します。

[研究報告](docs/PHASE12_7_REPORT.md) ・ [評価表](docs/phase12_7-results/results.csv) ・ [並列リプレイ](docs/phase12_7-results/viewer.html)

## Phase 12.6　収集済み教師データの配分

K2からの追加学習で、J2の収集済みデータを1バッチ8件から16件へ増やし、累積分を一様に使うL1が最も高得点でした。補助なし平均は固定54.176点、新規54.742点、最高120点。最新ラウンドの優先による一貫した改善は確認できませんでした。

[実験報告](docs/PHASE12_6_REPORT.md) ・ [対応比較](docs/phase12_6-results/intervals.csv) ・ [K2、J2、L1〜L3とB2の並列リプレイ](docs/phase12_6-results/viewer.html)（保存してブラウザで開く）

## Phase 12.5　K2残差CNNとDAgger

固定100環境・5学習seedでのNN単独平均は、追加前K2が46.912点、固定データで継続したJ0が49.032点、凍結K2の盤面を追加したJ1が51.758点、反復DAggerのJ2が52.196点でした。J1とJ2は新規100環境でも平均50点を超えました。反復による上積みは小さく、学習seedによって順位が変わります。

[実験報告と再現手順](docs/PHASE12_5_REPORT.md) ・ [方式別集計](docs/phase12_5-results/results.csv) ・ [K2、J0、J1、J2と教師B2の並列リプレイ](docs/phase12_5-results/viewer.html)（保存してブラウザで開く）

## Phase 12.4　重みを共有する反復と独立した残差層

同じ教師データと学習予算で、1手ごとに盤面の特徴を4回更新するCNNを比較しました。探索・行動マスクなしの固定M0平均は、従来のK0が39.532点、共有型K1が44.582点、独立型K2が46.912点です。K1の重みを固定し、推論だけ8回に増やすと開発平均は47.168点から0.684点に低下しました。

[研究レポート](docs/PHASE12_4_REPORT.md) ・ [対応比較と参考区間](docs/phase12_4-results/intervals.csv) ・ [並列リプレイと中間特徴の観察](docs/phase12_4-results/viewer.html)（保存してブラウザで開く）

## Phase 12.3　CNNの受容野と退路の判断

同じ教師データ、初期重み、抽出順でConv3の間隔を変えました。固定環境のNN単独平均は現行N0が39.532点、N1が35.648点、N2が33.782点。新規100環境でもN0が最高で、受容野の拡大だけでは平均50点に届きませんでした。

[研究レポート](docs/PHASE12_3_REPORT.md) ・ [学習seed別の比較](docs/phase12_3-results/paired.csv) ・ [3方式の並列リプレイ](docs/phase12_3-results/viewer.html)（保存してブラウザで開く）

## Phase 12.2　高体長での退路喪失を重点的に学ぶ

Phase 12.1のD2から同じ更新数で3ラウンド延長しました。CNN単独の固定平均は開始時42.227点、通常延長D3が40.483点、退路重点D4が41.223点です。D4はD3よりも体長40以上での体長調整後の再喪失頻度が低下しました。初回喪失は増え、平均50点には届きませんでした。

[研究レポート](docs/PHASE12_2_REPORT.md) ・ [学習seed別の対応比較](docs/phase12_2-results/paired.csv) ・ [退路の喪失と回復を追う並列リプレイ](docs/phase12_2-results/viewer.html)（保存してブラウザで開く）

## Phase 12.1　DAggerによる自律プレイの改善

生徒が自分で訪れた盤面で教師B2に再計画させ、通常模倣のモデルから3方式を各3試行で比較しました。CNN単独の固定平均は通常継続30.423点、体長調整32.340点、DAgger 42.227点。新規環境でもDAggerが40.477点で3方式中の最高でした。即時回避可能な衝突は減り、退路を維持する補助への依存は残りました。

[研究レポート](docs/PHASE12_1_REPORT.md) ・ [対応比較](docs/phase12_1-results/paired.csv) ・ [改善・悪化・補助付き制覇の並列リプレイ](docs/phase12_1-results/viewer.html)（保存してブラウザで開く）

## Phase 12.0　探索方策B2を模倣するCNN

身体順序と無餌経過を含む9面のCNNを、B2が実際に行動した256局で訓練しました。通常模倣は別の32局で教師と98.37%一致しましたが、CNN単独の固定平均は32.673点でした。重点模倣は希少な判断の予測を改善し、単独の固定平均は24.623点でした。通常模倣に静的な退路維持を加えると354.193点に達しました。

[実験レポート](docs/PHASE12_0_REPORT.md) ・ [自律評価](docs/phase12_0-results/results.csv) ・ [教師と生徒の並列リプレイ](docs/phase12_0-results/viewer.html)（保存してブラウザで開く）

## Phase 11.3　動く身体を考慮した経路探索

新規独立100局で、ビーム探索と残り3マスの全配置確認を組み合わせたB2が平均395.730点、60局制覇。前回方式のB0は平均376.320点、16局制覇でした。B2とHamiltonian Cycleがともに制覇した60局では、B2のほうが平均15,714手短く完走しました。

[実験レポート](docs/PHASE11_3_REPORT.md) ・ [全方式の比較](docs/phase11_3-results/summary.csv) ・ [代表リプレイ](docs/phase11_3-results/viewer.html)（保存してブラウザで開く）

## Phase 11.2　NNの順位付けと終盤探索

固定順のG4は平均377.210点。同距離だけにNNを使うと346.114点、退路を維持して餌に届く候補がないときだけG0に戻すと288.210点、両方で使うと246.320点だった。直進優先の2条件が平均370点を超えた。G4に残り2マスからの制覇探索を加えると、固定・新規の両環境で制覇が15/100から20/100に増えた。追加学習なし。

[研究報告](docs/PHASE11_2_REPORT.md) ・ [対応比較](docs/phase11_2-results/effects.csv) ・ [終盤探索](docs/phase11_2-results/search.json) ・ [並列リプレイ](docs/phase11_2-results/viewer.html)。HTMLは保存してブラウザで開く。

## Phase 11.1　退路確保と餌への経路探索

AS1の400万実遷移モデルを固定し、無餌100手から退路を維持して餌への静的BFS距離を優先した。平均得点は固定環境で121.064→231.462点、新しい環境でも123.962→232.854点。常時BFSで同距離時にQを使うG3は平均246.320点、NNを使わない固定順のG4は377.210点で、100件中15件を制覇した。経路がないときの選択方法も異なる。追加学習なし。

[報告書](docs/PHASE11_1_REPORT.md) ・ [集計CSV](docs/phase11_1-results/summary.csv) ・ [G0〜G4並列再生](docs/phase11_1-results/viewer.html) ・ [全制覇例](docs/phase11_1-results/clears/viewer.html)。リプレイはダウンロードしてブラウザで開く。

## Phase 11.0　退路を守る介入の効果

400万実遷移のAS1・AS2を固定し、退路を失って体長より狭い空間に入る手のうち、餌を取らない手だけを変更した。主比較のF3-E3はAS1で47.504→71.826点、AS2で46.666→67.164点。常に退路を優先するF3-E1は最高平均121.064点を記録したが、両方式の全件が無餌400手で終了した。固定seedを再利用した探索的評価で、推論時に内部情報を使う。追加学習は行っていない。

[報告書](docs/PHASE11_0_REPORT.md) ・ [集計CSV](docs/phase11_0-results/summary.csv) ・ [同一seedの並列リプレイ](docs/phase11_0-results/viewer.html)（ダウンロード後にブラウザで開く）

## Phase 10.9　AS2の400万実遷移と退路回復

[検証レポート](docs/PHASE10_9_REPORT.md) · [学習曲線](docs/phase10_9-results/learning.png) · [固定評価](docs/phase10_9-results/summary.csv) · [退路回復](docs/phase10_9-results/recovery.png) · [並列リプレイ](docs/phase10_9-results/viewer.html)

400万実遷移での単独平均はAS2が46.140点、AS1が45.696点でした。AS2は300万から循環が12件から5件に減り、体長60以上での退路回復率が43.78%から49.74%に上がりました。一方、体長60まで伸びたのは117件から98件に減りました。リプレイはHTMLを保存して開くと、同じ環境seedで方式・予算・推論補助を切り替え、退路喪失や回復の場面へ移動できます。

## Phase 10.8　AS2の300万実遷移と体長60以降の判断

[検証レポート](docs/PHASE10_8_REPORT.md) · [学習曲線](docs/phase10_8-results/learning.png) · [全条件の成績](docs/phase10_8-results/summary.csv) · [体長別到達率](docs/phase10_8-results/conditional.csv) · [並列リプレイ](docs/phase10_8-results/viewer.html)

300万実遷移の補助なし固定評価で、AS1は平均45.732点、AS2は46.374点でした。AS2に循環脱出と将来価値の下限制約を併用すると47.456点です。リプレイはHTMLを保存してブラウザーで開き、上下段の条件を選びます。体長60以上の衝突例では、最初の1手だけ変えて最大100手追跡した分岐も比較できます。

## Phase 10.7　身体順序を使うAS2の200万実遷移

[検証レポート](docs/PHASE10_7_REPORT.md) · [開発評価](docs/phase10_7-results/learning.png) · [固定評価](docs/phase10_7-results/summary.csv) · [対応差](docs/phase10_7-results/intervals.csv) · [並列リプレイ](docs/phase10_7-results/viewer.html)

200万実遷移の固定評価で、補助なしの平均はAS1が42.564点、AS2が43.276点でした。AS2に推論時の循環脱出を加えると45.066点、将来価値の下限制約も併用すると45.078点です。各条件は5試行×100環境seed。リプレイはHTMLを保存してブラウザーで開き、同一seedで上下の方式、学習時点、介入を選べます。盤面の数字は成長しない場合の最短解放手数です。

## Phase 10.6　保存済みAS1の推論時介入

[検証レポート](docs/PHASE10_6_REPORT.md) · [固定評価](docs/phase10_6-results/summary.csv) · [得点分解](docs/phase10_6-results/components.png) · [並列リプレイ](docs/phase10_6-results/viewer.html)

400万実遷移のAS1は固定500件で平均45.696点。将来価値の下限制約で45.722点、循環脱出で47.478点、併用で47.504点でした。補助付きの結果はAS1単独と区別しています。保存したHTMLをブラウザーで開くと、上下段の方策を個別に選べます。「次の介入」で行動変更、「U下限割れ」で補正対象、「初回再訪」で循環の検出位置に移動します。

## Phase 10.5　AS1の400万実遷移と衝突直前の価値推定

[検証レポート](docs/PHASE10_5_REPORT.md) · [学習曲線](docs/phase10_5-results/learning.png) · [固定評価](docs/phase10_5-results/summary.csv) · [下限逸脱の診断](docs/phase10_5-results/bounds.png) · [並列リプレイ](docs/phase10_5-results/viewer.html)

AS1の固定平均は300万の45.732点から400万の45.696点へほぼ横ばいでした。体長60以上は103件から123件、最高体長は84（81点）です。公開版HTMLを保存してブラウザーで開くと、全5試行の時点比較と衝突直前の実際の選択・安全な別行動を再生できます。「U下限割れ」は予測値が理論下限を下回った候補に移動します。診断は学習・正式評価の行動決定から分離しています。

## Phase 10.4　AS1を300万実遷移まで継続

[検証レポート](docs/PHASE10_4_REPORT.md) · [学習曲線](docs/phase10_4-results/learning.png) · [固定評価](docs/phase10_4-results/summary.csv) · [無餌循環](docs/phase10_4-results/cycles.png) · [並列リプレイ](docs/phase10_4-results/viewer.html)

200万から全5試行を延長し、固定500件の平均は42.564点から **45.732点** に向上しました。無餌循環は19件から14件に減少し、最大体長は80です。リプレイはHTMLを保存してブラウザーで開くと、同一seedで100万・200万・300万のプレイや、循環が発生・解消した例を比較できます。

## Phase 10.3　AS1を200万実遷移まで継続

[検証レポート](docs/PHASE10_3_REPORT.md) · [学習曲線](docs/phase10_3-results/learning.png) · [固定評価](docs/phase10_3-results/summary.csv) · [閉じ込めと見送り](docs/phase10_3-results/decisions.png) · [並列リプレイ](docs/phase10_3-results/viewer.html)

AS1の5試行を完全保存から各100万実遷移延長しました。固定平均は39.410点から42.564点へ上昇し、体長60に到達したのは500件中33件から65件に増えました。無餌循環も12件から19件へ増えています。ビューアを保存してブラウザーで開くと、同じ開発seedでの時点比較と、衝突5手前に別の手を選んだ場合を再生できます。

## Phase 10.2　Afterstate 型 Double DQN 正式比較

[実験報告](docs/PHASE10_2_REPORT.md) · [固定評価](docs/phase10_2-results/summary.csv) · [学習曲線](docs/phase10_2-results/learning.png) · [見送りの反実仮想](docs/phase10_2-results/branch_summary.csv) · [並列再生](docs/phase10_2-results/viewer.html)

各100万実遷移、5組の学習seedで、固定平均はAS1が39.410点、身体順序を加えたAS2が39.288点。両方式とも従来DDQN（Base 32.014点、Order 30.788点）より長く生存しました。候補生成は身体順序と既知報酬を使います。ビューアはHTMLを保存してブラウザーで開くと、同一seedの比較や、餌を見送った場合と初手で取得した場合を並列再生できます。

## Phase 10.1　Afterstate 型 Double DQN パイロット

[検証レポート](docs/PHASE10_1_REPORT.md) · [開発曲線](docs/phase10_1-results/pilot.png) · [処理時間](docs/phase10_1-results/timing.png) · [現在盤面と移動後 3 候補のリプレイ](docs/phase10_1-results/viewer.html)

同じ学習 seed 90101 で AS1 と AS2 を各 20 万実遷移まで試験しました。開発用 50 件の終点平均は AS1 18.68 点、身体順序を加えた AS2 19.72 点でした。単一 seed のパイロットで、正式な方式選定は保留しています。ビューアは保存してブラウザーで開き、候補の即時報酬と割引後の将来価値を確認できます。

## Phase 10.0　身体順序を 1 面加えた DDQN

[正式比較レポート](docs/PHASE10_0_REPORT.md) · [学習曲線](docs/phase10_0-results/performance.png) · [体長別の退路](docs/phase10_0-results/escape.png) · [同一 seed の並列再生](docs/phase10_0-results/viewer.html)

100 万遷移での固定 M0 は O2-Base 32.014 点、O2-Order 30.788 点でした。身体順序は行動選択に影響しましたが、平均得点の改善は確認できませんでした。標準構成は 7 面の広域 CNN-DDQN を維持します。並列再生は `viewer.html` を保存してブラウザーで開けます。

## Phase 9.0.6　高体長の退路喪失と循環

[診断レポート](docs/PHASE9_0_6_REPORT.md) · [退路と衝突の推移](docs/phase9_0_6-results/escape.png) · [3 行動の並列再生](docs/phase9_0_6-results/viewer.html) · [Afterstate 事前設計](docs/AFTERSTATE_DESIGN.md)

重みを固定した P0・P1・P2 で開発用 750 エピソードを診断しました。体長 30 以上で尻尾への経路を失った一手の直前は、703 盤面すべてで経路を残せる別手がありました。実行方策は最大 Q の M0 のままです。ビューアを保存して開くと、身体の順番、成長しない場合の解放予定手数、空き領域の分断を初手ごとに確認できます。

## Phase 9.0.5　Q 値が拮抗した盤面での再検証

[結果と再現手順](docs/PHASE9_0_5_REPORT.md) · [選択結果](docs/phase9_0_5-results/choices.csv) · [閾値別の傾向](docs/phase9_0_5-results/gaps.png) · [3 行動を並列再生](docs/phase9_0_5-results/viewer.html)

同じ開発軌跡から新たに 23,617 盤面を抽出しました。Q 上位 2 手のうち 10 手危険度が低い手に初手だけ変えると、最大 Q に比べて 10 手以内の衝突は差し引き 20 件減り、50 手以内では 53 件増えました。前回の安全手ペアで見えた正解率の差は縮小し、Wide-A を除くと逆転しました。実行方策は引き続き M0 です。

## Phase 9.0.4　即時衝突を除いても危険を予測できるか

[診断レポート](docs/PHASE9_0_4_REPORT.md) · [予測精度](docs/phase9_0_4-results/metrics.csv) · [盤面内の比較](docs/phase9_0_4-results/pairs.csv) · [3 行動の並列再生](docs/phase9_0_4-results/viewer.html)

P2 の重みを固定し、開発用 250 エピソードの全期間から 6,186 盤面を抽出しました。未選択手から即時衝突を除くと、ROC-AUC は 10 手で 0.660、50 手で 0.585 でした。同じ盤面で安全な方向を選ぶ正解率は、Q 値順位を一貫して上回りませんでした。HTML を保存して開くと、予測が当たる例と外れる例を同じ初期状態から再生できます。

## Phase 9.0.3　衝突予測を補助学習にした DDQN

[実験レポート](docs/PHASE9_0_3_REPORT.md) · [性能比較](docs/phase9_0_3-results/comparison.csv) · [学習曲線](docs/phase9_0_3-results/learning.png) · [予測の校正](docs/phase9_0_3-results/calibration.png) · [リプレイ](docs/phase9_0_3-results/viewer.html)

同じ 400 万遷移の完全保存（P0）から 100 万遷移ずつ継続しました。固定 M0 平均は標準 DDQN（P1）の 36.054 点に対し、10 手・50 手衝突予測を学習した P2 が 23.970 点で、5 組とも P2 が下回りました。M0 は Q 値だけで行動を選びます。

公開 HTML を保存して開くと、P0・P1・P2 の同一盤面を比較できます。上部の分岐例では、行動別予測と一手だけ変えた場合の実測を並べて確認できます。全試行の継続区間を 10 万刻みで再生するローカル版は `outputs/phase9_0_3/video/viewer.html` にあります。

## Phase 9.0.1〜9.0.2　500 万遷移と衝突前の分岐

[継続学習の結果](docs/PHASE9_0_1_REPORT.md) · [反実仮想分析](docs/PHASE9_0_2_REPORT.md) · [5 時点の比較](docs/phase9_0_1-results/comparison.csv) · [分岐グラフ](docs/phase9_0_1-results/branches.png) · [並列リプレイ](docs/phase9_0_1-results/viewer.html)

Wide-A〜E に各 100 万遷移を追加しました。固定評価の NN 単独平均は 400 万の 38.620 点から 500 万の 36.054 点へ下がりました。500 万での衝突 489 件中、直前に別の手を選んで 10 手以上延命できたのは 186 件です。分岐では最初の一手のみを変更し、以降は同じモデルで最長 100 手追跡しました。

公開版 HTML を保存して開くと、共通の開発盤面で 100 万刻みの 5 時点、A〜E、M0〜M2 を比較できます。分岐例のボタンから衝突までの手数と代替手を選び、「並列再生」で静的な到達領域と実際の展開を確認できます。全試行・全方式の 10 万刻みの記録は `outputs/phase9_0_1/video/viewer.html` にあります。

## Phase 9.0　広域 CNN-DDQN を 400 万遷移まで継続

[実験レポート](docs/PHASE9_0_REPORT.md) · [学習曲線](docs/phase9_0-results/learning.png) · [固定比較](docs/phase9_0-results/comparison.csv) · [体長別分析](docs/phase9_0-results/length.png) · [リプレイ](docs/phase9_0-results/viewer.html)

Phase 4.2 の完全チェックポイントを使い、Wide-A〜E に各 200 万遷移を追加しました。固定 100 seed での NN 単独平均は 100 万で 32.014 点、200 万で 36.714 点、300 万で 37.658 点、400 万で 38.620 点です。200 万から 400 万で体長 60 以上への到達は 10/500 件から 28/500 件に増えました。

公開版 HTML を保存してブラウザで開くと、4 時点・A〜E・M0〜M2 を同じ開発盤面で比較できます。Wide-A の M0 は 10 万刻みで、全試行・全方式の 10 万刻みの記録は `outputs/phase9_0/video/viewer.html` で確認できます。

## Windows でのセットアップ

Python 3.10 以上を使用します。VS Code では Python インタープリターに `.venv\Scripts\python.exe` を選択します。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\python.exe -m pytest
```

学習・評価だけを実行する場合は `pip install -e .`、画面表示や RGB 出力も使う場合は `pip install -e '.[render]'` を選べます。`[test]` には描画テスト用の依存関係も含まれます。

## Phase 5.0　実験の進捗モニター

セットアップ後、リポジトリ直下の **`progress-monitor.bat` をダブルクリック**します。Tkinter を含む Windows 版 Python と `.venv` の環境を使います。モニターは読み取り専用です。いつでも閉じられ、学習は独立して続きます。

起動時は最新の通知元を自動選択します。上部の一覧で出力先を固定でき、一覧にない場所は「フォルダー…」で選べます。「自動（現在の実験）」に戻すと、次の実験も追跡します。

```powershell
.\progress-monitor.bat --phase 5.0
.\progress-monitor.bat --output "outputs\phase5_0"
.\progress-monitor.bat --once
```

`--once` は GUI を開かずに現在の表示内容を JSON で出力します。通知は通常 6 秒ごとです。実行中に 20 秒を超えて更新が途絶えると「更新途絶」を表示します。学習が 100% に達しても、評価やテストなどが続く場合があります。

[実験側の通知方法と動作確認](docs/PHASE5_0_REPORT.md)に短い CPU 試験の手順があります。過去の Phase のログだけでは進捗は表示されません。

## Phase 5.1　ハイブリッド DDQN

[結果と再現手順](docs/PHASE5_1_REPORT.md) · [固定比較表](docs/phase5_1-results/comparison.csv) · [学習曲線](docs/phase5_1-results/learning.png) · [入力比較ビューア](docs/phase5_1-results/viewer.html)

広域 CNN に衝突危険度 3 要素（H1）または O1 全 11 要素（H2）を結合しました。固定比較で直前に安全な手があった衝突は、各 500 件中 H0 の 371 件から H1 の 21 件、H2 の 8 件に減りました。一方で全方向が衝突する局面での終了が増え、平均スコアは H0 が最も高くなりました。

`docs/phase5_1-results/viewer.html` をローカルで開くと、同じ開発 seed・学習時点の H0 / H1 / H2 を手数を保って切り替えられます。選択した手が一方の再生範囲を超える場合は、その最終手を表示します。全時点のローカル版は `outputs/phase5_1/video/viewer.html` です。

## Phase 5.2　行動マスク付き DDQN

[結果と再現手順](docs/PHASE5_2_REPORT.md) · [全 9 条件](docs/phase5_2-results/comparison.csv) · [学習曲線](docs/phase5_2-results/learning.png) · [失敗分析](docs/phase5_2-results/failures.png) · [リプレイビューア](docs/phase5_2-results/viewer.html)

T は学習時、M は推論時の候補選択方式です。0 は全行動、1 は盤面だけで衝突を避ける方式、2 は空く尻尾も考慮する方式です。全モデルに同じ O2 盤面観測を与えます。

`docs/phase5_2-results/viewer.html` を保存して開くと、同一の開発 seed で学習方式と評価方式を個別に切り替えられます。薄橙の行は除外された候補、▶ は実際の選択です。「次の介入」でマスクによって選択が変わる手へ移動します。全時点版は `outputs/phase5_2/video/viewer.html` にあります。

## Phase 6.1　割引率比較

[結果と再現手順](docs/PHASE6_1_REPORT.md) · [固定比較表](docs/phase6_1-results/comparison.csv) · [学習曲線](docs/phase6_1-results/learning.png) · [学習安定性](docs/phase6_1-results/stability.png) · [リプレイビューア](docs/phase6_1-results/viewer.html)

広域 CNN・O2・マスクなし DDQN で割引率だけを変更しました。主評価の NN 単独推論では γ=0.990 が平均 32.01 点で最高でした。γ=0.999 は平均生存手数が最長でしたが、無餌循環が 500 件中 58 件あり、体長 40 以上への到達率は 22.6% でした。

`docs/phase6_1-results/viewer.html` をローカルで開くと、同じ開発 seed で G0（0.990）・G1（0.995）・G2（0.999）と、M0・M1・M2 を個別に切り替えられます。全時点版は `outputs/phase6_1/video/viewer.html` に保存しています。

## Phase 6.2　報酬設計と無餌循環

[結果・再現手順](docs/PHASE6_2_REPORT.md) · [9 条件の比較](docs/phase6_2-results/comparison.csv) · [学習曲線](docs/phase6_2-results/learning.png) · [循環の分析](docs/phase6_2-results/cycles.png) · [リプレイ](docs/phase6_2-results/viewer.html)

広域 CNN・O2・γ=0.990 の DDQN で学習時の報酬だけを変えました。NN 単独の平均スコアは既存 R0 が 32.014、時間ペナルティ R1 が 28.660、再訪ペナルティ R2 が 28.108 点でした。R2 の無餌循環は 500 件中 3 件でしたが、1 試行で盤面によらず直進する挙動が生じました。

`docs/phase6_2-results/viewer.html` を開くと、同じ seed で R0〜R2 と M0〜M2 を比較できます。各手のゲーム報酬と学習用換算を確認し、「循環の開始」で身体順序まで一致する再訪へ移動できます。全時点版は `outputs/phase6_2/video/viewer.html` にあります。

## Phase 7.1　NEAT で構造と重みを進化

[実験レポート](docs/PHASE7_1_REPORT.md) · [対応比較](docs/phase7_1-results/paired.csv) · [構造の変化](docs/phase7_1-results/complexity.png) · [進化リプレイ](docs/phase7_1-results/viewer.html)

11 入力・隠れノードなしの 32 個体から開始し、5 試行で 1,000 万遷移を実行しました。全試行で GA より初回の餌獲得が早く、200 万遷移の NN 単独平均は NEAT が 0.632 点、GA が 2.528 点でした。

公開版 HTML をブラウザで開くと、NEAT・GA・O1-DDQN を切り替えられます。NEAT では接続を選んで重みと有効状態を確認できます。全完了世代を収録したローカル版は `outputs/phase7_1/video/viewer.html` です。

## Phase 7.0　遺伝的アルゴリズムで重みを進化

[実験レポート](docs/PHASE7_0_REPORT.md) · [固定評価](docs/phase7_0-results/comparison.csv) · [学習曲線](docs/phase7_0-results/learning.png) · [進化リプレイ](docs/phase7_0-results/viewer.html)

O1 の 11 入力と 128 × 128 の隠れ層を共通にし、ランダム初期化から 32 個体の GA を 5 試行実行しました。100 万遷移予算での NN 単独平均は GA が 0.702 点、O1-DDQN が 26.914 点でした。GA を 200 万まで進めた結果は 2.528 点です。

リプレイ HTML を保存してブラウザで開き、初期個体、学習予算、A〜E、M0〜M2 を切り替えます。GA には行動選好値・世代・親・変異箇所数、DDQN には Q 値を表示します。全完了世代の首位を含むローカル版は `outputs/phase7_0/video/viewer.html` です。

## Phase 6.4　標準 DDQN の最終隠れ層

[比較レポート](docs/PHASE6_4_REPORT.md) · [固定評価](docs/phase6_4-results/comparison.csv) · [学習曲線と 10 組の対応差](docs/phase6_4-results/learning.png) · [リプレイ](docs/phase6_4-results/viewer.html)

標準構成には R0・γ 0.990・O2・広域 CNN・ReLU のマスクなし DDQN を推奨します。100 万遷移の NN 単独評価は ReLU が 32.062 点、最終隠れ層を Leaky ReLU にした場合は 30.653 点でした。持続的不活性化はどちらも 0/10 試行で、予防効果は未確認です。

HTML をローカルで開くと同一盤面で A〜J、活性化関数、評価補助を切り替えられます。D と F では学習時点も比較できます。全保存時点版は `outputs/phase6_4/video/viewer.html` にあります。

## Phase 6.3　ReLU の不活性化と追加 seed 比較

[実験結果と再現手順](docs/PHASE6_3_REPORT.md) · [新旧比較](docs/phase6_3-results/comparison.csv) · [活性化の推移](docs/phase6_3-results/activation.png) · [ユニット別ヒートマップ](docs/phase6_3-results/heatmap.png) · [リプレイ](docs/phase6_3-results/viewer.html)

R2-D を再現し、最終隠れ層の全出力ゼロを 13,000 遷移で初めて観測しました。新規 5 組では同じ現象は検出されず、NN 単独の平均点は既存報酬 32.110、再訪ペナルティ 31.808 でした。旧試行と新規試行は別に集計しています。

`docs/phase6_3-results/viewer.html` をローカルで開き、D1 の「12,000」と「13,000」を切り替えると、同じ手の 128 ユニットと Q 値を確認できます。D3 は最終隠れ層に Leaky ReLU を使った短期対照です。全診断時点版は `outputs/phase6_3/video/viewer.html` にあります。

## 手動プレイとリプレイ

```powershell
.\.venv\Scripts\python.exe -m snake_learning_ai play --seed 42 --fps 12 --record outputs/play.json
.\.venv\Scripts\python.exe -m snake_learning_ai replay outputs/play.json --human --fps 6
.\.venv\Scripts\python.exe -m snake_learning_ai replay outputs/play.json
```

矢印キーまたは WASD で方向を変え、`+` / `-` で速度を変更します。ゲーム終了後は結果画面を表示し、`Esc` またはウィンドウを閉じる操作で終了します。`--record` を指定した場合は、途中で閉じたときも入力済みの行動を保存します。リプレイには盤面設定、エピソードの seed、各手の相対行動が含まれます。

## ゲームルールと Gymnasium API

- 初期盤面は 20 列 × 20 行、初期体長は 3、初期方向は東です。`GameConfig` で幅（3 以上）と高さ（2 以上）を変更できます。CLI では `--width` と `--height` を使います。
- 行動は `0` 直進、`1` 左折、`2` 右折です。餌は空きマスから一様に選ばれ、獲得するたびに体長が 1 増えます。プレイ中の盤面には餌が 1 個あり、全マスを埋めるとクリアです。
- 壁または体との衝突で終了します。通常移動で尻尾が空くマスには入れます。衝突時は最後に有効だった盤面と方向を返します。
- 連続して餌を取らずに 400 回移動すると打ち切ります。餌を取るとカウントが 0 に戻ります。`GameConfig(max_steps_without_food=...)` または CLI の `--no-food-limit` で設定でき、Python の `None` または CLI の `0` で無効化できます。
- 観測は `board` と `direction` の辞書です。`board` は形状 `(高さ, 幅)` の `uint8` で、値は `0` 空き、`1` 頭、`2` 体、`3` 餌です。`direction` は `0` 北、`1` 東、`2` 南、`3` 西です。
- 報酬は餌 `+1.0`、衝突 `-1.0`、通常移動 `0.0` です。クリアの手は餌の報酬、打ち切りの手は通常移動の報酬を使います。`Rewards` で変更でき、スコアは獲得した餌の数です。

```python
import gymnasium as gym
from snake_learning_ai import ENV_ID, GameConfig, Rewards

with gym.make(
    ENV_ID,
    config=GameConfig(width=20, height=20, max_steps_without_food=400),
    rewards=Rewards(food=1.0, collision=-1.0, move=0.0),
    render_mode=None,
) as env:
    observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step(0)
```

Gymnasium のモジュール指定付き ID `gym.make("snake_learning_ai:SnakeGrid-v0")` でも生成できます。衝突とクリアは `terminated`、無餌打ち切りは `truncated` で通知します。`reset()` で seed を省略した場合も、リプレイに使用できる実際の seed を `info["seed"]` で返します。[Gymnasium Env API](https://gymnasium.farama.org/api/env/)

### RGB フレーム

```python
from pathlib import Path

import gymnasium as gym
import numpy as np

with gym.make("snake_learning_ai:SnakeGrid-v0", render_mode="rgb_array") as env:
    env.reset(seed=42)
    frame = env.render()  # (高さ, 幅, 3) の uint8 RGB 配列
    Path("outputs").mkdir(exist_ok=True)
    np.save("outputs/frame.npy", frame)
```

ウィンドウ表示には `render_mode="human"` を使います。ヘッドレス実行の `render_mode=None` では描画ライブラリを読み込みません。学習用の HUD なし RGB 画像は `RGBObservation` で取得できます。

## ヘッドレス評価

```powershell
.\.venv\Scripts\python.exe -m snake_learning_ai evaluate --episodes 100 --seed 42 `
  --csv outputs/results.csv --json outputs/results.json
.\.venv\Scripts\python.exe -m snake_learning_ai evaluate --episodes 20000 --seed 0
```

CLI はエピソードごとに連続する seed を使い、方策用の乱数は環境用の乱数から分離します。独自方策は `snake_learning_ai.evaluation.evaluate_episode(env, policy, seed=...)` に、観測を受け取って行動を返す関数として渡せます。`write_results` で CSV または JSON を保存できます。

| 項目 | 意味 |
| --- | --- |
| `food_eaten` | 獲得した餌の数 |
| `length` | 最終体長 |
| `occupancy` | 最終体長 ÷ 全マス数（0〜1） |
| `steps` | 衝突した手を含む `step()` の呼び出し数 |
| `survival_steps` | 衝突せずに移動した手数 |
| `end_reason` | `wall_collision`、`self_collision`、`board_filled`、`no_food_limit` |
| `won` | 全マス占有でクリアしたか |
| `seed` | エピソード開始時の seed |
| `duration_seconds` | リセットから終了までの実測秒数（方策と環境を含む） |

スループット計測では CSV・JSON の書き出し時間を含めません。比較時は盤面設定、打ち切り条件、評価 seed、実行モード、依存関係のバージョンを揃えます。再現性の検証では実測時間を除いて指標を比較します。

## 固定 seed でのベースライン比較

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[analysis]'
.\.venv\Scripts\python.exe -m snake_learning_ai compare --output outputs/phase1/comparison --plots
.\.venv\Scripts\python.exe -m snake_learning_ai benchmark-observations --output outputs/phase1/observation-benchmark
```

`compare` は各方策を同じ 100 seed で実行し、seed 別の CSV・JSON、集計表、代表リプレイを指定ディレクトリに保存します。`--plots` でスコア分布、クリア率、餌獲得効率の比較図を生成します。短い確認には `compare --split development --limit 3` を使えます。

[Phase 1 実装・検証レポート](docs/PHASE1_REPORT.md) · [評価プロトコル](docs/EVALUATION_PROTOCOL.md) · [観測仕様](docs/OBSERVATION_SPEC.md) · [Phase 0 レポート](docs/PHASE0_REPORT.md) · [ロードマップ](docs/ROADMAP.md)

## Phase 2　DQN と Double DQN

学習には PyTorch 2.9.1 と psutil、集計図には Matplotlib を使います。以下はプロジェクトのルートから実行します。GPU パイロットには CUDA 対応版の PyTorch が必要です。

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[train,analysis]'
.\.venv\Scripts\python.exe -m snake_learning_ai.training pilot --device cpu
.\.venv\Scripts\python.exe -m snake_learning_ai.training pilot --device cuda
.\.venv\Scripts\python.exe -m snake_learning_ai.training train --device cpu
.\.venv\Scripts\python.exe -m snake_learning_ai compare --output outputs/phase2/baselines
.\.venv\Scripts\python.exe -m snake_learning_ai.training_report
```

`train` は対応する学習 seed ごとに DQN と DDQN を逐次実行します。既定の保存先は `outputs/phase2` です。同じコマンドで再開すると、試行別に最後の保存済み区間から続行します。新たな実験には `train` と `training_report` の両方で別の `--root` を指定してください。チェックポイントを全件保持するため、6 試行で約 11 GiB を使用します。

`training_report` は各試行の学習記録を集計し、リプレイの再生結果を照合して比較表と図を生成します。出力先は `--output` で指定できます。

[Phase 2 レポート](docs/PHASE2_REPORT.md) · [学習設定](src/snake_learning_ai/configs/training-v1.json) · [比較結果とリプレイ](docs/phase2-results)

## Phase 3　O1-DDQN と O2-CNN-DDQN

Phase 2 の学習依存関係と CUDA 対応の PyTorch 2.9.1 を使います。比較には Phase 2 の `outputs/phase2/DDQN-A`、`DDQN-B`、`DDQN-C` の保存データを使用します。保存先が異なる場合は `compare` と `phase3_report` に `--phase2` を渡します。

```powershell
.\.venv\Scripts\python.exe -m snake_learning_ai.phase3 pilot --device cpu --threads 4
.\.venv\Scripts\python.exe -m snake_learning_ai.phase3 pilot --device cuda
.\.venv\Scripts\python.exe -m snake_learning_ai.phase3 train --device cuda
.\.venv\Scripts\python.exe -m snake_learning_ai.phase3 compare --device cuda
.\.venv\Scripts\python.exe -m snake_learning_ai.phase3_report --verify-models
```

`train` は CPU で DDQN-D/E、指定したデバイスで CNN-A/B/C/D/E を順番に実行します。保存先の既定値は `outputs/phase3` です。中断後は同じコマンドで最新の検証済みチェックポイントから再開します。`compare` は全試行の完了を確認し、既存の 3 試行からモデルを抽出して全 16 方策の固定比較を行います。チェックポイントとモデルは Git 管理外です。

### モデル単体での再生

モデルには重み、ネットワーク構成、試行名、学習 seed と遷移数が含まれます。次の例では 50 万遷移時点のモデルを開発用 seed で実行し、行動列を記録してから画面で再生します。保存済みの代表リプレイは 2 行目だけで再生できます。

```powershell
.\.venv\Scripts\python.exe -m snake_learning_ai.phase3 record --device cuda --model outputs/phase3/CNN-A/models/model-0500000.pt --seed 1000000 --output outputs/phase3/example.json
.\.venv\Scripts\python.exe -m snake_learning_ai replay outputs/phase3/example.json --human --fps 30
```

[Phase 3 レポート](docs/PHASE3_REPORT.md) · [試行設定](src/snake_learning_ai/configs/phase3.json) · [代表リプレイ一覧](docs/phase3-results/replays.csv)

## Phase 4.0〜4.1　衝突診断と O2 のネットワーク比較

[失敗原因](docs/PHASE4_0_REPORT.md) · [構造比較](docs/PHASE4_1_REPORT.md) · [構成](src/snake_learning_ai/configs/phase4.json) · [比較表](docs/phase4-results/summary.csv)

[行動リプレイ](docs/phase4-results/viewer.html) はファイルを保存し、ブラウザで開きます。ネットワーク接続やモデルは不要です。左右キーで 1 手ずつ、ボタンで終了直前の 4 時点へ移動できます。[リプレイ一覧](docs/phase4-results/clips.csv) の JSON は従来の CLI で再生できます。

再実験には Phase 3 と同じ PyTorch・CUDA 環境、分析依存関係、およびローカルの `outputs/phase2` と `outputs/phase3` の保存データが必要です。次のコマンドはリポジトリのルートで実行します。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m snake_learning_ai.diagnostics initial
& $python -m snake_learning_ai.failure_report initial
& $python -m snake_learning_ai.phase4_media --initial
& $python -m snake_learning_ai.phase4 pilot --device cpu
& $python -m snake_learning_ai.phase4 pilot --device cpu --threads 4
& $python -m snake_learning_ai.phase4 pilot --device cuda
& $python -m snake_learning_ai.phase4 train --devices cuda cuda
& $python -m snake_learning_ai.diagnostics new
& $python -m snake_learning_ai.phase4 compare
& $python -m snake_learning_ai.diagnostics fixed
& $python -m snake_learning_ai.failure_report all
& $python -m snake_learning_ai.phase4_report
& $python -m snake_learning_ai.phase4_media
```

`train` のデバイス順は B・C です。同じコマンドで未完了試行の検証済みチェックポイントから再開します。A のモデル・開発評価・固定比較は Phase 3 の保存分を読みます。`compare` は延長候補を開発評価で選んでから B・C の固定比較を行います。延長学習は実行しません。

新規試行の復元用データ、全手の診断、時点別モデルは Git 管理外の `outputs/phase4` にあります。`phase4_media` で同一開発 seed の全時点を含む `outputs/phase4/video/viewer.html` と公開用の抜粋版を生成します。初期分析の `--initial` は O1 と A の抜粋だけで公開用ビューアを更新します。

## Phase 4.2〜4.3　延長学習と衝突回避補助

[延長学習](docs/PHASE4_2_REPORT.md) · [衝突回避補助](docs/PHASE4_3_REPORT.md) · [更新版ビューア](docs/phase4_2-results/viewer.html) · [収録例](docs/phase4_2-results/clips.csv)

更新版 HTML を保存してブラウザで開くと、同じ試行・seed の 100 万、150 万、200 万遷移を切り替えられます。補助の比較では M0・M1・M2 ボタンで手数を保ったまま移動できます。介入後は局面が異なる場合があります。薄橙の行は除外候補です。「次の介入」で、最大 Q 値から実際に選択を変更した手に移動できます。

再実験は Phase 4.1 と同じ環境で行います。Wide-A〜E の 100 万遷移の完全チェックポイント、既存の Phase 3・4 出力と診断記録を参照します。元の設定は維持し、停止地点を別途 200 万遷移に設定します。中断した場合は同じ `train` コマンドで新しい保存先の最新世代から再開します。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m snake_learning_ai.phase42 check
& $python -m snake_learning_ai.phase42 train
& $python -m snake_learning_ai.phase42 compare
& $python -m snake_learning_ai.phase42_report
& $python -m snake_learning_ai.phase43
& $python -m snake_learning_ai.phase43_report
& $python -m snake_learning_ai.phase42_media
```

`phase42 compare` では通常推論のみを固定 100 seed で評価します。`phase43` は開発 50 seed 限定の推論実験です。出力は `outputs/phase4_2/` 以下に分離し、補助評価の詳細は `assistance/`、全時点版の再生資料は `video/viewer.html` に保存します。
