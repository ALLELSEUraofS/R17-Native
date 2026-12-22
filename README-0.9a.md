# R17 Native LLM 0.9a — 途中推論・合成の学習ゲート

2026-12-22 / work/llm-v0.9 / 0.9の同一開発系列、初回の実動接続。
0.5の既存ソース・NPZ・語彙ID・学習結果を保持する。OS 30は変更しない。
原典や以前のREADMEとSHA256SUMSは履歴として残す。

## 根源と実装範囲

入力を処理した後に関係を並べるだけではなく、途中の部分構造を観測し、
推論・合成候補を作り、その結果を次の再帰演算へ返す経路を加えた。
推論と合成の実行は学習後の飾りではない。中間状態から先の生成・
学習に作用する。固定の正解、人格、真名、助詞、外部AIを導入しない。

- 初期は従来どおり。LOSSが十分に下がった後、実験的に有効化する。
- Autoの既定は20バッチの平均LOSS < 4.0でON。閾値・窓幅は変更可能。
  一度ONになればラッチし、閾値変更時は再評価する。強制on/offは当該実行のみ。
  旧チェックポイントには過去のLOSS履歴がないため、勝手にONと判定しない。
- Native既存のDSGを途中の消費済み入力で再実行。独立CCEは既存cce_bridge.py
  の実演算を使用する。原文、観測位置、未知、概念候補・経路・類推を保持する。
  これは旧DSGのCCE Viewと同一ではない。
- Arrow V30は明示構文の入れ子・方向を維持する。端点が一致した実在する
  アロー同士だけを合成候補とし、端点一致を意味的成立とはしない。
  受信文と生成途中の文は別の文書として参照し、連結文字列を一つの意味にしない。
- TNSのFrame、PCSの明示的な結合観測を受け取れる独立入口を保持。
  TNSやPCSの自動判定・自律学習は未実装。未知は未知のままにする。
  人格・権限・意味主語は自動決定しない。
- Nativeへの作用は旧DSGフレーム更新に加え、独立した訓練可能な
  R09_in（14観測特徴×hidden、初期値ゼロ）を通す。方向別の入れ子、
  合成候補、CCEの経路や命題候補などを別軸で観測する最初の数値接続。
  これは完全な構造の代用品ではない。全グラフ・候補・来歴は
  reasoning-09a.jsonlに保存し、従来の7チャネル・14次元フレームを置換しない。
  既存パラメータ形状・語彙IDを変えず、旧NPZでは新アダプタだけゼロ初期化。
- 学習は既定20バッチごとに1サンプルの中間で、既に消費した接頭辞だけから
  観測を行い、以後の再帰・教師付き誤差へ作用させる。次の教師トークンは
  推論器への入力としない。生成では既定16トークンごとに更新。
  CPU NumPyとTorch GPU/BOTHの演算経路を追加した。
  GPU/BOTHはこの環境で実機未確認。

## 実行

    ./enok status
    ./enok train --CPU --steps 1000 --reasoning auto
    ./enok chat --CPU --reasoning auto
    ./enok generate 'A→(B→C)' --CPU --reasoning on --reasoning-stride 4
    ./enok chat --CPU --reasoning off

既存のGPUまたはBOTH設定も使用できる。

    ./enok train --GPU --steps 2000 --reasoning-loss 4.0 --reasoning-window 20
    ./enok train --BOTH --steps 2000 --reasoning-every 20

既存モデルを更新する前にはstate全体をバックアップ。0.9aは学習済み
モデルを同梱しない。新しいNPZメタデータとアダプタは旧読込器からは無視
されるが、旧読込器で再保存すると新パラメータが消えるため状態を退避する。

## 検証とコンパイル（0.5と同方式）

    python3 -m unittest test_reasoning09a tns.test_core arrow.test_core particle_power.test_core arrow_v30.test_core arrow_v30.test_native_bridge -v
    (cd legacy/core/affinity/core/cce && python3 -m unittest -v test_active_cce)
    python3 -m compileall -q .

0.9aの数値作用が学習されること、ON/OFF、旧NPZ読込、CPU学習・生成、
入れ子の向きが区別されることを確認した。GPU/BOTHのTorchシミュレーション
試験はtorchが導入されている場合のみ実行される。
バイトコード化は独立実行バイナリ化ではない。実行にはPythonとNumPyが必要。

## 未完事項

この版では自動文法発見・TNSの自己決定・概念同一性確定・自然言語の任意の
意味関係学習・一般的な架橋推論・全構造の可逆なニューラル演算、
汎用シロアリ検査の全面的な実作用、全会話/メール/語彙評価経路への
同一の途中推論適用は完成していない。既存のスコア・mail・peer経路を
勝手に変更しない。新しい観測特徴は意味や妥当性の代用品ではない。
初期閾値・試験頻度・効果は実験条件であり、品質向上を保証しない。
ログは入力原文を含むためstate/を公開しない。
