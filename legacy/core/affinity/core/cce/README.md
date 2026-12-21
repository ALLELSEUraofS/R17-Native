# R17 CCE Repair v0.1 — e-Knockmate

R17 Workbench の意味ボード・概念結晶・候補探索を実際に接続した独立修復版。
従来の確認済み規則の推論器はそのまま保存し、その前段に未判定の候補を扱う演算経路を追加した。新規学習データ・固定回答の事前注入なし。

## 起動（Linux / Python 3.10+、標準ライブラリのみ）

    sh run.sh
    help
    text 恐怖！！？
    explore R3:3:8 1 64
    quit

新しい状態ファイルは `private-cce-repair/state.json`。旧Workbenchと分離。
旧Workbenchの状態を引き継ぐ場合、元ファイルを別名にコピーしたものを `sh run.sh --state COPY.json` で指定すること。元ファイルを直接更新しないこと。
その他の旧コマンドは README-original.md の説明を参照。新規コマンドと状態保存先は本書を優先。

## 演算経路

原文（UTF-8・記号保存）→複数の表記候補／意味ボード座標／概念ID候補→視点別・方向付きアロー／境界→候補経路・類推・命題候補。
既存のレビュー済み規則による推論は並列に残す。N/ F/ B/ T の辺を見失わず、探索結果そのものは N（候補）として返す。逆方向の探索を矢印の意味の逆転とは見なさない。
重みは同じ優先クラスの辺の探索順に利用。真偽や正答率へ変換しない。
入力文字列との一致は表記上の候補であり、同一概念の決定ではない。概念IDなしでも原意味ボードを直接探索可能。
R3はY/X座標（0〜8）の独立した循環盤。旧117セル盤はS/L名前空間に保持する。

## 操作

| 操作 | 内容 |
|---|---|
| text TEXT / capture FILE | 保存と候補探索 |
| query DOC [HOPS] [BUDGET] [PERSPECTIVE] | 保存原文を再探索 |
| node ID LABEL [TYPE] | 概念IDと表記を登録 |
| edge ID FROM RELATION TO SOURCE_REF [WEIGHT] | 任意の関係を登録。重み0〜1。出典は doc:ID[:START:END] または外部参照 |
| slots ID FILE | directions/particles/boundaries のJSONを登録 |
| bind EDGE FILE | source/target の direction/particle を選択 |
| explore ID [HOPS] [BUDGET] [PERSPECTIVE] | CCE、原意味ボード、境界を探索 |
| realize EDGE [SOURCE_TEXT] [TARGET_TEXT] | 構造命題候補、原文から抽出した表現を生成 |
| project ID SOURCE_P TARGET_P | 同じ概念IDの視点差分を抽出 |
| infer ID | 既存規則側と新しい候補探索 |
| flow FILE | 複数演算を出力参照で連結、読み取り専用 |

視点の横断は `explore ID 3 128 '*'`。現在の視点は `use CONTEXT PERSPECTIVE`。
slots の例：`{"directions":["始点","保存点"],"particles":["は","が"],"boundaries":[["枯渇","過剰"]]}`
bind の例：`{"source":{"particle":"が"},"target":{"particle":"へ"}}`

## 実演と回帰確認

    python3 demo.py
    python3 -m unittest -v test_active_cce
    sha256sum -c SHA256SUMS

demo.py は仮の原文と概念を一時状態に登録し、実際の演算を実行して表示する。製品コードに例文や答えを埋めていない。終了時に一時状態を削除する。
legacy-regression.txt は同梱エンジン6ファイルを原pre1のテスト環境に置いて実行した結果。
repair-test.txt は本修復版の統合試験結果。

## 今回の新設計と残件

- 原典の方向スロットを始点・終点の実際の端点に結び付ける。保存点は参照として維持する（任意の座標代数は未復元）。
- 境界の両側を実際の探索可能な対として構築。対照関係を否定・排他的真理とは決めない。
- 登録済みの原文・アローから前置／中間／後置の文字列パターンを抽出し、新しい語の組み合わせにも適用する。助詞は登録された候補と観測できた位置を使う。曖昧な助詞置換は未解決として返す。
- 視点別のアローを別々に保持し、同一ID上の共通・差分を抽出する。
- 既存グラフの任意の関係名から二辺の組合せパターンを検出し、未確認の類推候補も作る。自動的な真理・規則の登録はしない。
- 原典に完全な一般演算式がない部分の上記設計は新規実装。任意の自然言語の意味理解・文法・自律的な概念構築、保存点の演算則、感情平面と論理平面の完全な変換等を完成としない。
- 探索は有限予算、表現パターンは保存原文を参照した登録済み関係に依存する。未学習状態であらゆる関係を理解する機能ではない。

## 出典

- R17-workbench.zip：既存Workbenchを基礎。mate.py以外の既存エンジンは変更していない。SHA256SUMS-original は旧版の履歴で、修復後の照合には SHA256SUMS を使用。
- reasoning_board_v01.zip：board.pyとREADMEを原本のまま配置（117セル）。
- e-knockmate Git commit e5db0a1：os/a2.5/reasoning/semantic_board.py の原本を配置（9×9）。Git blob SHA-1: ccaf704171a9f83090131f4a6331b399ebd3592e。
- eKnockmate_CCE追加発掘資料庫_20261220.zip：CCE原典文章・コード抜粋をreference/に原本のまま保存。参考の旧固定命題テンプレートは演算経路から呼び出していない。
- 新設：active_cce.py（汎用接続・探索・表現抽出／生成・視点差分）、test_active_cce.py、demo.py、mate.pyの接続部分。原典の完全復元を装わない。

GitHubにはアップロードしていない。
