# e-Knockmate R17 Workbench

2026-12-20 / 個人開発用。Python 3.10+、Linux、標準ライブラリのみ。

## 起動

```sh
cd ~/e-KnockmateVault/R17/PC
unzip R17-workbench.zip
cd R17-workbench
./run.sh
```

端末で `help` を入力。終了は `quit`。引数の中の空白は引用符で囲む。
すべてローカル。ネットワーク、外部LLM、GPU不要。

学習状態は初期状態では空。終了しても `private-workspace/state.json` に残る。
他の独立したワークスペースは `./run.sh --state /path/to/new/state.json` で作れる。
既存の学習DBとは別形式なので同じファイルを指定しない。既存データは自動読込しない。

## 1. 原文を入れる

対話端末に次のように入力する（先頭のプロンプトは入力しない）。

```text
text 君は何を言っているんだ！！？
capture /path/to/my-document.txt
documents
inspect <document ID または一意の先頭部分>
surface <document ID または一意の先頭部分>
```

- 原文を全文・バイト単位で保持。空白・BOM・改行・引用・感嘆符を保存する。
- surface は実際の ArrowGraph に全文の順序、包含、引用範囲と記号の隣接を入れる。
  表記上の観測事実（T）と意味の候補（N）は別グラフ。
- inspect は現在の文脈・視点の**永続的な**CCEから既知の表記候補を検索し、既存関係と推論結果を照会する。単なる文字列一致は意味同一性の確定ではない。
- 初期状態に既知概念・教師データは入っていないので、初回の意味候補が空なのは正常。
  不明を答えで埋めない。未確認の候補から自動で学習しない。

一行入力以外はファイルを用いる。入力最大1MiB。UTF-8以外は拒否。
surface の詳細JSONは大きくなる場合がある。

## 2. 概念・関係・学習を操作する

```text
use my-world observer-A
node a 「A」
node b 「B」
edge e1 a relates_to b "my-source"
view a
review r1 e1 T reviewer-1 "実際に確認した根拠を記入"
view a
status
```

上記は操作の書式例であり、初期DBに登録されない。source_ref、reviewer、evidenceは自分の実際の資料に置き換える。
保存済み資料は `doc:ID` または文字範囲を選んで `doc:ID:開始:終了` と指定できる。
同じ概念ラベルでもIDが違えば別概念。視点・文脈は別スコープ。
node は概念の登録に過ぎない。edge は候補N。review で T/F/B/N の根拠イベントを追加する。
T はレビューの支持を表し、世界の真理を証明するわけではない。
F も含めて追記し、過去情報は消さない。

`rule RULE_ID EDGE1 EDGE2 OUTPUT pass|fail REVIEWER EVIDENCE`
で、二つの接続したT辺から導く規則をレビューできる。

既存Arrow Reasonerの仕様では、同じ関係の組合せについて
**異なる2経路以上のpassと反対の根拠なし**が適格条件。
第三の経路に対する `infer CONCEPT_ID` は学習された規則から候補Nを返す。
反対証拠が追加された時には元の演算器が規則の根拠経路を無効化する。
推論候補はそのまま教師にしない。

```text
concepts
walk a 3 out
infer a
status
```

既存CCE文書を読み込むには `import-cce FILE`。既存文脈と衝突したら止まる。
レビューや規則が入った文書は `import-cce FILE reviewed` によって明示的に採用する場合のみ読み込む。
その後 `use CONTEXT PERSPECTIVE` で切り替える。
`export FILE` はCCE文書の新規出力。反証の時系列を含めた完全な再現には **state.json** を保管すること。

## 3. 演算器を直接使う

```text
gates
gate New_And T B
gate X_rev N
ladder 35 70 566 neutral
ladder -47 566 3754 upbias
```

Ladderは既存pre3のladder_core.pyを使用。元のバイアス・丸めの実装を変更していない。

その他の既存APIも取り替えずに使用する。

`stage audit|review|heartful|humor|dialogue|then PAYLOAD.json [ORIGIN]`

PAYLOADは原モジュールの入力形式（route_lab.py の stage、各 modules の関数）に従う。
ORIGINは private_excerpt（既定）、paper_excerpt、synthetic。
これらは独立した構造注釈を必要とする。原文から感情・意図・真偽を決める機能はない。
生成した経路は候補であり、外部の操作を実行しない。レビュー段は照会のみ。

## 4. 操作をつないで遊ぶ

```text
flow examples/composition.json
```

例ファイルは編集できる演算の接続図であり、回答・学習データは含まない。
前段の出力を後段へ実際に渡す。演算の順序を変えても入力型が合えば実行できる。
JSON配列の各要素に id, op, args を指定。

参照形式: `{"$ref":"前段ID.出力フィールド.配列番号"}`。
例：推論候補をゲートへ渡す（現在の文脈に候補がある場合）。

```json
[
  {"id":"r","op":"infer","args":{"id":"a"}},
  {"id":"g","op":"gate","args":{"name":"X_rev","states":[{"$ref":"r.candidates.0.state"}]}}
]
```

flowの対応op:
- inspect / surface: args.document
- view / infer: args.id
- walk: args.id, hops, direction
- gate: args.name, states
- ladder: args.value, src, dst, mode
- audit, review, heartful, humor, dialogue, then: args.payload, origin

各段の解決後入力と出力をすべて返す。存在しない参照・型の不整合ではエラー。
自動的な意味変換や教師化、演算の結果による自動更新は一切しない。
flowは読取専用で、Route Labの旧並列比較や出口優先順位とは別機能。
個別段の入力条件は元の演算器に委ねる。

## 5. 設計上の境界

- 既存ファイルは改変しない。engines/ は依存パッケージから必要な実装を同一内容で同梱。
  Route Labのハッシュ照合で旧実装を確認してロードする。
- 新規コードは mate.py（接続・実行・保存）と起動スクリプト、演算接続の例のみ。
- 文章の自動意味理解、意味主語・発話者・関係の自律獲得は未実装。
  生文から既知概念を検索して実際の推論機へ照会する段階。
  未知概念の自動辞書獲得や自動ルール誘導を完成したとは扱わない。
- CCEの文生成テンプレート、既存の監査・Heartful等の規則を自然言語理解と混同しない。
  この起動端末に固定文章応答はない。
- ALLELSE・温羅の人格モデル化、人格学習、合議機能を提供しない。個別の実行空間を保持する。
- OSのroot管理、認証、各メイトの独立UID・ソケットは変更しない。
- 個人用資材。非公開原文・既存学習DB・テスト期待値・人格データを同梱しない。
  原典・依存コードの配布許可未確認につき公開Gitへそのまま上げない。
