# R17 Native Language Model v0.3 — Clean Edition
e-Knockmate 独自言語モデル / 新規育成用
2026-12-21

## 0. このZIPについて

独立した新規インストール版。既にある v0.1 / v0.2 / v0.3 を必要とせず、
既存のモデルを上書きしません。既存LLMを応答エンジンとして使うのではなく、
自分自身の学習済みネットワークで次の言語単位を生成します。

出荷時の状態：
- 学習済み重み・チェックポイントなし
- 学習した語彙・関係グラフなし
- 私有文書・会話履歴・メールDB・教師データ・API設定なし
- documents/ と state/ は空（空ディレクトリとして収録）
- 基本演算、構造用の記号、固定の演算規則、旧演算器のソースと設計資料・
  同梱例は保持。これらは自動で学習されません。
- ALLELSE / 温羅を人格モデルとして初期化・追加する処理はありません。

以前の v0.3 アップグレードZIPには本体が入っていなかったため、
会話で提供した v0.1 のソースを再構成し、保存済みの v0.2・v0.3 更新器を適用。
旧版の core/ は e-Knockmate-comms-v0.1.zip の原本を legacy/core/ に収録。
実機に存在する v0.3 とバイト単位では照合していません。ここでは新規配布版として
同じ計算仕様・コマンド・NPZの構造を採用しています。

## 1. Linux Mint / Debian / Ubuntu での開始

必要：Python 3.10 以降（3.12 推奨）、NumPy。CPUのみならPyTorch不要。
ZIPをPC資材庫へ置いて、展開する。

```sh
cd ~/e-KnockmateVault/R17/PC
unzip R17-native-v0.3-clean.zip
cd R17-native-v0.3-clean
sudo apt install python3-numpy
./enok --help
./enok status
./enok devices
```

status の初期表示：

```text
documents: 0
dialogue samples: 0
trained: False
```

上記で依存導入以外は sudo 不要。ファイルはこのフォルダ内に保存します。
`./enok` は常にこのキットのルートをカレントディレクトリにします。
別ディレクトリの資料を指定するときは絶対パスを使ってください。

## 2. 文書を与える → 学ぶ → 会話する

documents/ に UTF-8 の自分の文書を入れる。サブフォルダも読みます。
対応形式：.txt .md .json .jsonl .csv .py .rst .org。
PDF、画像、音声、Wordはテキスト化してから投入します。

```sh
./enok ingest
./enok train --CPU --steps 400
./enok status
./enok chat --CPU
```

別フォルダも取り込めます。

```sh
./enok ingest "$HOME/ダウンロード/NotesExport"
```

取り込みは原文のコピーを state/corpus/ にSHA-256で保存し、重複を避けます。
同じ資料を再投入しても二重登録しません。取り込んだだけでは重みは変化しません。
モデルがまだ存在しない場合、初回の train が新規モデルを初期化します。

会話中のコマンド：
- :quit / /quit / quit / exit / Ctrl+C … 終了
- :new … 現在の会話履歴をリセット（学習済み重みは消しません）
- :learn 応答文 … 直前の入力と指定した応答の組を教師資料に追加

直接教師例を作ることもできます。

```sh
./enok learn "こんにちは" "こんにちは！今日は何をしよう？"
./enok train --CPU --steps 1000
./enok chat --CPU --tokens 64 --temperature 0.7
```

文章補完の確認：

```sh
./enok generate "今日は" --CPU --tokens 64
```

学習初期の出力は断片・表・文字化け・空文字の場合があります。
学習量や生成品質は実験対象で、対話が成立することを保証する完成LLMではありません。
Loss は学習バッチの次トークン予測誤差です。異なる語彙数・資料間の単純比較や
Lossだけで会話の質・主体性を評価することはできません。

## 3. 語彙を増やす（総上限なし）

v0.2以降の学習では、既存語彙ID・モデル重み・学習回数・最適化バッファを保持し、
語彙を後ろに追加します。初回は特殊記号5種＋UTF-8用256バイト単位から始まります。

```sh
# 全候補数だけを確認（モデルの学習・保存なし）
./enok train --grow-all --preview-growth

# 語彙の全候補を追加して学ぶ
./enok train --CPU --grow-all --steps 3000

# 1回の追加数を指定したいとき
./enok train --CPU --grow 4096 --steps 3000

# 新規語彙を作らず、今の語彙で学習を続ける
./enok train --CPU --grow 0 --steps 3000
```

--grow の既定値は2048（1回の追加枠であって総語彙上限ではない）。
--grow-all には全体の固定上限がありません。
--min-count 3 は複数文字単位の最小出現回数（1文字単位は別扱い）。
--span-max 4 は新規候補の最大文字数。必要なら値を変更できます。

大量の資料では語彙が数十万規模になることがあります。RAM、GPUのVRAM、計算時間、
保存容量が増えるので、実機に合わせて --batch と --length を調整してください。
GPUのメモリ不足などで学習できない場合、--CPU または --BOTH を選ぶ、
バッチを小さくする、初回の成長量を調整するなどの運用ができます。
既に追加された語彙を --grow 0 で削除することはできません。
全語彙に対する出力層を計算するため、成長量に比例して負荷が増えます。

## 4. CPU / GPU / BOTH

既定値は CPU。オプションはどれか1個を選ぶ方式。

| モード | 演算内容 |
| --- | --- |
| --CPU | NumPyで学習・生成。GPU不要 |
| --GPU | PyTorchで関係グラフの活性化・再帰状態・生成・学習をGPU上で計算 |
| --BOTH | 埋め込み・関係グラフ集約をCPU、再帰状態・出力層をGPU。勾配も両側へ伝播 |

文書取り込み、語彙探索、グラフ作成、DSG/CCE内部演算、ファイル保存は全モードでCPU。
BOTHは常にGPUのみより速いとは限りません（転送コストがあります）。
Ollamaのデバイス選択は別です。

```sh
./enok devices
./enok train --CPU --steps 3000 --grow 0
./enok train --GPU --steps 3000 --grow 0
./enok train --BOTH --steps 3000 --grow 0
./enok chat --GPU
./enok chat --BOTH
```

上記は選択肢の例で、すべてを連続実行する必要はありません。
--device CPU / --device GPU / --device BOTH も同義です。
同一のNPZチェックポイントを使います。学習途中で別のモードに変える場合は、
いったん学習が完了したことを確認してから次のコマンドを実行してください。

### NVIDIA GTX 1650（QrossField3の例）

まず driver を確認：

```sh
nvidia-smi
```

ドライバが CUDA 11.8 以降に対応し、Pythonバージョンに互換性がある場合の
PyTorch CUDA 11.8 wheel の導入例（以前のv0.3手順と同じ）：

```sh
sudo apt install python3-venv
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
./enok devices
```

PyTorchの配布・対応環境は https://pytorch.org/get-started/locally/ で確認してください。
ドライバやパッケージは自動導入しません。
.venv/bin/python が存在すれば enok は自動でそのPythonを使用します。
利用可能なGPUがない場合、GPU/BOTHは明示的に失敗します（無断のCPU切替なし）。
CPUモードは引き続き利用できます。実GPUの確認は各機器上で行ってください。

## 5. 教師AI・外部AIとの会話

独自学習・生成にOllamaは不要。Ollamaは外部の対話相手としてだけ使います。
ローカルで動作するOllamaに接続する例：

```sh
ollama list
./enok peer add qwen http://127.0.0.1:11434/v1/chat/completions qwen2.5:3b
./enok peer list
./enok ai qwen "こんにちは！今日は何をして遊ぼう？" --rounds 3 --CPU
```

ai は学習済み native モデルが必要です。--rounds は1～6。
Ollamaのサービスが起動していない場合は、別端末で ollama serve を実行するか
既存のサービスの状態を確認してください。

これによって外部AIの返信と native の独自生成を往復させ、メールDBに記録します。
現行v0.3では教師の返信による**自動学習・蒸留は未実装**です。
使いたい会話を選んで ./enok learn "入力" "応答" で記録してから train を実行します。
外部モデルの利用・学習結果の配布前には、そのモデルのライセンスを確認してください。

リモートのOpenAI互換APIも登録可能です（以下は書式、実際の接続先へ置換）。

```sh
./enok peer add NAME ENDPOINT MODEL --key-env ENOK_AI_KEY
# ENOK_AI_KEY を環境変数として別途設定した状態で実行
./enok ai NAME "こんにちは" --rounds 2 --CPU
```

APIキーは peer 設定ファイルには保存せず環境変数から取得します。
ループバック以外の接続先はHTTPSが必要です。明示した ai コマンド以外で
外部APIに自動接続しません。ただし、送信する生成文章に学習資料の私有情報が
現れる場合があります。外部と通信するときは本人の許可を取った資料を使ってください。

## 6. メールシステム（ローカル）

```sh
./enok mail send mate "相談" "これどうする？"
./enok mail inbox mate
# inboxで表示された番号を指定（新規DBの最初のメールなら1）
./enok mail read 1
./enok mail dispatch 1 --CPU
./enok mail inbox
```

dispatch は mate へのメッセージをモデルへ入力し、owner へ返信を保存します。
同じメールを繰り返し dispatch すると別の返信が作られます。
SMTP/IMAP、別OSユーザとの実配送、アクセス認証は未実装です。

## 7. コマンド早見表

| コマンド | 役割 |
| --- | --- |
| ./enok --help | コマンド一覧 |
| ./enok status | 学習資料数、語彙数、重み・関係数 |
| ./enok devices | GPUの検出と小規模演算 |
| ./enok ingest [path] | UTF-8資料を取り込む |
| ./enok train | モデル学習・継続・語彙成長 |
| ./enok learn "入力" "応答" | 教師資料を追加 |
| ./enok chat | 独自モデルと対話 |
| ./enok generate "文章" | 文書モードで補完 |
| ./enok peer add … / list | 外部AI接続設定 |
| ./enok ai NAME "文章" | 外部AIと独自モデルの対話 |
| ./enok mail send / inbox / read / dispatch | ローカル通信 |

各コマンドの詳細は --help（例：./enok train --help）。
train の主な既定値：--steps 400、--batch 8、--length 24、
--hidden 96（新規モデルのみ）、--rate 0.001、--bridge-limit 16。
--bridge-limit は1回の学習で旧DSG/CCEに渡すサンプル数。
関係ごとの接続先数や生成トークン数などの予算は語彙総数とは別です。
--fresh は既存チェックポイントからの継続をせず新規重みで学習し、
成功時は model.npz を置き換えるので、既存成果が必要な場合は使わないでください。

## 8. 保存領域と独立育成

```text
R17-native-v0.3-clean/
  enok                  起動スクリプト
  native.py             独自言語モデル
  r17_device.py         GPU/BOTH演算バックエンド
  requirements.txt      CPU版依存
  README.md             本書
  DESIGN.md             構造・設計思想と実装範囲
  SHA256SUMS            配布ファイル検証
  documents/            自分で入れる学習文書（初期は空）
  state/                学習・通信データ（初期は空）
  legacy/core/          既存DSG/CCE/Arrow/Workbench等
```

生成される主なファイル：
- state/model.npz：重み、語彙ID、グラフ、最適化バッファ、累積ステップ。
- state/corpus/：取り込んだ原文。
- state/sources.jsonl：取り込み元、ハッシュ。
- state/feedback.jsonl：教師記録。
- state/dialogue.jsonl：会話記録。
- state/dsg.json、state/bridge.jsonl：DSG原文・観測記録。
- state/mail.sqlite3、state/peers.json：通信記録・接続先設定。

新規メイトを育てる場合は、空のZIPを別フォルダに展開してください。
たとえばカタルニッド用・DEG16用を独立したディレクトリに置き、
それぞれ異なる学習文書を渡します。フォルダ名だけで人格は生成されません。
OSへのアカウント統合・権限分離は今回の標準ZIPにはまだ実装されていません。

データをバックアップするときは、学習・会話プロセスをすべて停止してから state/
と documents/ を保存してください。個人文書を含む状態のZIPを公開しないでください。
新規配布にはこの未学習ZIPをそのまま使用してください。

## 9. 既知の制約と確認結果

- CPU実行：空状態、文書取り込み、教師記録、語彙全増設のプレビュー、初回学習、
  重みの保存と再読み込み、継続学習、独自生成、チャット終了、メール往復を確認。
- 旧DSGの読み込み成功。既知の「original and speaker required」等が起きたサンプルは
  従来のv0.3同様フレームを既定値に戻し、言語モデルの学習を継続します。
- 外部AI通信はローカルの模擬APIで往復確認。実Ollamaへの接続は今回未確認。
- GPU/BOTHのPyTorch演算をCPU上で模擬実行し、NumPy版の1回の学習結果を比較。
  実GPUの学習・生成・CPU/GPU間転送性能は未検証。
- UTF-8バイト単位の自由生成で不正な並びが作られる場合、置換文字「�」が出ることがある。
- 調和、称賛、謝罪、好意解釈は今後も独立した学習・実験対象。affinityは入力条件であり
  関係修復の能力が確立したという保証ではありません。
- このZIPは初期状態を再現するための配布物であって、新しい機能追加や
  既存モデルへの上書き、教師の自動判定機構の導入はしていません。
