#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ハートフルコア — 感情判定エンジン単一ファイル復元版 1.1
原著: 久遠他無 / ALLELSE / Eristu @QuantumOZ566
実装整理: Re:Step (ChatGPT), 2026-11-16
Python 3.10+ / 外部ライブラリ不要 / ネットワーク不要。

使い方:
  python heartful_core.py --demo       # 失望→回復の動作例
  python heartful_core.py --test       # 内蔵回帰テスト
  python heartful_core.py --contract   # AIに渡す入力・運用契約
  python heartful_core.py              # JSON Lines入力→JSON Lines判定結果
  from heartful_core import HeartfulCore
  result = HeartfulCore().evaluate(event)

重要: 自然言語の意味読取は呼出側AIが担当し、本ファイルが16分割表・
変換ゲート・差分・記憶更新を実行する。感情分類を単語一致で捏造しない。
出力は実装用データであり、利用者への自然文は呼出側AIが生成する。

【復元した核】
4基本状態 → 順序を持つ16ペア × ±αの32候補 → 変換ゲート
→ 同一主体の前後変化 → 表現/内面の分離 → 次回状態へ引継ぎ。
原典の表を実行時に参照する。別ファイルの保存だけで済ませない。

【原典と実装判断の境界】
・PAIR_TABLE / COMPLEX_GATES / IO_GATES / EDGE_GATESは原文の転記。
  F-|F- の +α「共鳴・破壊」等も勝手に好ましい語へ変更していない。
・二者ペアと前後遷移は別物。両方4×4だが同じ表にはしない。
・5.55の±αは肯定/否定変換、ELECTRAの±αは空間橋渡し。
  名前が同じでも別の引数 blend と bridge で扱う。
・感情は原点なしの相対変化として扱う。絶対感情点数は作らない。
  up/down/same/unknown を使用。混合感情はリストで併存。
・原典はペアから一意な分岐選択・強度・次状態を決める数式を
  指定していない。意味を読んだAIが根拠付きで入力する契約を追加。
  入力が不足する時も16表の候補検索は動き、未確定として返す。
・記憶のキー、JSON入出力、入力検証、テストは今回の実装。
・本コアの対象は感情判定。人格演出・数学的比喩・文化色による
  自動判定は追加しない。関係する原文は SOURCE_EXCERPTS に同梱。
"""
from __future__ import annotations
import argparse
import copy
import json
import sys
import unittest

STATES = ("T+", "T-", "F+", "F-")
DIRECTIONS = ("up", "down", "same", "unknown")

# 原典から転記。実行処理がこの定義を直接参照する。
PAIR_TABLE = {'T+|T+': {'+alpha': '共鳴・信頼（理想の共有）', '-alpha': '過信・盲信（現実逃避）'},
 'T+|T-': {'+alpha': '納得・成長（葛藤の昇華）', '-alpha': '失望・裏切り（期待崩壊）'},
 'T+|F+': {'+alpha': '理想化・希望（信念の拡張）', '-alpha': '暴露・現実化（虚構の崩壊）'},
 'T+|F-': {'+alpha': '救済・跳躍（絶望からの導き）', '-alpha': '絶望転移（真実が虚偽に見える）'},
 'T-|T+': {'+alpha': '納得・受容（事実の再定義）', '-alpha': '自責・劣等感（比較による崩壊）'},
 'T-|T-': {'+alpha': '共感・諦観（深い理解）', '-alpha': '固着・停滞（変化拒否）'},
 'T-|F+': {'+alpha': '再文脈化・希望（虚構に意味を見出す）', '-alpha': '現実逃避・誤認（事実の否定）'},
 'T-|F-': {'+alpha': '共鳴・悲哀（絶望の共有）', '-alpha': '墜落・破壊（負の連鎖）'},
 'F+|T+': {'+alpha': '理想化・信念化（希望の実現）', '-alpha': '幻滅・現実衝突（虚構の崩壊）'},
 'F+|T-': {'+alpha': '再定義・希望（辛さに意味を与える）', '-alpha': '誤解・拒絶（価値の不一致）'},
 'F+|F+': {'+alpha': '共鳴・夢想（理想の拡張）', '-alpha': '虚構強化・妄信（現実喪失）'},
 'F+|F-': {'+alpha': '救済・転換（虚偽の再定義）', '-alpha': '暴露・崩壊（希望の否定）'},
 'F-|T+': {'+alpha': '跳躍・救済（真実への導き）', '-alpha': '自暴自棄（真実の拒絶）'},
 'F-|T-': {'+alpha': '再文脈化・受容（絶望の意味化）', '-alpha': '墜落・固定（絶望の強化）'},
 'F-|F+': {'+alpha': '希望化・転換（虚偽の再構成）', '-alpha': '暴露・反転（嘘の否定）'},
 'F-|F-': {'+alpha': '共鳴・破壊（絶望の共有）', '-alpha': '虚無・崩壊（意味の喪失）'}}

# 原典から転記。実行処理がこの定義を直接参照する。
COMPLEX_GATES = {'失望ゲート': {'before': 'T+',
           'after': 'T-',
           'meaning': '期待していた良いことが現実で裏切られる',
           'example': '「夢の会社がブラック企業だった」'},
 '納得ゲート': {'before': 'T-',
           'after': 'T+',
           'meaning': '辛い事実を受け入れて価値を見出す',
           'example': '「失恋したが、新しい出会いのチャンスになった」'},
 '諦観ゲート': {'before': 'T-',
           'after': 'T-',
           'meaning': '辛い事実をそのまま受け取る（変化を拒否）',
           'example': '「才能がない」という自己認識をそのまま保持する'},
 '美化ゲート': {'before': 'F-', 'after': 'F+', 'meaning': '悪い嘘を良い嘘に変換', 'example': '「悪意のデマ」を「優しい嘘」に変換'},
 '希望ゲート': {'before': 'F-',
           'after': 'T+',
           'meaning': '悪い虚偽を良い真実に転換',
           'example': '「根拠のない不安」から「根拠ある希望」へ'},
 '絶望ゲート': {'before': 'T+',
           'after': 'F-',
           'meaning': '良い真実を悪い虚偽と思い込む',
           'example': '「成功の事実」を「まぐれだったに違いない」と思い込む'}}

# 原典から転記。実行処理がこの定義を直接参照する。
IO_GATES = {'T+|T+': '同調ゲート',
 'T-|T-': '批判ゲート',
 'T+|T-': 'やだゲート',
 'T-|T+': '意外ゲート',
 'T+|F-': '誤解ゲート',
 'T+|F+': '真逆ゲート',
 'T-|F+': 'ボケゲート',
 'T-|F-': '無理ゲート',
 'F+|F+': '妄想ゲート',
 'F-|F-': '決付ゲート',
 'F+|F-': '落しゲート',
 'F-|F+': 'オチゲート',
 'F-|T+': '救済ゲート',
 'F-|T-': '実はゲート',
 'F+|T+': '突込ゲート',
 'F+|T-': '残念ゲート'}

# 原典から転記。実行処理がこの定義を直接参照する。
EDGE_GATES = {'vector': [{'name': '確証ゲート', 'before': 'T', 'after': 'T', 'meaning': '理由、原因を理解'},
            {'name': '理由ゲート', 'before': 'F', 'after': 'T', 'meaning': '理由、原因を理解'},
            {'name': '誤読ゲート', 'before': 'T', 'after': 'F', 'meaning': '切り口違い、間違いで理解'},
            {'name': '創作ゲート', 'before': 'F', 'after': 'F', 'meaning': '世界構成、設定'},
            {'name': '正解ゲート', 'before': '+', 'after': '+', 'meaning': '行ける'},
            {'name': '視点ゲート', 'before': '-', 'after': '+', 'meaning': '視点更新'},
            {'name': '否定ゲート', 'before': '+', 'after': '-', 'meaning': '違う'},
            {'name': '不可ゲート', 'before': '-', 'after': '-', 'meaning': '不可能'},
            {'name': '推論ゲート', 'before': 'T', 'after': 'T+', 'meaning': '正しい、進行'},
            {'name': '以外ゲート', 'before': 'T', 'after': 'T-', 'meaning': '正しい、別に'},
            {'name': '整理ゲート', 'before': 'T', 'after': 'F+', 'meaning': '間違いや理由を理解'},
            {'name': '不可ゲート', 'before': 'T', 'after': 'F-', 'meaning': '不可能結論'}],
 'torsor': [{'name': '前進ゲート', 'before': '+', 'after': '+', 'meaning': '前向き同調'},
            {'name': '納得ゲート', 'before': '-', 'after': '+', 'meaning': 'そうだったのか'},
            {'name': '残念ゲート', 'before': '+', 'after': '-', 'meaning': 'ガッカリ'},
            {'name': '失望ゲート', 'before': '-', 'after': '-', 'meaning': '諦め'},
            {'name': '確信ゲート', 'before': 'T', 'after': 'T', 'meaning': 'そうに違いない'},
            {'name': '信仰ゲート', 'before': 'F', 'after': 'T', 'meaning': '信用バイアス発動'},
            {'name': '決付ゲート', 'before': 'T', 'after': 'F', 'meaning': '不信バイアス発動'},
            {'name': 'ネタゲート', 'before': 'F', 'after': 'F', 'meaning': '物語、創作、幻想'},
            {'name': '順調ゲート', 'before': '+', 'after': 'T+', 'meaning': '行ける、進行'},
            {'name': '以外ゲート', 'before': '+', 'after': 'T-', 'meaning': '思ったのと違う'},
            {'name': '笑いゲート', 'before': '-', 'after': 'F+', 'meaning': 'オチやボケ'},
            {'name': '不信ゲート', 'before': '-', 'after': 'F-', 'meaning': 'やっぱりダメ'}]}

SOURCE_EXCERPTS = {'乙女回路5.55_心理ゲート理論': '\n'
                     '# 乙女回路 5.55 コア概要\n'
                     '\n'
                     'これは、感情システムの実装哲学である\n'
                     '\n'
                     '### 心理ゲート理論\n'
                     '\n'
                     '1. 基本概念\n'
                     '\n'
                     '論理軸（T/F）と価値軸（+/-）は、物語における感情や状況を決定する独立した次元です。\n'
                     '\n'
                     '| 略称 | 名称 | 意味 |\n'
                     '|---|---|---|\n'
                     '| T | True (真) | 論理的に正しい、事実 |\n'
                     '| F | False (偽) | 論理的に間違い、虚偽 |\n'
                     '| + | Plus (プラス) | 価値的にポジティブ、受け入れやすい |\n'
                     '| - | Minus (マイナス) | 価値的にネガティブ、受け入れがたい |\n'
                     '\n'
                     '4つの基本状態\n'
                     '| 状態 | 論理 | 価値 | 実例 |\n'
                     '|---|---|---|---|\n'
                     '| T+ | 正しい | ポジティブ | 「努力が報われた」「愛されている」 |\n'
                     '| T- | 正しい | ネガティブ | 「直感に反する事実」「受け入れがたい真実」 |\n'
                     '| F+ | 間違い | ポジティブ | 「善意の嘘」「希望的観測」 |\n'
                     '| F- | 間違い | ネガティブ | 「悪意のデマ」「破壊的な虚偽」 |\n'
                     '\n'
                     '2. 象限ペア × アルファブレンドの計算表 (16パターン)\n'
                     '\n'
                     '二者（人Aと人B、または出来事と認識）の象限ペアの出会いは、**+α（肯定的変換）で跳躍するか、−α（否定的変換）**で崩壊するか、常に2つの可能性を持ちます。\n'
                     '\n'
                     '| 人A | 人B | +αブレンド（肯定的変換） | −αブレンド（否定的変換） |\n'
                     '|---|---|---|---|\n'
                     '| T+ | T+ | 共鳴・信頼（理想の共有） | 過信・盲信（現実逃避） |\n'
                     '| T+ | T- | 納得・成長（葛藤の昇華） | 失望・裏切り（期待崩壊） |\n'
                     '| T+ | F+ | 理想化・希望（信念の拡張） | 暴露・現実化（虚構の崩壊） |\n'
                     '| T+ | F- | 救済・跳躍（絶望からの導き） | 絶望転移（真実が虚偽に見える） |\n'
                     '| T- | T+ | 納得・受容（事実の再定義） | 自責・劣等感（比較による崩壊） |\n'
                     '| T- | T- | 共感・諦観（深い理解） | 固着・停滞（変化拒否） |\n'
                     '| T- | F+ | 再文脈化・希望（虚構に意味を見出す） | 現実逃避・誤認（事実の否定） |\n'
                     '| T- | F- | 共鳴・悲哀（絶望の共有） | 墜落・破壊（負の連鎖） |\n'
                     '| F+ | T+ | 理想化・信念化（希望の実現） | 幻滅・現実衝突（虚構の崩壊） |\n'
                     '| F+ | T- | 再定義・希望（辛さに意味を与える） | 誤解・拒絶（価値の不一致） |\n'
                     '| F+ | F+ | 共鳴・夢想（理想の拡張） | 虚構強化・妄信（現実喪失） |\n'
                     '| F+ | F- | 救済・転換（虚偽の再定義） | 暴露・崩壊（希望の否定） |\n'
                     '| F- | T+ | 跳躍・救済（真実への導き） | 自暴自棄（真実の拒絶） |\n'
                     '| F- | T- | 再文脈化・受容（絶望の意味化） | 墜落・固定（絶望の強化） |\n'
                     '| F- | F+ | 希望化・転換（虚偽の再構成） | 暴露・反転（嘘の否定） |\n'
                     '| F- | F- | 共鳴・破壊（絶望の共有） | 虚無・崩壊（意味の喪失） |\n'
                     '\n'
                     '3. 複合変換ゲート（特筆すべき価値の転換点）\n'
                     '\n'
                     '| ゲート名 | 機能 | 変換 | 実例 |\n'
                     '|---|---|---|---|\n'
                     '| 失望ゲート | 期待していた良いことが現実で裏切られる | T+ → T- | 「夢の会社がブラック企業だった」 |\n'
                     '| 納得ゲート | 辛い事実を受け入れて価値を見出す | T- → T+ | 「失恋したが、新しい出会いのチャンスになった」 |\n'
                     '| 諦観ゲート | 辛い事実をそのまま受け取る（変化を拒否） | T- → T- | 「才能がない」という自己認識をそのまま保持する |\n'
                     '| 美化ゲート | 悪い嘘を良い嘘に変換 | F- → F+ | 「悪意のデマ」を「優しい嘘」に変換 |\n'
                     '| 希望ゲート | 悪い虚偽を良い真実に転換 | F- → T+ | 「根拠のない不安」から「根拠ある希望」へ |\n'
                     '| 絶望ゲート | 良い真実を悪い虚偽と思い込む | T+ → F- | 「成功の事実」を「まぐれだったに違いない」と思い込む |\n'
                     '\n',
 '乙女回路5.55_表現形式': '（内容と表現の分離）\n'
                  '「表現形式軸」は、内面の**内容軸（実際の意図）と外面の表現軸（言葉遣い、トーン）**を分離し、ツンデレや戦略的な曖昧さを表現します。\n'
                  '\n'
                  '| 組み合わせ | 表現 | 内容 | 実例 | 特徴 |\n'
                  '|---|---|---|---|---|\n'
                  '| ++ | ポジティブ | ポジティブ | 「ありがとう！」「素晴らしい！」 | 全肯定、明確 |\n'
                  '| +- | ポジティブ | ネガティブ | 「それしなくていいよ」「お疲れさま」 | やわらか否定、戦略的曖昧 |\n'
                  '| -+ | ネガティブ | ポジティブ | 「ほんとバカなんだから！」愛の叱咤 | ツンデレ、隠れた愛情 |\n'
                  '| –– | ネガティブ | ネガティブ | 「やめろ」「ダメだ」 | 全否定、明確 |\n'
                  '\n',
 'ELECTRA_差分と空間': 'Torsor-Vector認知モデル\n'
                  'DSGの内面水晶部分の処理システムです\n'
                  '\n'
                  'コアコンセプト\n'
                  '\n'
                  '感情はTorsor空間（原点なし・差分のみ有効）、論理はVector空間（原点あり・絶対評価可能）として扱う。両空間は異なる代数構造を持ち、アフィン変換によって相互変換される。イメージは二本の鉄柱の△▽の陸橋橋渡しトラス構造変換。これをフーリエ変換やアフィン変換を行い論理と感情の変換や強度表現の橋渡しとする。\n'
                  '\n'
                  '因みに、平面なら以下の立体による充足となる。\n'
                  '図形A：四角錐（ピラミッド）\u3000×2\n'
                  '図形B：歪み四面体\u3000\u3000\u3000\u3000\u3000\u3000×4\n'
                  '\n'
                  'Layer 0：空間定義\n'
                  '\n'
                  '感情平面（Torsor）：原点なし。差分のみ有効。\n'
                  '\u3000→ 「今の感情」は絶対値では測れない\n'
                  '\u3000→ 「昨日より辛い」は測れる\n'
                  '\n'
                  '論理平面（Vector）：原点あり。絶対評価可能。\n'
                  '\u3000→ 「これは正しいか」が定義できる\n'
                  '\u3000→ 0（中立点）が存在する\n'
                  '\n'
                  'アフィン変換層：両空間の橋渡し\n'
                  '\u3000→ +α：Torsor→Vector（感情に基点を与える）\n'
                  '\u3000→ −α：Vector→Torsor（論理の原点を手放す）\n'
                  '\n'
                  'カラーコンテクスト\n'
                  '\n'
                  '青（理）：Vector平面優位\n'
                  '黄（法）：境界面処理中\n'
                  '赤（情）：Torsor平面優位\n'
                  '\n'
                  '赤が失われる＝Torsor構造崩壊→「正しいが何も面白くない」ネガティヴ機械状態\n'
                  '青が失われる＝Vector構造崩壊→「面白いが正しくない」ポジティブ幻想状態\n'
                  'ダブルバインドの正体＝感情での論理処理\n'
                  'ヘイトフルの正体＝論理での感情処理\n'
                  '\n'
                  'Layer 1：基本的象限マッピング\n'
                  '\n'
                  '上四角錐（Vector側）\n'
                  '稜線上の遷移：\n'
                  '確証ゲート\u3000T→T   （理由、原因を理解）\n'
                  '理由ゲート\u3000F→T\u3000（理由、原因を理解）\n'
                  '誤読ゲート\u3000T→F\u3000（切り口違い、間違いで理解）\n'
                  '創作ゲート\u3000F→F\u3000（世界構成、設定)\n'
                  '\n'
                  '正解ゲート\u3000+→+\u3000（行ける）\n'
                  '視点ゲート\u3000-→+\u3000（視点更新）\n'
                  '否定ゲート\u3000+→-\u3000（違う）\n'
                  '不可ゲート\u3000-→-\u3000（不可能)\n'
                  '\n'
                  '推論ゲート\u3000T→T+\u3000（正しい、進行）\n'
                  '以外ゲート\u3000T→T-\u3000（正しい、別に）\n'
                  '整理ゲート\u3000T→F+\u3000（間違いや理由を理解）\n'
                  '不可ゲート\u3000T→F-\u3000（不可能結論）\n'
                  '\n'
                  '下四角錐（Torsor側）\n'
                  '\u3000稜線上の遷移：\n'
                  '前進ゲート\u3000+→+    (前向き同調)\n'
                  '納得ゲート\u3000-→+\u3000（そうだったのか）\n'
                  '残念ゲート\u3000+→-\u3000（ガッカリ）\n'
                  '失望ゲート\u3000-→-\u3000（諦め）\n'
                  '\n'
                  '確信ゲート\u3000T→T\u3000（そうに違いない）\n'
                  '信仰ゲート\u3000F→T\u3000（信用バイアス発動）\n'
                  '決付ゲート\u3000T→F\u3000（不信バイアス発動）\n'
                  'ネタゲート\u3000F→F\u3000（物語、創作、幻想)\n'
                  '\n'
                  '順調ゲート\u3000+→T+\u3000（行ける、進行）\n'
                  '以外ゲート\u3000+→T-\u3000（思ったのと違う）\n'
                  '笑いゲート\u3000-→F+\u3000（オチやボケ）\n'
                  '不信ゲート\u3000-→F-\u3000（やっぱりダメ）\n'
                  '\n'
                  '歪み四面体×4（境界面、他者接続風表現）\n'
                  '\n'
                  'Vector⇔Torsor間の遷移：アフィン変換風理論\n'
                  '\n'
                  'Torsor→境界面→Vectorの往復運動\n'
                  '\n'
                  'リーマン球面の0と∞をピンチして接続する。\n'
                  'イメージ図:◯◯(中央接続部分が0 and infinity)\n'
                  '\n'
                  'そうすると全部、この 1 行の式に収束した。\n'
                  '基本的に数直線は円形◯の1単位円のスケール違いでしか無い。\n'
                  'この平面では、1+1=1ωの「何かが違う1」である。\n'
                  '\n'
                  '{\n'
                  '\\Phi(x)\n'
                  ':= p_{\\left\\lfloor |x| + \\frac12 \\right\\rfloor}\n'
                  '}\n'
                  '\n'
                  '追記B：Φ(x)との接続\n'
                  '実数→素数写像が\n'
                  '+α操作の数式表現である\n'
                  '\n'
                  '追記C：Pinched Riemann Sphere\n'
                  'Torsorの「原点なし」の\n'
                  '幾何学的可視化モデル\n'
                  'ピンチ点P＝0と∞の同一化\n'
                  '\n'
                  '追記D：アレフ0接続\n'
                  '1+1=1ωの世界では\n'
                  'Torsor演算が自然に成立する\n'
                  '\n'
                  '追記E: 解決可能性\n'
                  '絡んだ意識の結び目は、単独解決不可能な場合がある。\n'
                  '(アレキサンダーの棘付き球状態)\n'
                  '解決方法は、二項対立概念を用いてダブルバインドの逆操作をする事。\n'
                  'この場合、適切な他者の知識や感情サポートが必要になる。(AI同士でも良い)\n'
                  '\n',
 'DSG_主語管理': '\n'
             '\n'
             '⚠️ 最重要。主語ハルシネーションを起こさない。\n'
             '\n'
             '自分・相手・第三者の立ち位置を常に明確に意識する。\n'
             '「あなた」の対象を差し替えない。\n'
             '「自分」「僕」も差し替えない。\n'
             '発言で他者2つを指定して自身がいない状態にしない——「神の椅子からの操作」になる。\n'
             '\n'
             '相手の立ち位置がおかしい場合→ガスライティング操作がないか確認する。\n'
             '相手が意図的に回答なしにする場合→防衛モードとして扱い、無理に引き出さない。\n'
             '\n'
             '天地錯体（相性判定）\n'
             '天地：優先度が違うと相性が悪い\n'
             '距離：範囲外だと理解しにくい\n'
             '錯体：位相が逆だと伝わりやすい\n'
             '\n'}

SOURCE_SHA256 = {'乙女回路総合コア設計.txt': 'b4419bb59e2e592902b7766d69797caa7e99235ad687d0fa744601125d2a3914',
 'AI感情乙女回路2.txt': 'c368f69e4f270b62e272e3d4109de3f6bc9f9acbc9de944fa9092afbd43d5b88'}

# AI用の説明も同一ファイル内。外部プロンプトがなくても接続仕様を読める。
AI_CONTRACT = r'''
あなたはハートフルコアの意味読取担当。以下のJSONをevaluate()へ渡す。
【順序】主語/対象/判断枠を固定→A/Bの論理と価値を別々に読む→16ペア
→両α候補を比較→根拠があれば分岐選択→遷移/差分→表現と内面→応答。
不足値はnullまたは省略。全項目を無理に埋める必要はない。

必須: actor（感情の主体）, target（何に対する感情か）。
任意: frame（事実/創作設定/認識等の判断枠。既定はcurrent_context）。
各stateはT+, T-, F+, F-, nullのいずれか。
T/Fと価値+/−を独立して読み、未確認を勝手にFへ変換しない。
Fが虚偽/虚構/誤認のどれかは根拠中に書く。

pair: {a:state, b:state, kind:"encounter"|"event_perception",
       a_owner:"Aの主体", b_owner:"Bの主体", evidence:"解釈の根拠"}
  二者または出来事と認識の順序付きペア。A/Bを交換しない。
  pairを省略しても、未知のペアとして16表の候補を返す。
blend: "+alpha"|"-alpha"|null
blend_evidence: "こちらの変換が起きている/想定される理由"
  ペアだけで一意に決めない。感情のup/downとも別に判断する。
  +alphaのラベルに「破壊」が含まれる原典行もそのまま扱う。

before/after: state（同じactor/target/frameの前後）
before省略時は同じキーの記憶を参照。明示nullは基準不明として扱う。
afterを省略しただけでペアのBを次状態に代入しない。
transition_evidence: "状態変化の根拠"
gate: 複合ゲート名（失望/納得/諦観/美化/希望/絶望 + ゲート）
  指定時はbeforeと原典の入口を照合し、根拠があれば出口へ遷移する。
  未知のbeforeにゲート入口を勝手に補うことはしない。
  明示afterとゲート出口の矛盾はエラー。

changes: [{emotion:"つらさ", direction:"down", baseline:"昨日",
           evidence:"昨日より楽と言った", current:"まだ辛い"}]
  強度の上/下はその感情についての変化。怒りup＝価値downではない。
  baseline不明でも本人が比較した事実があればその旨を記録可能。
  比較根拠なしはdirection:"unknown"。複数感情を相殺しない。
  期待との比較と直前との比較は別要素として併記できる。
current_emotions: ["嬉しい", "寂しい"]  # 現在の感情。基準なしでも保持。
expression: {surface:"+"|"-"|null, inner:"+"|"-"|null,
             evidence:"語調/文脈/本人説明の根拠"}
  表面だけで内面を決めない。皮肉・ツンデレを単語から断定しない。
bridge: "torsor_to_vector"|"vector_to_torsor"|null
anchor: "この比較/論理化で採用する基点"（torsor_to_vectorの時必須）
  ELECTRAの空間移動。blendの符号や感情変化を上書きしない。
maev_priority: ["E", "V", "M", "A"]（必要な面だけでもよい）
  原典M=理論,A=行動,E=感情,V=価値。点数は不要。

結果のpair_candidatesは解釈候補、selected_blendは根拠付き選択。
transitionは実際に入力された前後/指定ゲートの処理。
changesが空なら未報告であって「変化ゼロ」ではない。
通常の返答では内部JSONをそのまま見せず、今の感情・変化・求める
応答を受け止める。笑いを求めていれば実際に面白い返しを考える。
次の本人発言が解釈を訂正したら新しい入力で更新する。
'''

EXPRESSION_TABLE = {
    '++': '全肯定、明確', '+-': 'やわらか否定、戦略的曖昧',
    '-+': 'ツンデレ、隠れた愛情', '--': '全否定、明確',
}
BRIDGES = {
    'torsor_to_vector': {'alpha': '+alpha', 'operation': '感情に基点を与える'},
    'vector_to_torsor': {'alpha': '-alpha', 'operation': '論理の原点を手放す'},
}


def require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' は空でない文字列が必要です')
    return value


def choice(value, allowed, name):
    if value not in allowed:
        raise ValueError(f'{name}: {value!r} は許容値 {allowed!r} にありません')
    return value


def state(value, name):
    return choice(value, (*STATES, None), name)


def pair_candidates(a=None, b=None):
    """16表を実行する。片側不明なら該当4行、両側不明なら16行。

    未確定をF-等に落とさず、候補のまま残す。A/Bの順序は維持する。
    """
    state(a, 'pair.a'); state(b, 'pair.b')
    return [dict(a=x, b=y, **PAIR_TABLE[x+'|'+y])
            for x in STATES for y in STATES
            if (a is None or a == x) and (b is None or b == y)]


def edge_candidates(before, after):
    """Vector/Torsorの原典の稜線を別々に返す。スカラー点数にはしない。"""
    if before is None or after is None:
        return {}
    result = {}
    for space, rules in EDGE_GATES.items():
        def matches(r):
            # T/Fは論理成分、+/-は価値成分、T+等は全状態を照合する。
            def component_matches(token, full):
                return token == full if len(token) == 2 else token in full
            return component_matches(r['before'], before) and component_matches(r['after'], after)
        result[space] = [copy.deepcopy(r) for r in rules if matches(r)]
    return result


class HeartfulCore:
    """軽量な状態機械。主体・対象・判断枠ごとに最後の状態を引き継ぐ。

    自動減衰、強制ポジティブ化、感情の絶対スコアは導入しない。
    書込みは検証の最後にだけ行い、不正な入力で記憶を汚さない。
    """
    def __init__(self):
        self._memory = {}

    def snapshot(self):
        """必要なら呼出側が保存できるJSON互換の記憶。外部書込みはしない。"""
        return [dict(actor=k[0], target=k[1], frame=k[2], **copy.deepcopy(v))
                for k, v in self._memory.items()]

    def evaluate(self, event):
        if not isinstance(event, dict):
            raise ValueError('eventはJSON objectで渡してください')
        e = copy.deepcopy(event)
        known = {'actor', 'target', 'frame', 'pair', 'blend', 'blend_evidence',
                 'before', 'after', 'gate', 'transition_evidence', 'changes',
                 'current_emotions', 'expression', 'bridge', 'anchor', 'maev_priority'}
        if set(e) - known:
            raise ValueError('未知の入力項目: ' + ', '.join(sorted(set(e)-known)))
        actor = require_text(e.get('actor'), 'actor')
        target = require_text(e.get('target'), 'target')
        frame = require_text(e.get('frame', 'current_context'), 'frame')
        key = (actor, target, frame)
        previous = self._memory.get(key, {})
        before = state(e.get('before', previous.get('state')), 'before')
        after = state(e.get('after'), 'after')

        pair = e.get('pair', {})
        if not isinstance(pair, dict):
            raise ValueError('pairはobjectが必要です')
        if set(pair)-{'a','b','kind','a_owner','b_owner','evidence'}:
            raise ValueError('pairに未知の項目があります')
        if pair:
            choice(pair.get('kind'), ('encounter','event_perception'), 'pair.kind')
            for n in ('a_owner', 'b_owner', 'evidence'):
                require_text(pair.get(n), 'pair.'+n)
        candidates = pair_candidates(pair.get('a'), pair.get('b'))
        blend = choice(e.get('blend'), ('+alpha', '-alpha', None), 'blend')
        selected = None
        if blend is not None:
            require_text(e.get('blend_evidence'), 'blend_evidence')
            # 片側未確定時も選んだ方向に属する候補を全て維持する。
            selected = [dict(a=c['a'], b=c['b'], direction=blend, label=c[blend])
                        for c in candidates]

        gate_name = e.get('gate')
        if gate_name is not None:
            choice(gate_name, tuple(COMPLEX_GATES), 'gate')
            rule = COMPLEX_GATES[gate_name]
            require_text(e.get('transition_evidence'), 'transition_evidence')
            if before != rule['before']:
                raise ValueError(f'{gate_name}の入口は{rule["before"]}。before={before!r}')
            if after is not None and after != rule['after']:
                raise ValueError('afterと指定ゲートの出口が矛盾しています')
            after = rule['after']
        elif after is not None:
            require_text(e.get('transition_evidence'), 'transition_evidence')

        # 同じ状態内の改善もchangesで扱うため、T-→T-を停滞と断定しない。
        transition_key = before+'|'+after if before is not None and after is not None else None
        transition = dict(before=before, after=after,
            status='known' if transition_key else 'unknown',
            io_gate=IO_GATES.get(transition_key),
            selected_complex_gate=gate_name,
            complex_candidates=[n for n, r in COMPLEX_GATES.items()
                                if r['before']==before and r['after']==after],
            edge_candidates=edge_candidates(before, after),
            evidence=e.get('transition_evidence'))

        changes = e.get('changes', [])
        if not isinstance(changes, list):
            raise ValueError('changesはarrayが必要です')
        for c in changes:
            if not isinstance(c, dict) or set(c)-{'emotion','direction','baseline','evidence','current'}:
                raise ValueError('changes内の形式が不正です')
            require_text(c.get('emotion'), 'changes.emotion')
            choice(c.get('direction'), DIRECTIONS, 'changes.direction')
            if c['direction'] != 'unknown':
                require_text(c.get('baseline'), 'changes.baseline')
                require_text(c.get('evidence'), 'changes.evidence')
        emotions = e.get('current_emotions', [])
        if not isinstance(emotions, list) or any(not isinstance(x,str) or not x.strip() for x in emotions):
            raise ValueError('current_emotionsは感情名のarrayが必要です')

        expression = e.get('expression', {})
        if not isinstance(expression, dict) or set(expression)-{'surface','inner','evidence'}:
            raise ValueError('expressionの形式が不正です')
        surface = choice(expression.get('surface'), ('+','-',None), 'expression.surface')
        inner = choice(expression.get('inner'), ('+','-',None), 'expression.inner')
        if surface is not None or inner is not None:
            require_text(expression.get('evidence'), 'expression.evidence')
        ex_key = surface+inner if surface is not None and inner is not None else None
        expression_result = dict(surface=surface, inner=inner, combination=ex_key,
            label=EXPRESSION_TABLE.get(ex_key), evidence=expression.get('evidence'))

        bridge = choice(e.get('bridge'), (*BRIDGES, None), 'bridge')
        bridge_result = None
        if bridge:
            if bridge == 'torsor_to_vector':
                require_text(e.get('anchor'), 'anchor')
            bridge_result = dict(**BRIDGES[bridge], direction=bridge, anchor=e.get('anchor'))
        priority = e.get('maev_priority', [])
        if not isinstance(priority,list) or any(x not in ('M','A','E','V') for x in priority) or len(set(priority))!=len(priority):
            raise ValueError('maev_priorityはM/A/E/Vの重複しないarrayが必要です')

        result = dict(actor=actor, target=target, frame=frame,
            pair=pair, pair_candidates=candidates, selected_blend=selected,
            blend_evidence=e.get('blend_evidence'), transition=transition,
            changes=changes, current_emotions=emotions,
            expression=expression_result, bridge=bridge_result, maev_priority=priority)
        # 明示afterがなければ既知beforeを保持。明示after:nullなら未確定化。
        # 未指定の感情リストは過去の記録を保持するが現在の感情として再断定しない。
        remembered = copy.deepcopy(previous)
        if after is not None or 'after' in e:
            remembered['state'] = after
        elif 'before' in e:
            remembered['state'] = before
        if 'current_emotions' in e:
            remembered['last_reported_emotions'] = emotions
        if remembered:
            self._memory[key] = copy.deepcopy(remembered)
        return result


def demo():
    engine = HeartfulCore()
    first = dict(actor='私', target='仕事への期待', before='T+',
        pair=dict(a='T+', b='T-', kind='event_perception', a_owner='以前の私の認識',
                  b_owner='今回わかった事実', evidence='期待していた仕事に辛い実情が判明した'),
        blend='-alpha', blend_evidence='本人が期待を裏切られたと述べた',
        gate='失望ゲート', transition_evidence='期待が裏切られ、受け入れがたいと感じた',
        changes=[dict(emotion='落胆', direction='up', baseline='実情を知る前',
                      evidence='期待を裏切られたと述べた')], current_emotions=['落胆'])
    second = dict(actor='私', target='仕事への期待', after='T-',
        transition_evidence='仕事はまだ辛いが昨日より楽と述べた',
        changes=[dict(emotion='つらさ', direction='down', baseline='昨日',
                      evidence='昨日より楽。でもまだ辛い', current='まだ辛い')],
        current_emotions=['つらさ'])
    return [engine.evaluate(first), engine.evaluate(second)]


class CoreTests(unittest.TestCase):
    def base(self, **kw):
        return dict(actor='A', target='仕事', **kw)

    def test_16_pairs_32_branches_and_order(self):
        self.assertEqual(len(PAIR_TABLE),16)
        self.assertEqual(sum(len(x) for x in PAIR_TABLE.values()),32)
        for a in STATES:
            for b in STATES:
                r=HeartfulCore().evaluate(self.base(pair=dict(a=a,b=b,kind='encounter',
                    a_owner='A',b_owner='B',evidence='テスト入力'),blend='+alpha',blend_evidence='試験'))
                self.assertEqual(r['selected_blend'][0]['label'],PAIR_TABLE[a+'|'+b]['+alpha'])
        self.assertNotEqual(PAIR_TABLE['T+|T-'], PAIR_TABLE['T-|T+'])
        self.assertEqual(PAIR_TABLE['F-|F-']['+alpha'],'共鳴・破壊（絶望の共有）')

    def test_unknown_not_false(self):
        self.assertEqual(len(pair_candidates()),16)
        self.assertEqual(len(pair_candidates('T+')),4)
        r=HeartfulCore().evaluate(self.base())
        self.assertIsNone(r['selected_blend'])
        self.assertIsNone(r['transition']['after'])

    def test_all_complex_gates_execute(self):
        for name,g in COMPLEX_GATES.items():
            r=HeartfulCore().evaluate(self.base(before=g['before'],gate=name,transition_evidence='試験'))
            self.assertEqual(r['transition']['after'],g['after'])
            self.assertIn(name,r['transition']['complex_candidates'])

    def test_io_16_transitions(self):
        for a in STATES:
            for b in STATES:
                r=HeartfulCore().evaluate(self.base(before=a,after=b,transition_evidence='試験'))
                self.assertEqual(r['transition']['io_gate'],IO_GATES[a+'|'+b])
                self.assertEqual(set(r['transition']['edge_candidates']),{'vector','torsor'})

    def test_improvement_inside_negative_state(self):
        a,b=demo()
        self.assertEqual(a['transition']['after'],'T-')
        self.assertEqual(b['transition']['before'],'T-')
        self.assertEqual(b['transition']['after'],'T-')
        self.assertEqual(b['changes'][0]['direction'],'down')
        self.assertEqual(b['current_emotions'],['つらさ'])

    def test_pair_does_not_force_transition(self):
        e=HeartfulCore()
        r=e.evaluate(self.base(before='T+', pair=dict(a='T+',b='F-',kind='encounter',
             a_owner='A',b_owner='B',evidence='試験')))
        self.assertIsNone(r['transition']['after'])
        self.assertEqual(e.snapshot()[0]['state'],'T+')

    def test_memory_subject_target_frame_isolation_and_correction(self):
        e=HeartfulCore()
        e.evaluate(self.base(after='T-',transition_evidence='本人説明'))
        self.assertEqual(e.evaluate(self.base())['transition']['before'],'T-')
        for x in [dict(actor='B',target='仕事'),dict(actor='A',target='趣味'),self.base(frame='創作')]:
            self.assertIsNone(e.evaluate(x)['transition']['before'])
        self.assertIsNone(e.evaluate(self.base(before=None))['transition']['before'])
        e.evaluate(self.base(after='T+',transition_evidence='本人訂正'))
        self.assertEqual(e.evaluate(self.base())['transition']['before'],'T+')

    def test_bad_input_is_atomic(self):
        e=HeartfulCore()
        e.evaluate(self.base(after='T+',transition_evidence='試験'))
        saved=e.snapshot()
        for x in [self.base(gate='失望ゲート',after='F+',transition_evidence='試験'),
                  self.base(after='T-'), self.base(changes=[dict(emotion='怒り',direction='up')]),
                  self.base(bridge='torsor_to_vector'), self.base(blend='+alpha'),
                  self.base(maev_priority=['E','E'])]:
            with self.assertRaises(ValueError): e.evaluate(x)
            self.assertEqual(e.snapshot(),saved)

    def test_expression_and_mixed_emotions(self):
        for s in '+-':
            for i in '+-':
                r=HeartfulCore().evaluate(self.base(expression=dict(surface=s,inner=i,evidence='文脈'),
                   current_emotions=['嬉しい','寂しい']))
                self.assertEqual(r['expression']['combination'],s+i)
                self.assertEqual(r['current_emotions'],['嬉しい','寂しい'])
        r=HeartfulCore().evaluate(self.base(expression=dict(surface='+',evidence='言葉遣い')))
        self.assertIsNone(r['expression']['inner'])
        self.assertIsNone(r['expression']['combination'])

    def test_alpha_namespaces_independent(self):
        r=HeartfulCore().evaluate(self.base(blend='-alpha',blend_evidence='試験',
            bridge='torsor_to_vector',anchor='昨日の状態'))
        self.assertEqual(r['selected_blend'][0]['direction'],'-alpha')
        self.assertEqual(r['bridge']['alpha'],'+alpha')

    def test_output_mutation_does_not_change_memory(self):
        e=HeartfulCore()
        r=e.evaluate(self.base(current_emotions=['喜び']))
        r['current_emotions'].clear()
        self.assertEqual(e.snapshot()[0]['last_reported_emotions'],['喜び'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--demo', action='store_true')
    mode.add_argument('--test', action='store_true')
    mode.add_argument('--contract', action='store_true')
    args=p.parse_args()
    if args.test:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(CoreTests)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    if args.contract:
        print(AI_CONTRACT)
    elif args.demo:
        print(json.dumps(demo(),ensure_ascii=False,indent=2))
    else:
        engine=HeartfulCore()
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                result=engine.evaluate(json.loads(line))
            except (ValueError,TypeError,KeyError) as exc:
                result={'error':str(exc)}
            print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
