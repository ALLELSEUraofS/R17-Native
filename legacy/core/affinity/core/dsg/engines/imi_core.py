#!/usr/bin/python3
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import unicodedata


def norm(value):
    return unicodedata.normalize("NFKC", value).strip().casefold().rstrip("。.!！?")


def graph_key(raw):
    edges = json.loads(raw)
    if not isinstance(edges, list) or not edges:
        raise ValueError("関係を1つ以上指定してください")
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 3 or any(type(n) is not int or n <= 0 for n in edge):
            raise ValueError("各関係は正の整数3個の配列です")
    return json.dumps(sorted(set(map(tuple, edges))), separators=(",", ":"))


def bind(db, mid, phrase, context, style):
    if not norm(phrase):
        raise ValueError("空の表現です")
    db.execute("INSERT OR IGNORE INTO forms VALUES(?,?,?,?)",
               (mid, phrase.strip(), norm(context), style))


def setup(db):
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("CREATE TABLE IF NOT EXISTS meanings(id INTEGER PRIMARY KEY, graph TEXT UNIQUE NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS forms(
        mid INTEGER REFERENCES meanings(id), phrase TEXT, context TEXT, style TEXT,
        PRIMARY KEY(mid,phrase,context,style))""")
    if db.execute("SELECT count(*) FROM meanings").fetchone()[0] == 0:
        for raw in ('[[1,1,2],[1,2,3],[1,3,4]]', '[[5,1,6],[5,2,7],[5,3,8]]'):
            db.execute("INSERT INTO meanings(graph) VALUES(?)", (graph_key(raw),))
        bind(db, 1, "大掃除だ。", "", "通常")
        bind(db, 1, "これは戦争だ。", "年末の大掃除", "比喩")
        bind(db, 2, "これは戦争だ。", "国際紛争", "通常")
        bind(db, 2, "武力衝突が起きている。", "", "通常")


def interpret(db, phrase, context, model):
    rows = list(db.execute("SELECT mid,phrase,context,style FROM forms ORDER BY mid,phrase"))
    matches = [r for r in rows if norm(r[1]) == norm(phrase)]
    ctx = norm(context)
    specific = [r for r in matches if ctx and r[2] == ctx]
    generic = [r for r in matches if not r[2]]
    pool = specific or generic or matches
    ids = sorted({r[0] for r in pool})
    if ids and (len(ids) == 1 or not model):
        print("登録表現の候補", *ids)
        return
    if not model:
        print("未登録の表現です。teach で対応を追加できます。")
        return
    candidates = [r for r in rows if not ids or r[0] in ids]
    prompt = ("登録済み意味の候補から、発言と文脈に合うIDを1個選ぶ。判断不能なら0。整数だけ返す。\n"
              + json.dumps({"発言": phrase, "文脈": context, "候補(ID,表現,文脈,文体)": candidates},
                           ensure_ascii=False))
    run = subprocess.run(["ollama", "run", model], input=prompt, text=True,
                         capture_output=True, timeout=180)
    if run.returncode:
        raise ValueError("Ollamaの実行失敗: " + run.stderr.strip()[-400:])
    answer = run.stdout.strip()
    allowed = {str(r[0]) for r in candidates}
    print("モデルの推定候補 " + answer if answer in allowed else "モデルの判定は保留です。")


def render(db, mid, context, style):
    rows = list(db.execute("SELECT phrase,context,style FROM forms WHERE mid=? ORDER BY phrase", (mid,)))
    if style:
        rows = [r for r in rows if r[2] == style]
    exact = [r for r in rows if r[1] == norm(context)]
    selected = exact or [r for r in rows if not r[1]]
    print("\n".join(dict.fromkeys(r[0] for r in selected)) or "この条件に登録された表現はありません。")


def main():
    p = argparse.ArgumentParser(description="個人用の意味と言葉のノート")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo")
    sub.add_parser("list")
    a = sub.add_parser("add", help="数値グラフを登録してIDを取得")
    a.add_argument("graph")
    for cmd in ("read", "say", "teach"):
        a = sub.add_parser(cmd)
        if cmd != "read":
            a.add_argument("id", type=int)
        if cmd != "say":
            a.add_argument("phrase")
        a.add_argument("--context", default="")
        if cmd == "read":
            a.add_argument("--model", help="任意のOllamaモデル名")
        else:
            a.add_argument("--style", default="通常" if cmd == "teach" else "")
    args = p.parse_args()
    path = Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share")/"imi-core"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with sqlite3.connect(path/"memory.sqlite3") as db:
        db.execute("BEGIN IMMEDIATE")
        setup(db)
        db.commit()
        if args.cmd in (None, "demo"):
            for ctx in ("年末の大掃除", "国際紛争", ""):
                print("「これは戦争だ。」  文脈 =", ctx or "指定なし")
                interpret(db, "これは戦争だ。", ctx, None)
            print("意味1を通常の言葉で")
            render(db, 1, "", "通常")
            print("意味1を年末の比喩で")
            render(db, 1, "年末の大掃除", "比喩")
        elif args.cmd == "read":
            interpret(db, args.phrase, args.context, args.model)
        elif args.cmd == "say":
            render(db, args.id, args.context, args.style)
        elif args.cmd == "teach":
            bind(db, args.id, args.phrase, args.context, args.style)
            print("登録済み", args.id)
        elif args.cmd == "add":
            graph = graph_key(args.graph)
            db.execute("INSERT OR IGNORE INTO meanings(graph) VALUES(?)", (graph,))
            print(db.execute("SELECT id FROM meanings WHERE graph=?", (graph,)).fetchone()[0])
        else:
            for mid, graph in db.execute("SELECT id,graph FROM meanings ORDER BY id"):
                print(mid, graph)
                for phrase, ctx, style in db.execute("SELECT phrase,context,style FROM forms WHERE mid=?", (mid,)):
                    print("  ", phrase, ctx or "共通", style)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        sys.exit("実行できませんでした: " + str(exc))
