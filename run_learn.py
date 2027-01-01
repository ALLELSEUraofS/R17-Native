"""Ordinary learning after initial learning. Version 0.9.

Movement, not form: links are a directed adjacency list, each turn
records its chain movement (board centroid trajectory, row transitions,
path length), and reply candidates are chosen by link strength plus
closeness to the recent movement pattern. Tendency memory persists in
the state. Saving is interval-based and unsorted, so automatic learning
does not stall on full-link scans or full sorts.

Usage:
  python3 run_learn.py
  python3 run_learn.py --once "hello !"
  python3 run_learn.py --auto --epochs 1
"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
from tokenize_keep_symbols import tokenize_en
from tendency import Tendency, TendencyMemory, Turn
from initial_learning import load_documents
from concept_placeholder import PlaceholderBook

VERSION = "0.9"

_BOARD_ROWS = (
    "混沌 真実 価値 概念 本質 未知 意味 構造 現象",
    "競技 捜査 経済 芸術 哲学 分野 文学 数学 科学",
    "実力 記録 貨幣 作品 命題 保存 小説 公式 論文",
    "嫌悪 驚愕 欲望 激情 混乱 感情 不安 拒絶 恐怖",
    "矛盾 不和 掠奪 洗脳 支配 妨害 回避 固定 汚染",
    "挑戦 推理 文脈 思索 構築 分析 想像 計算 観測",
    "変化 参照 評価 表現 提示 行動 交流 証明 確認",
    "運動 披露 格付 成熟 定義 利用 伝達 学習 開発",
    "決着 解決 取引 感動 統治 結果 安心 安定 対処",
    "chaos truth value concept essence unknown meaning structure phenomenon",
    "contest investigation economy art philosophy field literature mathematics science",
    "ability record currency work proposition preservation novel formula paper",
    "aversion astonishment desire passion confusion emotion anxiety rejection fear",
    "contradiction discord plunder brainwashing domination obstruction avoidance fixation contamination",
    "challenge reasoning context contemplation construction analysis imagination calculation observation",
    "change reference evaluation expression presentation action exchange proof confirmation",
    "movement disclosure rating maturity definition use transmission learning development",
    "settlement resolution transaction inspiration governance result relief stability coping",
)
COORD = {}
for _r, _row in enumerate(_BOARD_ROWS):
    for _c, _w in enumerate(_row.split()):
        COORD[_w] = (_r % 9, _c)

def chain_movement(tokens):
    pts = [COORD[t] for t in tokens if t in COORD]
    if not pts:
        return {"centroid": None, "row_transitions": [], "path_length": 0.0,
                "direction": None}
    cy = sum(p[0] for p in pts) / len(pts)
    cx = sum(p[1] for p in pts) / len(pts)
    path = sum(math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1])
               for i in range(len(pts)-1))
    rows = [pts[i+1][0]-pts[i][0] for i in range(len(pts)-1)]
    direction = None
    if len(pts) >= 2:
        direction = [pts[-1][0]-pts[0][0], pts[-1][1]-pts[0][1]]
    return {"centroid": [cy, cx], "row_transitions": rows,
            "path_length": path, "direction": direction}

class Links:
    """Directed adjacency: links[a][b] = strength."""
    def __init__(self):
        self.adj = defaultdict(dict)
        self.strongest = 1.0
        self.count = 0
    def add(self, a, b, v):
        if b not in self.adj[a]:
            self.count += 1
        self.adj[a][b] = v
        if v > self.strongest:
            self.strongest = v
    def carve(self, pairs):
        step = 0.1 * self.strongest
        for a, b in pairs:
            if a == b:
                continue
            cur = self.adj[a].get(b)
            if cur is None:
                self.count += 1
                cur = 0.0
            v = cur * 0.99 + step
            self.adj[a][b] = v
            if v > self.strongest:
                self.strongest = v
    def neighbours(self, a):
        return self.adj.get(a, {})
    def to_list(self):
        return [[a, b, v] for a, d in self.adj.items() for b, v in d.items()]

def load_state(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    links = Links()
    directed = data.get("version") == VERSION
    for a, b, v in data["foundation"]["links"]:
        links.add(a, b, v)
        if not directed:
            links.add(b, a, v)
    memory = TendencyMemory()
    saved = data.get("tendency_memory") or {}
    for a, b, v in saved.get("weights", []):
        memory.weights[tuple(sorted((a, b)))] = v
    for h in saved.get("history", []):
        memory.tendency_history.append(
            Turn(h["speaker"], h["text"], Tendency(**h["tendency"])))
    book = PlaceholderBook(data.get("placeholders"))
    return data, links, memory, book

def save_state(path, data, links, memory, movement_log, book=None):
    data["version"] = VERSION
    data["foundation"]["links"] = links.to_list()
    data["tendency_memory"] = {
        "weights": [[a, b, v] for (a, b), v in memory.weights.items()],
        "history": [{"speaker": t.speaker, "text": t.text,
                     "tendency": vars(t.tendency)}
                    for t in memory.tendency_history[-200:]],
    }
    data["movement_log"] = movement_log[-1000:]
    if book is not None:
        data["placeholders"] = book.to_list()[-1000:]
    Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

def cycle(text, center, links, memory, movement_log, book=None):
    tokens = tokenize_en(text)
    pairs = list(zip(tokens, tokens[1:]))
    pairs += [(center, t) for t in tokens if t != center]
    links.carve(pairs)
    memory.interact(Turn("other", text, Tendency(standpoint="other")), tokens)
    move = chain_movement(tokens)
    if book is not None:
        path = {"direction": move["direction"],
                "centroid": move["centroid"],
                "row_transitions": move["row_transitions"]}
        for t in tokens:
            if t not in COORD and t.isalpha() and len(book.items) < 1000:
                book.place(t, context=text[:80], path=path)
    movement_log.append(move)
    recent_dir = None
    for m in reversed(movement_log):
        if m["direction"] and m["direction"] != [0, 0]:
            recent_dir = m["direction"]
            break
    last_pt = None
    for t in reversed(tokens):
        if t in COORD:
            last_pt = COORD[t]
            break
    scores = {}
    token_set = set(tokens)
    for t in tokens:
        for b, v in links.neighbours(t).items():
            if b == center or b in token_set:
                continue
            score = v
            if recent_dir and last_pt and b in COORD:
                dy = COORD[b][0] - last_pt[0]
                dx = COORD[b][1] - last_pt[1]
                norm = math.hypot(dy, dx) or 1.0
                dnorm = math.hypot(recent_dir[0], recent_dir[1]) or 1.0
                cos = (dy*recent_dir[0] + dx*recent_dir[1]) / (norm*dnorm)
                score = v * (1.0 + 0.5 * cos)
                if cos < -0.5 and book is not None and len(book.items) < 1000:
                    book.mark_shifted(b, context="movement mismatch", path={"direction": [dy, dx]})
            if score > scores.get(b, -1):
                scores[b] = score
    reply = [w for w, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:8]]
    if reply:
        links.carve(list(zip(reply, reply[1:])))
        memory.interact(Turn(center, " ".join(reply),
                             Tendency(standpoint=center)), reply)
        movement_log.append(chain_movement(reply))
    return reply

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", default="state/foundation.json")
    p.add_argument("--once", default=None)
    p.add_argument("--auto", action="store_true")
    p.add_argument("--documents", default="documents")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--save-every", type=int, default=20)
    args = p.parse_args()
    data, links, memory, book = load_state(args.state)
    center = data["foundation"]["center"]
    movement_log = data.get("movement_log", [])
    print(f"ordinary learning v{VERSION}: center={center} links={links.count}")
    if args.auto:
        texts = load_documents(args.documents)
        for epoch in range(1, args.epochs + 1):
            for idx, text in enumerate(texts, 1):
                words = text.split()
                chunks = [" ".join(words[i:i+200])
                          for i in range(0, len(words), 200)] or [text]
                for chunk in chunks:
                    cycle(chunk, center, links, memory, movement_log, book)
                print(f"epoch {epoch} [{idx}/{len(texts)}] links={links.count}",
                      flush=True)
                if idx % args.save_every == 0:
                    save_state(args.state, data, links, memory, movement_log, book)
            save_state(args.state, data, links, memory, movement_log, book)
        print("automatic learning done, links:", links.count)
        return 0
    if args.once:
        print("reply candidates:",
              cycle(args.once, center, links, memory, movement_log, book))
        save_state(args.state, data, links, memory, movement_log, book)
        return 0
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text or text in ("quit", "exit"):
            break
        print(" ".join(cycle(text, center, links, memory, movement_log, book))
              or "(no trace yet)")
        save_state(args.state, data, links, memory, movement_log, book)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
