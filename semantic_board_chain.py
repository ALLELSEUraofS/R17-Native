"""Semantic board, chain/distance version (v2, additive).

The original board (legacy semantic_board.py via r17_board.py) is untouched
and remains the default. This module implements the board as originally
intended:

- Distance is primary: a word lights its cell strongly and nearby cells
  weakly, by toroidal distance. Exact match is the distance-0 special case,
  not a requirement.
- Chains are recorded: the activity centroid trajectory, row (grammar)
  transitions, and path length are kept as data.
- Balance is measured: centroid, block mass (3x3 bands), entropy, spread.
- Japanese and English board words anchor to the same coordinates from the
  start, so either language works initially.
- The board is versioned data with an explicit migration map, not an
  identity condition that rejects checkpoints.

Nothing here modifies existing code paths. Adoption is opt-in.
"""
import math
import re
import numpy as np

BOARD_VERSION = "kuku-9x9-v1"
ROWS_JA = ("がある", "として", "となった", "した", "された", "する", "しよう", "つかう", "できた")
ROWS_EN = ("exists", "as", "became", "felt", "was-done", "do", "let-us", "use", "achieved")
BOARD_JA = tuple(tuple(r.split()) for r in (
"混沌 真実 価値 概念 本質 未知 意味 構造 現象",
"競技 捜査 経済 芸術 哲学 分野 文学 数学 科学",
"実力 記録 貨幣 作品 命題 保存 小説 公式 論文",
"嫌悪 驚愕 欲望 激情 混乱 感情 不安 拒絶 恐怖",
"矛盾 不和 掠奪 洗脳 支配 妨害 回避 固定 汚染",
"挑戦 推理 文脈 思索 構築 分析 想像 計算 観測",
"変化 参照 評価 表現 提示 行動 交流 証明 確認",
"運動 披露 格付 成熟 定義 利用 伝達 学習 開発",
"決着 解決 取引 感動 統治 結果 安心 安定 対処",
))
BOARD_EN = tuple(tuple(r.split()) for r in (
"chaos truth value concept essence unknown meaning structure phenomenon",
"contest investigation economy art philosophy field literature mathematics science",
"ability record currency work proposition preservation novel formula paper",
"aversion astonishment desire passion confusion emotion anxiety rejection fear",
"contradiction discord plunder brainwashing domination obstruction avoidance fixation contamination",
"challenge reasoning context contemplation construction analysis imagination calculation observation",
"change reference evaluation expression presentation action exchange proof confirmation",
"movement disclosure rating maturity definition use transmission learning development",
"settlement resolution transaction inspiration governance result relief stability coping",
))
H = W = 9
N = H * W
WORDS_JA = tuple(w for row in BOARD_JA for w in row)
WORDS_EN = tuple(w for row in BOARD_EN for w in row)
_POS = {}
for _y in range(H):
    for _x in range(W):
        _POS[BOARD_JA[_y][_x]] = (_y, _x)
        _POS[BOARD_EN[_y][_x]] = (_y, _x)

def locate(word):
    """Board word (Japanese or English) -> coordinate, or None."""
    return _POS.get(word)

def toroidal_delta(a, b):
    """Shortest signed displacement from a to b on the 9x9 torus."""
    dy = (b[0] - a[0] + 4) % 9 - 4
    dx = (b[1] - a[1] + 4) % 9 - 4
    return dy, dx

def distance(a, b):
    dy, dx = toroidal_delta(a, b)
    return math.hypot(dy, dx)

def kernel_field(pos, sigma=1.0):
    """Soft anchor: 1.0 at pos, decaying with toroidal distance."""
    out = np.zeros(N, np.float32)
    for y in range(H):
        for x in range(W):
            d = distance(pos, (y, x))
            out[y * W + x] = math.exp(-(d * d) / (2.0 * sigma * sigma))
    return out

def anchor_for_word(word, sigma=1.0):
    pos = locate(word)
    if pos is None:
        return np.zeros(N, np.float32)
    return kernel_field(pos, sigma)

def anchor_for_distribution(weights, sigma=1.0):
    """weights: iterable of ((y, x), weight). For words placed by estimate."""
    out = np.zeros(N, np.float32)
    for pos, w in weights:
        out += float(w) * kernel_field(pos, sigma)
    return out

_PATTERNS = {w.encode("utf-8"): _POS[w] for w in list(WORDS_JA) + list(WORDS_EN)}
_REGEX = re.compile(b"(?=(" + b"|".join(re.escape(w) for w in sorted(_PATTERNS, key=len, reverse=True)) + b"))")
_TRAIL = max(map(len, _PATTERNS)) - 1

class SoftAnchorStream:
    """Drop-in shape of r17_board.AnchorStream, but distance-based and
    bilingual: Japanese and English board words light the same cells."""
    def __init__(self, vocab, sigma=1.0):
        self.vocab = vocab
        self.sigma = sigma
        self.tail = b""
    def step(self, token):
        from r17_board import token_bytes
        result = np.zeros(N, np.float32)
        raw = token_bytes(self.vocab, int(token))
        if raw is None:
            self.tail = b""
            return result
        buf = self.tail + raw
        old = len(self.tail)
        for match in _REGEX.finditer(buf):
            word = match[1]
            if match.start() + len(word) > old:
                result = np.maximum(result, kernel_field(_PATTERNS[word], self.sigma))
        self.tail = buf[-_TRAIL:]
        return result

def _circular_mean(values, weights):
    ang = 2.0 * math.pi * np.asarray(values, float) / 9.0
    s = float((weights * np.sin(ang)).sum())
    c = float((weights * np.cos(ang)).sum())
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    return (math.atan2(s, c) % (2.0 * math.pi)) * 9.0 / (2.0 * math.pi)

def balance(field):
    """Balance indicators for a field: centroid, block mass, entropy, spread."""
    f = np.asarray(field, float).reshape(H, W)
    w = np.maximum(f, 0.0)
    total = w.sum()
    if total <= 0:
        return {"centroid": None, "block_mass": None, "entropy": None, "spread": None}
    p = w / total
    ys, xs = np.mgrid[0:H, 0:W]
    cy = _circular_mean(ys.ravel(), p.ravel())
    cx = _circular_mean(xs.ravel(), p.ravel())
    blocks = p.reshape(3, 3, 3, 3).sum(axis=(1, 3))
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum() / math.log(N))
    spread = None
    if cy is not None and cx is not None:
        d2 = np.array([[distance((cy, cx), (y, x)) ** 2 for x in range(W)] for y in range(H)])
        spread = float(math.sqrt((p * d2).sum()))
    return {"centroid": (cy, cx), "block_mass": blocks, "entropy": entropy, "spread": spread}

class ChainTrace:
    """Records the chain: centroid trajectory and grammar (row) transitions."""
    def __init__(self):
        self.points = []
        self.row_transitions = {}
    def observe(self, field):
        b = balance(field)
        c = b["centroid"]
        if c is None or c[0] is None:
            return b
        if self.points:
            prev_row = int(round(self.points[-1][0])) % 9
            row = int(round(c[0])) % 9
            if row != prev_row:
                key = (prev_row, row)
                self.row_transitions[key] = self.row_transitions.get(key, 0) + 1
        self.points.append(c)
        return b
    def path_length(self):
        return sum(distance(a, b) for a, b in zip(self.points, self.points[1:]))
    def summary(self):
        return {"steps": len(self.points), "path_length": self.path_length(),
                "row_transitions": {(ROWS_JA[a], ROWS_JA[b]): n
                                    for (a, b), n in sorted(self.row_transitions.items())}}

def migration_map(old_words, new_words):
    """Explicit word->coordinate map between board versions, so a changed
    arrangement migrates instead of rejecting the checkpoint."""
    new_pos = {w: (i // W, i % W) for i, w in enumerate(new_words)}
    return {w: new_pos.get(w) for w in old_words}

if __name__ == "__main__":
    assert len(set(WORDS_JA)) == 81 and len(set(WORDS_EN)) == 81
    assert locate("混沌") == locate("chaos") == (0, 0)
    assert locate("恐怖") == locate("fear") == (3, 8)
    assert locate("対処") == locate("coping") == (8, 8)
    f = anchor_for_word("chaos")
    assert f[0] == 1.0 and 0.5 < f[1] < 0.7 and f[8] > 0.5  # wraps on torus
    assert np.allclose(anchor_for_word("混沌"), anchor_for_word("chaos"))
    b = balance(f)
    assert b["centroid"][0] is not None and 0.0 < b["entropy"] < 1.0
    trace = ChainTrace()
    for word in ("混沌", "競技", "実力", "嫌悪", "矛盾", "挑戦", "変化", "運動", "決着"):
        trace.observe(anchor_for_word(word))
    s = trace.summary()
    assert s["steps"] == 9 and s["path_length"] > 0 and s["row_transitions"]
    print("semantic board chain self-test PASS", s)
