"""Direct toroidal activation field; original immutable board is the coordinate source.

Lexical anchoring is a recognition mechanism, not a truth/meaning classifier.
The field retains all 81 positions; it neither replaces DSG nor collapses MAEV.
"""
from pathlib import Path
import importlib.util
import re
import math
import numpy as np

_source = Path(__file__).resolve().parent / "legacy/core/affinity/core/dsg/engines/semantic_board.py"
_spec = importlib.util.spec_from_file_location("_r17_original_board_geometry", _source)
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)

WORDS = tuple(word for row in board.BOARD for word in row)
N = len(WORDS)
HEIGHT, WIDTH = len(board.BOARD), len(board.BOARD[0])
MOVES = ((0,0),(-1,0),(1,0),(0,-1),(0,1))
MOVE_NAMES = ("stay", "up", "down", "left", "right")
KEYS = ("B_in", "B_context", "B_kernel", "B_out")
# All matches ending in the current token; handles multi-token and UTF-8 byte tokens.
_PATTERNS = {w.encode("utf-8"): i for i, w in enumerate(WORDS)}
_REGEX = re.compile(b"(?=(" + b"|".join(re.escape(w) for w in sorted(_PATTERNS,key=len,reverse=True)) + b"))")
_TRAIL = max(map(len, _PATTERNS))-1

def token_bytes(vocab, token):
    if token < 5:
        return None
    if token < 261:
        return bytes((token-5,))
    return vocab.tokens[token].encode("utf-8")

class AnchorStream:
    def __init__(self, vocab):
        self.vocab = vocab
        self.tail = b""
    def step(self, token):
        result = np.zeros(N, np.float32)
        raw = token_bytes(self.vocab, int(token))
        if raw is None:
            self.tail = b""
            return result
        buf = self.tail + raw
        old = len(self.tail)
        for match in _REGEX.finditer(buf):
            word = match[1]
            if match.start()+len(word)>old:
                result[_PATTERNS[word]] = 1
        self.tail = buf[-_TRAIL:]
        return result

def anchors_for_batch(vocab, xs, prefixes=None):
    b, t = xs.shape
    result = np.zeros((b, t, N), dtype=np.float32)
    for i in range(b):
        stream=AnchorStream(vocab)
        if prefixes is not None:
            for token in prefixes[i]:
                stream.step(token)
        for j in range(t):
            result[i,j]=stream.step(xs[i,j])
    return result

def shift_np(field, dy, dx):
    # Move a source cell to (y+dy,x+dx) modulo 9, exactly the original geometry.
    return np.roll(field.reshape(-1,HEIGHT,WIDTH), (dy,dx), (1,2)).reshape(-1,N)

def initialize(p, rng, dim, hidden, migrated=False):
    # Preserve the original hidden-state computation when loading a legacy model.
    p["B_in"] = rng.normal(0, .04, (dim, N)).astype(np.float32)
    p["B_context"] = rng.normal(0, .025, (hidden, N)).astype(np.float32)
    p["B_kernel"] = np.array([.50,.10,.10,.10,.10], dtype=np.float32)
    p["B_out"] = (np.zeros((N,hidden), dtype=np.float32) if migrated
                  else rng.normal(0, .025, (N,hidden)).astype(np.float32))

def forward_np(p, emb, h0, s0, anchor):
    # Each cell carries its own signed activity. Geometry is not logical entailment.
    moves = tuple(shift_np(s0, dy, dx) for dy,dx in MOVES)
    field = np.tanh((emb @ p["B_in"])/math.sqrt(emb.shape[-1]) + (h0 @ p["B_context"])/math.sqrt(h0.shape[-1]) +
                    .75 * anchor + sum(k*m for k,m in zip(p["B_kernel"], moves)))
    return field, moves

def backward_np(p, grads, ds, s, moves, emb, h0, s0):
    dfield=ds*(1-s*s)
    grads["B_in"] += (emb.T @ dfield)/math.sqrt(emb.shape[-1])
    grads["B_context"] += (h0.T @ dfield)/math.sqrt(h0.shape[-1])
    ds0 = np.zeros_like(s0)
    for i,((dy,dx),m) in enumerate(zip(MOVES,moves)):
        grads["B_kernel"][i] += np.sum(dfield*m)
        ds0 += p["B_kernel"][i]*shift_np(dfield,-dy,-dx)
    return ((dfield @ p["B_in"].T)/math.sqrt(emb.shape[-1]),
            (dfield @ p["B_context"].T)/math.sqrt(h0.shape[-1]), ds0)

def report(field, kernel=None):
    if field is None:
        print("まだ意味ボードの活動はありません")
        return
    f=np.asarray(field).reshape(HEIGHT, WIDTH)
    print("Semantic Board / signed activation / coordinates (y,x)")
    for y in range(HEIGHT):
        print(" ".join(f"{board.BOARD[y][x]}:{f[y,x]:+.3f}" for x in range(WIDTH)))
    if kernel is not None:
        print("movement:", " ".join(f"{m}={v:+.4f}" for m,v in zip(MOVE_NAMES,kernel)))
    print("activity is not a truth or value judgment")
