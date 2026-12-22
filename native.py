#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.parse import urlsplit

import numpy as np
import r17_board as sb
import r17_lex as lx
import r17_reasoning09a as r09
from r17_device import DeviceEngine, DeviceUnavailable, device_options, show_devices, check_device

os.umask(0o077)
ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state"
CORPUS = STATE / "corpus"
FEEDBACK = STATE / "feedback.jsonl"
MODEL = STATE / "model.npz"
PEERS = STATE / "peers.json"
STATE.mkdir(exist_ok=True)
CORPUS.mkdir(exist_ok=True)
SPECIAL = ["<BOS>", "<EOS>", "<DOC>", "<USER>", "<MATE>"]
BOS, EOS, DOC, USER, MATE = range(5)
BYTES = [f"<B{i:02x}>" for i in range(256)]
RELATIONS = ("forward", "reverse", "context", "dialogue", "composition", "DSG-candidate", "CCE-candidate")
R = len(RELATIONS)
K = 8
F = 14
DECAY = 0.65

def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def record(path, data):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(data, ensure_ascii=False) + "\n")

def ingest(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"存在しません: {path}")
    files = [path] if path.is_file() else sorted(path.rglob("*"))
    added = 0
    for file in files:
        if not file.is_file() or file.is_symlink():
            continue
        if STATE in file.resolve().parents:
            continue
        if file.suffix.lower() not in {".txt", ".md", ".json", ".jsonl", ".csv", ".py", ".rst", ".org"}:
            continue
        raw = file.read_bytes()
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            print("skip non-UTF8:", file)
            continue
        key = hashlib.sha256(raw).hexdigest()
        target = CORPUS / (key + ".txt")
        if target.exists():
            continue
        target.write_bytes(raw)
        record(STATE / "sources.jsonl", {"sha256": key, "source": str(file), "bytes": len(raw), "kind": "observation"})
        print("ingested:", file)
        added += 1
    print("new documents:", added)

def learn(prompt, response):
    if not prompt.strip() or not response.strip():
        raise ValueError("empty dialogue")
    record(FEEDBACK, {"prompt": prompt, "response": response, "origin": "operator", "time": time.time()})

class Vocab:
    def __init__(self, tokens):
        self.tokens = tokens
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.max_span = max((len(t) for t in tokens[261:]), default=1)

    @classmethod
    def build(cls, texts, limit=None):
        base = cls(SPECIAL + BYTES)
        budget = None if limit is None else max(0, limit-len(base.tokens))
        return base.expanded(texts, budget=budget)


    def expanded(self, texts, budget=None, min_count=3, span_max=4):
        """No global vocabulary ceiling: append IDs without moving old ones."""
        if budget is not None and budget < 0:
            raise ValueError("growth budget must not be negative")
        if budget == 0:
            return self
        known = self.ids
        chars = Counter()
        spans = Counter()
        for text in texts:
            chars.update(c for c in text if c not in known)
            for n in range(2, span_max+1):
                for i in range(len(text)-n+1):
                    s = text[i:i+n]
                    if s not in known and not any(c.isspace() for c in s):
                        spans[s] += 1

        # Never discard or renumber existing IDs. New characters come first.
        additions = [
            c for c, _ in sorted(chars.items(), key=lambda p: (-p[1], p[0]))
        ]
        additions += [
            s for s, count in sorted(
                spans.items(), key=lambda p: (-p[1]*(len(p[0])-1), p[0])
            ) if count >= min_count
        ]
        if budget is not None:
            additions = additions[:budget]
        return Vocab(self.tokens + additions)

    def encode(self, text):
        ids = []
        i = 0
        while i < len(text):
            for n in range(min(self.max_span, len(text)-i), 0, -1):
                if i+n <= len(text):
                    s = text[i:i+n]
                    k = self.ids.get(s)
                    if k is not None and k >= 261:
                        ids.append(k)
                        i += n
                        break
            else:
                ids.extend(5+b for b in text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, ids):
        raw = bytearray()
        for i in ids:
            i = int(i)
            if 5 <= i < 261:
                raw.append(i-5)
            elif i >= 261:
                raw.extend(self.tokens[i].encode("utf-8"))
        return raw.decode("utf-8", errors="replace")

class Bridge:
    """Original DSG/CCE unchanged; candidate relations use separate graph channels."""
    def __init__(self):
        self.mate = None
        self.error = None
        # V30 is an explicit opt-in; preserve the legacy route by default.
        self.arrow_v30 = os.environ.get("R17_ARROW_V30") == "1"
        folder = ROOT / "legacy/core/affinity/core/dsg"
        try:
            sys.path.insert(0, str(folder / "engines"))
            sys.path.insert(0, str(folder))
            spec = importlib.util.spec_from_file_location("r17_original_dsg", folder / "mate.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            self.mate = mod.Mate(STATE / "dsg.json", context="native", perspective="mate")
        except Exception as e:
            self.error = str(e)
            print("DSG bridge unavailable:", self.error, file=sys.stderr)

    @staticmethod
    def frame(packet=None, affinity=0.0, dialogue=0.0):
        packet = packet or {}
        f = np.zeros(F, dtype=np.float32)
        f[0] = affinity
        f[1] = dialogue
        readings = packet.get("MAEV", [])
        if isinstance(readings, list):
            for row in readings:
                if not isinstance(row, dict):
                    continue
                axis = row.get("axis")
                score = row.get("score")
                if axis in ("M", "A", "E", "V"):
                    i = ("M", "A", "E", "V").index(axis)
                    if isinstance(score, (int, float)):
                        f[2+i] = math.tanh(score)
                        f[6+i] = 1
        tfs = packet.get("TFS", {})
        if isinstance(tfs, dict):
            f[10] = bool(tfs.get("conflicts"))
        alpha = packet.get("alpha", {})
        if isinstance(alpha, dict):
            selected = alpha.get("selected_blend")
            if selected in ("+alpha", "-alpha"):
                f[11] = 1 if selected == "+alpha" else -1
                f[12] = 1
        then = packet.get("Then", {})
        if isinstance(then, dict):
            frontier = then.get("frontier", [])
            if isinstance(frontier, list):
                f[13] = min(math.log1p(len(frontier))/5, 1)
        return f

    @staticmethod
    def links(obj, channel):
        result = []
        def visit(x):
            if isinstance(x, dict):
                a, b = x.get("source"), x.get("target")
                if isinstance(a, str) and isinstance(b, str):
                    if a and b and a not in ("unknown", "none") and b not in ("unknown", "none") and len(a) <= 100 and len(b) <= 100:
                        result.append((channel, a, b))
                for value in x.values():
                    visit(value)
            elif isinstance(x, (list, tuple)):
                for value in x:
                    visit(value)
        visit(obj)
        return result[:256]

    def observe(self, text, affinity=0.0, dialogue=0.0):
        if self.arrow_v30:
            from arrow_v30.bridge import capture, append
            append(STATE / "arrow-v30.jsonl", capture(text, metadata={
                "affinity": affinity, "dialogue": dialogue,
                "source": "native.bridge", "legacy_hints_enabled": False}))
        if self.mate is None:
            return self.frame(None, affinity, dialogue), []
        try:
            p = self.mate.run(text)
            candidates = [p.get("input", {}).get("candidates", []), p.get("exploration", {})]
            links = [] if self.arrow_v30 else self.links(candidates, 5)
            try:
                cce = self.mate.cce_view()
                if not self.arrow_v30:
                    links += self.links(cce, 6)
            except Exception as e:
                cce = {"error": str(e)}
            with (STATE / "bridge.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps({"input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "packet": p, "CCE": cce, "links": links}, ensure_ascii=False, default=str) + "\n")
            return self.frame(p, affinity, dialogue), links
        except Exception as e:
            print("DSG bridge error:", e, file=sys.stderr)
            return self.frame(None, affinity, dialogue), []

class RelationGraph:
    def __init__(self, vocab):
        self.vocab = vocab
        self.edges = defaultdict(Counter)
    def add(self, relation, a, b, weight=1.0):
        self.edges[(int(a), relation)][int(b)] += weight
    def observe(self, seq):
        for i, a in enumerate(seq):
            if i+1 < len(seq):
                b = seq[i+1]
                self.add(0, a, b)
                self.add(1, b, a)
            for d in (2, 3, 4):
                if i+d < len(seq):
                    b = seq[i+d]
                    self.add(2, a, b, 1/d)
                    self.add(2, b, a, 1/d)
        if USER in seq and MATE in seq:
            u = seq.index(USER)
            m = seq.index(MATE)
            before = seq[u+1:m]
            after = seq[m+1:m+13]
            for a in before[-32:]:
                for b in after:
                    self.add(3, a, b, 0.1)
    def composition(self):
        for i, span in enumerate(self.vocab.tokens):
            if i < 261 or len(span) < 2:
                continue
            for char in span:
                for j in self.vocab.encode(char):
                    self.add(4, i, j)
                    self.add(4, j, i)
    def hints(self, links):
        for relation, a, b in links:
            for x in self.vocab.encode(a)[-12:]:
                for y in self.vocab.encode(b)[:12]:
                    self.add(relation, x, y, 0.2)
    def compile(self):
        n = len(self.vocab.tokens)
        ids = np.zeros((n, R, K), dtype=np.int32)
        weights = np.zeros((n, R, K), dtype=np.float32)
        for (a, relation), counter in self.edges.items():
            items = counter.most_common(K)
            total = sum(v for _, v in items)
            if total <= 0:
                continue
            for i, (b, value) in enumerate(items):
                ids[a, relation, i] = b
                weights[a, relation, i] = value / total
        return ids, weights

class Native:
    """Graph-activated recurrent language model."""
    def __init__(self, vocab, neighbors, weights, dim=48, hidden=96, seed=17):
        self.vocab = vocab
        self.neighbors = neighbors
        self.weights = weights
        self.dim = dim
        self.hidden = hidden
        self.steps = 0
        self.reasoning_gate = r09.LossGate()
        self._device_engine = None
        self.rng = np.random.default_rng(seed)
        n = len(vocab.tokens)
        def init(shape):
            return self.rng.normal(0, 0.06, shape).astype(np.float32)
        self.p = {
            "E": init((n, dim)),
            "W": init(((R+1)*dim+F, hidden)),
            "H": init((hidden, hidden)),
            "b": np.zeros(hidden, np.float32),
            "O": init((hidden, n)),
            "c": np.zeros(n, np.float32),
        }
        sb.initialize(self.p, self.rng, dim, hidden)
        self.p["R09_in"] = np.zeros((len(r09.FEATURE_KEYS), hidden), np.float32)
        self.board_enabled = True
        self.last_board = None
        self.acc = {k: np.zeros_like(v) for k, v in self.p.items()}


    def expand_vocab(self, vocab):
        """Grow E/O/c and their optimizer buffers; preserve all old values."""
        old = self.vocab
        n = len(old.tokens)
        extra = len(vocab.tokens) - n
        if extra < 0 or vocab.tokens[:n] != old.tokens:
            raise ValueError("existing token IDs changed")
        if extra == 0:
            return

        # Initialize a new unit from its old spelling rather than erase
        # the knowledge already carried by constituent units.
        e, out, bias = [], [], []
        shift = 2.0 + math.log1p(extra / max(n, 1))
        center = float(np.median(self.p["c"]))
        for token in vocab.tokens[n:]:
            parts = old.encode(token)
            if not parts:
                raise ValueError("cannot initialize empty token")
            e.append(self.p["E"][parts].mean(axis=0))
            out.append(self.p["O"][:, parts].mean(axis=1))
            bias.append(min(center, float(self.p["c"][parts].mean())) - shift)

        new_arrays = {
            "E": (np.stack(e).astype(np.float32), 0),
            "O": (np.stack(out, axis=1).astype(np.float32), 1),
            "c": (np.asarray(bias, dtype=np.float32), 0),
        }

        for name, (addition, axis) in new_arrays.items():
            self.p[name] = np.concatenate(
                (self.p[name], addition), axis=axis
            )
            self.acc[name] = np.concatenate(
                (self.acc[name], np.zeros_like(addition)), axis=axis
            )

        # Recompiled by train() before the next forward pass. Padding
        # also keeps the object structurally valid until then.
        shape = (extra, R, K)
        self.neighbors = np.concatenate(
            (self.neighbors, np.zeros(shape, dtype=np.int32)), axis=0
        )
        self.weights = np.concatenate(
            (self.weights, np.zeros(shape, dtype=np.float32)), axis=0
        )
        self.vocab = vocab


    def use_device(self, mode="CPU"):
        if self._device_engine is not None:
            self._device_engine.sync()
        self._device_engine = None
        if mode == "CPU":
            print("device mode: CPU | NumPy")
        else:
            self._device_engine = DeviceEngine(self, mode)

    def zero(self, batch):
        return (np.zeros((batch, self.hidden), np.float32),
                np.zeros((batch, R, self.dim), np.float32),
                np.zeros((batch, sb.N), np.float32))

    def forward(self, x, f, h0, g0, s0, anchor, neighbors=None, weights=None, structure=None):
        p = self.p
        neighbors = self.neighbors if neighbors is None else neighbors
        weights = self.weights if weights is None else weights
        ni = neighbors[x]
        nw = weights[x]
        message = (p["E"][ni] * nw[..., None]).sum(axis=2)
        g = DECAY*g0 + (1-DECAY)*message
        z = np.concatenate([p["E"][x], g.reshape(len(x), -1), f], axis=1)
        pre = z @ p["W"] + h0 @ p["H"] + p["b"]
        if self.board_enabled:
            field, moves = sb.forward_np(p, p["E"][x], h0, s0, anchor)
            pre = pre + (field @ p["B_out"])/math.sqrt(sb.N)
        else:
            field, moves = np.zeros_like(s0), ()
        if structure is not None:
            pre = pre + structure @ p["R09_in"]
        h = np.tanh(pre)
        logits = h @ p["O"] + p["c"]
        return logits, h, g, field, (x, ni, nw, z, h0, h, s0, field, moves, structure)

    def train_batch(self, xs, ys, masks, frames, rate, anchors=None, structures=None):
        if anchors is None:
            anchors = sb.anchors_for_batch(self.vocab, xs)
        if self._device_engine is not None:
            return self._device_engine.train_batch(xs, ys, masks, frames, rate, anchors, structures)
        p = self.p
        batch, steps = xs.shape
        h, g, field = self.zero(batch)
        stack = []
        loss = 0.0
        count = max(float(masks.sum()), 1)
        for t in range(steps):
            logits, h, g, field, cache = self.forward(
                xs[:, t], frames[:, t] if frames.ndim == 3 else frames, h, g, field, anchors[:, t],
                structure=structures[:, t] if structures is not None else None)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            truth = probs[np.arange(batch), ys[:, t]]
            loss -= (np.log(np.maximum(truth, 1e-12)) * masks[:, t]).sum()
            probs[np.arange(batch), ys[:, t]] -= 1
            probs *= masks[:, t, None] / count
            stack.append((cache, probs))
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dh = np.zeros_like(h)
        dg = np.zeros_like(g)
        ds = np.zeros_like(field)
        for cache, dy in reversed(stack):
            x, ni, nw, z, h0, h, s0, field, moves, structure = cache
            grads["O"] += h.T @ dy
            grads["c"] += dy.sum(axis=0)
            dh += dy @ p["O"].T
            da = dh * (1-h*h)
            if structure is not None:
                grads["R09_in"] += structure.T @ da
            grads["W"] += z.T @ da
            grads["H"] += h0.T @ da
            grads["b"] += da.sum(axis=0)
            dz = da @ p["W"].T
            dh = da @ p["H"].T
            demb = dz[:, :self.dim]
            if self.board_enabled:
                grads["B_out"] += (field.T @ da)/math.sqrt(sb.N)
                ds += (da @ p["B_out"].T)/math.sqrt(sb.N)
                db_emb, db_h, ds = sb.backward_np(
                    p, grads, ds, field, moves, p["E"][x], h0, s0)
                demb = demb + db_emb
                dh += db_h
            np.add.at(grads["E"], x, demb)
            dg += dz[:, self.dim:(R+1)*self.dim].reshape(batch, R, self.dim)
            contribution = dg[:, :, None, :] * nw[..., None] * (1-DECAY)
            np.add.at(grads["E"], ni.reshape(-1), contribution.reshape(-1, self.dim))
            dg *= DECAY
        norm = math.sqrt(sum(float((v*v).sum()) for v in grads.values()))
        clip = min(1.0, 5.0/max(norm, 1e-8))
        for k in p:
            if k == "R09_in" and structures is None:
                continue
            if not self.board_enabled and k in sb.KEYS:
                continue
            d = grads[k] * clip
            self.acc[k] *= 0.98
            self.acc[k] += 0.02*d*d
            p[k] -= rate*d / (np.sqrt(self.acc[k])+1e-6)
        self.steps += 1
        return float(loss/count)

    def save(self):
        if self._device_engine is not None:
            self._device_engine.sync()
        tmp = MODEL.with_suffix(".tmp")
        metadata = json.dumps({"tokens": self.vocab.tokens, "dim": self.dim, "hidden": self.hidden, "steps": self.steps, "relations": RELATIONS, "model_version": 4,
                               "semantic_board": {"words": sb.WORDS, "moves": sb.MOVES},
                               "reasoning_09a": self.reasoning_gate.export(),
                               "reasoning_feature_keys": r09.FEATURE_KEYS}, ensure_ascii=False)
        with tmp.open("wb") as out:
            np.savez_compressed(out, metadata=np.array(metadata), neighbors=self.neighbors, weights=self.weights, **self.p, **{"acc_"+k: v for k, v in self.acc.items()})
        os.replace(tmp, MODEL)

    @classmethod
    def load(cls):
        if not MODEL.exists():
            raise SystemExit("先に ./enok train を実行してください")
        with np.load(MODEL, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata"].item()))
            obj = cls(Vocab(meta["tokens"]), d["neighbors"], d["weights"], meta["dim"], meta["hidden"])
            obj.steps = meta["steps"]
            obj.reasoning_gate = r09.LossGate(meta.get("reasoning_09a"))
            present = [k in d for k in sb.KEYS]
            if any(present) and not all(present):
                raise ValueError("incomplete semantic-board checkpoint")
            if all(present):
                meta_board = meta.get("semantic_board", {})
                if tuple(meta_board.get("words", ())) != sb.WORDS or tuple(map(tuple,meta_board.get("moves", ()))) != sb.MOVES:
                    raise ValueError("checkpoint semantic board geometry differs")
            else:
                # Keep all original parameters and optimizer state exactly.
                # Zero board readout makes first prediction identical to v0.3.
                sb.initialize(obj.p, obj.rng, obj.dim, obj.hidden, migrated=True)
                obj.acc.update({k: np.zeros_like(obj.p[k]) for k in sb.KEYS})
            if "R09_in" in d and tuple(meta.get("reasoning_feature_keys", ())) != r09.FEATURE_KEYS:
                raise ValueError("reasoning feature schema differs")
            for k in obj.p:
                if k == "R09_in" and k not in d:
                    continue  # exact warm start from pre-0.9a checkpoint
                if k in sb.KEYS and not all(present):
                    continue
                if d[k].shape != obj.p[k].shape or d["acc_"+k].shape != obj.acc[k].shape:
                    raise ValueError("checkpoint array shape mismatch: "+k)
                obj.p[k] = d[k].copy()
                obj.acc[k] = d["acc_"+k].copy()
        return obj

    def runtime_graph(self, links):
        if not links:
            return self.neighbors, self.weights
        neighbors = self.neighbors.copy()
        weights = self.weights.copy()
        local = RelationGraph(self.vocab)
        local.hints(links)
        for (a, relation), counter in local.edges.items():
            merged = Counter()
            for b, w in zip(neighbors[a, relation], weights[a, relation]):
                if w > 0:
                    merged[int(b)] += float(w)
            merged.update(counter)
            items = merged.most_common(K)
            neighbors[a, relation] = 0
            weights[a, relation] = 0
            total = sum(w for _, w in items)
            for i, (b, w) in enumerate(items):
                neighbors[a, relation, i] = b
                weights[a, relation, i] = w/total
        return neighbors, weights

    def score_continuation(self, prompt, continuation, frame):
        """Actual teacher-forced autoregressive log-probability over the full vocabulary."""
        if self._device_engine is not None:
            return self._device_engine.score_continuation(prompt, continuation, frame)
        ids = ([BOS, USER] + self.vocab.encode(prompt) + [MATE])[-768:]
        target = self.vocab.encode(continuation)
        if not target:
            raise ValueError("empty continuation")
        h, g, field = self.zero(1)
        f = np.asarray(frame, np.float32).reshape(1, F)
        stream = sb.AnchorStream(self.vocab)
        def step(token,h,g,field):
            return self.forward(np.array([token]),f,h,g,field,stream.step(token)[None,:])[:4]
        for token in ids:
            logits,h,g,field=step(token,h,g,field)
        total=0.0
        for i,token in enumerate(target):
            z=logits[0].astype(np.float64)
            maximum=z.max()
            total += float(z[token]-maximum-np.log(np.exp(z-maximum).sum()))
            if i+1<len(target):
                logits,h,g,field=step(token,h,g,field)
        return {"tokens":len(target),"mean_logp":total/len(target)}

    def generate(self, prompt, frame, links=(),
                 history=(), limit=100, temperature=0.8,
                 dialogue=True, reasoning=None):

        if self._device_engine is not None:
            return self._device_engine.generate(
                prompt, frame, links, history, limit, temperature, dialogue, reasoning
            )

        if temperature <= 0:
            raise ValueError("temperature must be positive")
        ids = [BOS]
        if dialogue:
            for q, a in history:
                ids += [USER] + self.vocab.encode(q) + [MATE] + self.vocab.encode(a) + [EOS]
            ids += [USER] + self.vocab.encode(prompt) + [MATE]
        else:
            ids += [DOC] + self.vocab.encode(prompt)
        ids = ids[-768:]
        neighbors, weights = self.runtime_graph(links)
        h, g, field = self.zero(1)
        stream = sb.AnchorStream(self.vocab)
        f = np.asarray(frame, np.float32).reshape(1, F)
        for token in ids:
            logits, h, g, field, _ = self.forward(
                np.array([token]), f, h, g, field,
                stream.step(token)[None,:], neighbors, weights)
        output = []
        structural = None
        for _ in range(limit):
            scores = logits[0].astype(np.float64)
            scores[[BOS, DOC, USER, MATE]] = -np.inf
            scores /= temperature
            k = min(24, len(scores))
            best = np.argpartition(scores, -k)[-k:]
            probs = np.exp(scores[best] - scores[best].max())
            probs /= probs.sum()
            token = int(self.rng.choice(best, p=probs))
            if token == EOS:
                break
            output.append(token)
            if reasoning is not None:
                update = reasoning(output)
                if update is not None:
                    next_frame, next_links, next_structure = update
                    structural = np.asarray(next_structure, np.float32).reshape(1, -1)
                    f = np.asarray(next_frame, np.float32).reshape(1, F)
                    neighbors, weights = self.runtime_graph(next_links)
            logits, h, g, field, _ = self.forward(
                np.array([token]), f, h, g, field,
                stream.step(token)[None,:], neighbors, weights, structure=structural)
        self.last_board = field[0].copy() if self.board_enabled else None
        return self.vocab.decode(output)

def corpus():
    docs = [p.read_text(encoding="utf-8") for p in sorted(CORPUS.glob("*.txt"))]
    pairs = []
    if FEEDBACK.exists():
        for line in FEEDBACK.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            pairs.append((row["prompt"], row["response"], 1.0))
    for text in docs:
        for match in re.finditer(r"「([^」\n]{2,400})」\s*[、。]?\s*" r"「([^」\n]{2,400})」", text):
            pairs.append((match[1], match[2], 0.0))
    # Only explicitly adopted links enter learning, not model guesses.
    pairs.extend((meaning, form, 1.0) for meaning, form in lx.Ledger(STATE).adopted())
    return docs, pairs

def train(args):
    docs, pairs = corpus()
    if not docs and not pairs:
        raise SystemExit("学習資料がありません")

    previous = MODEL.exists() and not args.fresh

    if args.grow < 0 or args.min_count < 1 or args.span_max < 1:
        raise SystemExit("growth >= 0, min-count >= 1, span-max >= 1 required")

    if previous:
        model = Native.load()
        base = model.vocab
    else:
        base = Vocab(SPECIAL + BYTES)

    texts = docs + [
        s for q, a, _ in pairs for s in (q, a)
    ]
    budget = None if args.grow_all else args.grow
    print("scanning vocabulary candidates...", flush=True)
    # Give evidence-adopted complete lexical forms the first growth slots.
    # --grow 0 still forbids all growth; existing IDs never move.
    forms = list(dict.fromkeys(form for _,form in lx.Ledger(STATE).adopted()
                                if form not in base.ids))
    if budget is not None:
        forms = forms[:budget]
    seeded = Vocab(base.tokens+forms) if forms else base
    remainder = None if budget is None else budget-len(forms)
    vocab = seeded.expanded(
        texts, budget=remainder,
        min_count=args.min_count, span_max=args.span_max
    )
    old_size = len(base.tokens)
    new_size = len(vocab.tokens)
    print(f"vocabulary growth: {old_size} -> {new_size} (+{new_size-old_size})")
    print("global vocabulary limit: none")

    if args.preview_growth:
        return

    if previous:
        model.expand_vocab(vocab)

    graph = RelationGraph(vocab)
    graph.composition()
    bridge = Bridge()
    samples = []
    left = args.bridge_limit

    def sample(seq, text, affinity, dialogue):
        nonlocal left
        if left > 0:
            frame, links = bridge.observe(text, affinity, dialogue)
            graph.hints(links)
            left -= 1
        else:
            frame = Bridge.frame(None, affinity, dialogue)
        graph.observe(seq)
        samples.append((np.array(seq, dtype=np.int32), frame))

    for text in docs:
        for i in range(0, len(text), 4096):
            part = text[i:i+4096]
            seq = [BOS, DOC] + vocab.encode(part) + [EOS]
            sample(seq, part, 0.0, 0.0)
    for q, a, affinity in pairs:
        seq = [BOS, USER] + vocab.encode(q) + [MATE] + vocab.encode(a) + [EOS]
        sample(seq, q+"\n"+a, affinity, 1.0)
    neighbors, weights = graph.compile()
    if previous:
        model.neighbors = neighbors
        model.weights = weights
    else:
        model = Native(vocab, neighbors, weights, hidden=args.hidden)
    model.reasoning_gate = r09.LossGate(model.reasoning_gate.export(),
                                           threshold=args.reasoning_loss, window=args.reasoning_window)
    if args.reasoning_every < 1:
        raise ValueError("reasoning every must be positive")
    reasoner = r09.IntermediateReasoner(bridge, STATE, stride=args.reasoning_stride)
    print("reasoning 0.9a:", args.reasoning, model.reasoning_gate.export())
    sizes = np.array([len(s)-1 for s, _ in samples], dtype=np.float64)
    sizes /= sizes.sum()

    model.board_enabled = not args.board_off
    model.use_device(args.device)
    print("semantic board:", "OFF" if args.board_off else "9x9 toroidal recurrent field")
    print("documents:", len(docs))
    print("dialogues:", len(pairs))
    print("vocabulary:", len(vocab.tokens))
    print("relation groups:", len(graph.edges))
    print("DSG bridge:", "available" if bridge.mate else "unavailable")
    print("parameters:", sum(p.size for p in model.p.values()))
    for i in range(args.steps):
        xs = np.full((args.batch, args.length), EOS, np.int32)
        ys = xs.copy()
        masks = np.zeros(xs.shape, np.float32)
        frames = np.zeros((args.batch, F), np.float32)
        prefixes = []
        selected = model.rng.choice(len(samples), size=args.batch, p=sizes)
        for b, s in enumerate(selected):
            seq, frame = samples[s]
            start = int(model.rng.integers(max(1, len(seq)-args.length)))
            # Retain enough preceding token bytes to detect a board word across a window boundary.
            prefixes.append(seq[max(0,start-sb._TRAIL):start])
            window = seq[start:start+args.length+1]
            n = len(window)-1
            xs[b, :n] = window[:-1]
            ys[b, :n] = window[1:]
            masks[b, :n] = 1
            frames[b] = frame
        anchors = sb.anchors_for_batch(model.vocab, xs, prefixes)
        structures = None
        # A bounded intervention inside a training window. No target or future
        # part of that window is passed to the intermediate reasoner.
        if model.reasoning_gate.enabled(args.reasoning) and model.steps % args.reasoning_every == 0:
            b = (model.steps // args.reasoning_every) % args.batch
            valid = int(masks[b].sum())
            mid = valid // 2
            if mid > 0 and mid < valid:
                seq, old_frame = samples[selected[b]]
                consumed = list(prefixes[b]) + list(xs[b, :mid])
                prefix = model.vocab.decode(consumed)
                update = reasoner.step(prefix, affinity=float(old_frame[0]),
                                       dialogue=float(old_frame[1]), stage="training",
                                       segments=r09.typed_prefix(model.vocab, consumed))
                if update is not None:
                    next_frame, _, next_structure = update
                    structures = np.zeros((args.batch, args.length, len(r09.FEATURE_KEYS)), np.float32)
                    structures[b, mid:] = next_structure
                    frames = np.repeat(frames[:, None, :], args.length, axis=1)
                    frames[b, :mid] = Bridge.frame(None, float(old_frame[0]), float(old_frame[1]))
                    frames[b, mid:] = next_frame
        loss = model.train_batch(xs, ys, masks, frames, args.rate, anchors, structures)
        if args.reasoning == "auto" and model.reasoning_gate.observe(loss, model.steps):
            print("reasoning 0.9a ON: step", model.steps, "mean loss",
                  round(model.reasoning_gate.mean, 5), flush=True)
        if (i+1) % 20 == 0 or i == 0:
            print("step:", model.steps, "loss:", round(loss, 5), flush=True)
        if (i+1) % 100 == 0:
            model.save()
    model.save()
    print("saved:", MODEL)

def reply(model, bridge, text, history=(), affinity=1.0, tokens=100, temperature=0.8,
          reasoner=None):
    frame, links = bridge.observe(text, affinity, 1.0)
    callback = None if reasoner is None else reasoner.generation_callback(
        text, model.vocab, affinity=affinity, dialogue=1.0)
    return model.generate(text, frame, links, history=history, limit=tokens,
                          temperature=temperature, reasoning=callback)

def chat(args):
    model = Native.load()
    model.board_enabled = not args.board_off
    model.use_device(args.device)
    bridge = Bridge()
    reasoner = (r09.IntermediateReasoner(bridge, STATE, stride=args.reasoning_stride)
                if model.reasoning_gate.enabled(args.reasoning) else None)
    print("reasoning 0.9a:", "ON" if reasoner else "OFF")
    history = []
    last = None
    print("owner <-> R17 native")
    print(":quit :new :learn 応答 :board :word 意味 :lex :revise ID feedback")
    print("affinity:", args.affinity)
    while True:
        try:
            text = input("owner> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip() in (":quit", "/quit", "exit", "quit"):
            break
        if text == ":new":
            history.clear()
            last = None
            model.last_board = None
            continue
        if text == ":board":
            sb.report(model.last_board, model.p["B_kernel"])
            continue
        if text == ":lex":
            lx.list_entries(lx.Ledger(STATE))
            continue
        if text.startswith(":word "):
            meaning=text[6:].strip()
            try:
                gf,links=bridge.observe(meaning,args.affinity,1.0)
                lx.search(model,lx.Ledger(STATE),CORPUS,Bridge.frame(None,args.affinity,1.0),
                          meaning=meaning,generation_frame=gf,links=links)
            except (ValueError, OSError) as e:
                print("lex:", e)
            continue
        if text.startswith(":revise "):
            try:
                key,feedback=text[8:].strip().split(maxsplit=1)
                ledger=lx.Ledger(STATE)
                co,ca,_=ledger.read()
                k=ledger.resolve(key,ca)
                gf,links=bridge.observe(co[ca[k]["concept"]]["meaning"],args.affinity,1.0)
                lx.search(model,ledger,CORPUS,Bridge.frame(None,args.affinity,1.0),
                          concept=ca[k]["concept"],parent=k,feedback=feedback,
                          generation_frame=gf,links=links)
            except (ValueError,OSError) as e:
                print("lex:", e)
            continue
        if text.startswith(":learn "):
            if last is None:
                print("まだ学習対象の入力がありません")
                continue
            learn(last, text[7:].strip())
            print("学習記録へ追加。次回 train で反映。")
            continue
        if not text.strip():
            continue
        answer = reply(model, bridge, text, history, args.affinity, args.tokens, args.temperature, reasoner)
        print("mate>", answer)
        last = text
        history.append((text, answer))
        history = history[-8:]
        record(STATE / "dialogue.jsonl", {"input": text, "output": answer, "origin": "native-generation"})

def db():
    conn = sqlite3.connect(STATE / "mail.sqlite3")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mail (
            id INTEGER PRIMARY KEY,
            sender TEXT NOT NULL,
            recipient TEXT NOT NULL,
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            created REAL NOT NULL,
            parent INTEGER
        )
    """)
    return conn

def mail_send(sender, recipient, subject, body, parent=None):
    with db() as conn:
        cur = conn.execute("INSERT INTO mail (sender,recipient,subject,body,created,parent) VALUES (?,?,?,?,?,?)", (sender, recipient, subject, body, time.time(), parent))
        return cur.lastrowid

def mail(args):
    if args.action == "send":
        print("mail:", mail_send("owner", args.recipient, args.subject, args.body))
        return
    with db() as conn:
        if args.action == "inbox":
            for row in conn.execute("SELECT id,sender,subject FROM mail WHERE recipient=? ORDER BY id DESC", (args.recipient,)):
                print(*row)
            return
        row = conn.execute("SELECT * FROM mail WHERE id=?", (args.id,)).fetchone()
    if row is None:
        raise SystemExit("mail not found")
    if args.action == "read":
        print("From:", row[1])
        print("To:", row[2])
        print("Subject:", row[3])
        print(row[4])
    elif args.action == "dispatch":
        if row[2] != "mate":
            raise SystemExit("mate宛のメールを指定してください")

        model = Native.load()
        model.board_enabled = not args.board_off
        model.use_device(args.device)
        answer = reply(model, Bridge(), row[4])
        mid = mail_send("mate", row[1], "Re: "+row[3], answer, row[0])
        print("mate>", answer)
        print("mail:", mid)

def peers():
    return json.loads(PEERS.read_text(encoding="utf-8")) if PEERS.exists() else {}

def peer_add(args):
    url = urlsplit(args.endpoint)
    if url.username or url.password or not url.hostname:
        raise SystemExit("invalid endpoint")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")):
        raise SystemExit("HTTPSまたはloopbackのみ使用可能")
    if args.key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", args.key_env):
        raise SystemExit("invalid key environment variable")
    data = peers()
    data[args.name] = {"endpoint": args.endpoint, "model": args.model, "key_env": args.key_env}
    atomic_json(PEERS, data)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def external(peer, messages):
    headers = {"Content-Type": "application/json"}
    env = peer.get("key_env")
    if env:
        key = os.environ.get(env)
        if not key:
            raise SystemExit(f"環境変数 {env} を設定してください")
        headers["Authorization"] = "Bearer "+key
    req = Request(peer["endpoint"], data=json.dumps({"model": peer["model"], "messages": messages, "stream": False}).encode("utf-8"), headers=headers, method="POST")
    with build_opener(NoRedirect()).open(req, timeout=120) as response:
        raw = response.read(2097153)
    if len(raw) > 2097152:
        raise ValueError("response too large")
    return json.loads(raw)["choices"][0]["message"]["content"]

def ai(args):
    config = peers().get(args.name)
    if config is None:
        raise SystemExit("先に peer add で接続先を登録してください")
    if not 1 <= args.rounds <= 6:
        raise SystemExit("rounds: 1..6")

    model = Native.load()
    model.board_enabled = not args.board_off
    model.use_device(args.device)
    bridge = Bridge()
    history = []
    messages = [{"role": "user", "content": args.text}]
    for i in range(args.rounds):
        answer = external(config, messages)
        print(args.name+">", answer)
        mail_send(args.name, "mate", "AI dialogue", answer)
        native = reply(model, bridge, answer, history)
        print("mate>", native)
        mail_send("mate", args.name, "AI dialogue", native)
        history.append((answer, native))
        messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": native}]

def lex_command(args):
    ledger=lx.Ledger(STATE)
    if args.action=="list":
        lx.list_entries(ledger,args.concept)
        return
    if args.action=="show":
        lx.show(ledger,args.id)
        return
    if args.action=="correct":
        lx.correct(ledger,args.id,args.surface,args.lang,args.source,args.note)
        return
    if args.action=="evidence":
        lx.add_evidence(ledger,args.id,args.axis,args.verdict,args.source,args.note)
        return
    if args.action in ("adopt","reject","withdraw"):
        lx.decide(ledger,args.id,{"adopt":"adopted","reject":"rejected","withdraw":"provisional"}[args.action],
                  args.source,args.note)
        return
    m=Native.load()
    m.board_enabled=not args.board_off
    m.use_device(args.device)
    f=Bridge.frame(None,1.0,1.0)
    if args.action=="score":
        lx.evaluate(ledger,m,CORPUS,f,args.id)
        return
    if args.action=="revise":
        co,ca,_=ledger.read();k=ledger.resolve(args.id,ca)
        meaning=co[ca[k]["concept"]]["meaning"];concept=ca[k]["concept"];parent=k;feedback=args.feedback
    else:
        meaning=args.meaning;concept=None;parent=None;feedback=None
    gf,links=Bridge().observe(meaning,1.0,1.0)
    lx.search(m,ledger,CORPUS,f,meaning=meaning,lang=args.lang,concept=concept,
              generation_frame=gf,links=links,
              parent=parent,feedback=feedback,samples=args.samples,rounds=args.rounds,
              tokens=args.tokens,temperature=args.temperature,seed=args.seed)

def lex_options(sub):
    p=sub.add_parser("lex",help="provisional multilingual lexical exploration and evidence")
    cmds=p.add_subparsers(dest="action",required=True)
    for name in ("propose","revise"):
        q=cmds.add_parser(name)
        if name=="propose":
            q.add_argument("meaning")
        else:
            q.add_argument("id")
            q.add_argument("feedback")
        q.add_argument("--lang",default="any",help="requested language, not a verified label")
        q.add_argument("--samples",type=int,default=3)
        q.add_argument("--rounds",type=int,default=2)
        q.add_argument("--tokens",type=int,default=12)
        q.add_argument("--temperature",type=float,default=.85)
        q.add_argument("--seed",type=int)
        q.add_argument("--board-off",action="store_true")
        device_options(q)
    q=cmds.add_parser("score")
    q.add_argument("id")
    q.add_argument("--board-off",action="store_true")
    device_options(q)
    q=cmds.add_parser("list")
    q.add_argument("concept",nargs="?")
    q=cmds.add_parser("show")
    q.add_argument("id")
    q=cmds.add_parser("correct")
    q.add_argument("id")
    q.add_argument("surface")
    q.add_argument("--lang",default="any")
    q.add_argument("--source",required=True)
    q.add_argument("--note",required=True)
    q=cmds.add_parser("evidence")
    q.add_argument("id")
    q.add_argument("axis",choices=lx.AXES)
    q.add_argument("verdict",choices=lx.VERDICTS)
    q.add_argument("--source",required=True)
    q.add_argument("--note",required=True)
    for name in ("adopt","reject","withdraw"):
        q=cmds.add_parser(name)
        q.add_argument("id")
        q.add_argument("--source",required=True)
        q.add_argument("--note",required=True)

def main():
    parser = argparse.ArgumentParser(prog="enok")
    sub = parser.add_subparsers(dest="cmd", required=True)
    lex_options(sub)

    p = sub.add_parser("ingest")
    p.add_argument("path", nargs="?", default="documents")

    p = sub.add_parser("train")
    device_options(p)
    r09.options(p, train=True)
    p.add_argument("--board-off", action="store_true", help="disable direct board field for comparison")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--length", type=int, default=24)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--rate", type=float, default=0.001)
    p.add_argument("--bridge-limit", type=int, default=16)
    p.add_argument("--fresh", action="store_true")
    growth = p.add_mutually_exclusive_group()
    growth.add_argument("--grow", type=int, default=2048,
                        help="new units per training run; no global ceiling")
    growth.add_argument("--grow-all", action="store_true",
                        help="append every qualifying new unit; may be expensive")
    p.add_argument("--min-count", type=int, default=3,
                   help="minimum corpus occurrences for multi-character units")
    p.add_argument("--span-max", type=int, default=4,
                   help="max characters in newly discovered spans")
    p.add_argument("--preview-growth", action="store_true",
                   help="count vocabulary growth without training or saving")

    p = sub.add_parser("chat")
    device_options(p)
    r09.options(p)
    p.add_argument("--board-off", action="store_true", help="disable direct board field for comparison")
    p.add_argument("--affinity", type=float, default=1.0)
    p.add_argument("--tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)

    p = sub.add_parser("generate")
    device_options(p)
    r09.options(p)
    p.add_argument("--board-off", action="store_true", help="disable direct board field for comparison")
    p.add_argument("text")
    p.add_argument("--tokens", type=int, default=100)

    p = sub.add_parser("learn")
    p.add_argument("prompt")
    p.add_argument("response")

    sub.add_parser("status")
    sub.add_parser("devices")
    p = sub.add_parser("board", help="inspect the board field after processing input")
    p.add_argument("text")
    device_options(p)

    p = sub.add_parser("peer")
    ps = p.add_subparsers(dest="action", required=True)
    add = ps.add_parser("add")
    add.add_argument("name")
    add.add_argument("endpoint")
    add.add_argument("model")
    add.add_argument("--key-env", default="")
    ps.add_parser("list")

    p = sub.add_parser("ai")
    device_options(p)
    p.add_argument("--board-off", action="store_true", help="disable direct board field for comparison")
    p.add_argument("name")
    p.add_argument("text")
    p.add_argument("--rounds", type=int, default=1)

    p = sub.add_parser("mail")
    ms = p.add_subparsers(dest="action", required=True)
    q = ms.add_parser("send")
    q.add_argument("recipient")
    q.add_argument("subject")
    q.add_argument("body")

    q = ms.add_parser("inbox")
    q.add_argument("recipient", nargs="?", default="owner")

    for action in ("read", "dispatch"):
        q = ms.add_parser(action)
        q.add_argument("id", type=int)
        if action == "dispatch":
            device_options(q)
            q.add_argument("--board-off", action="store_true")

    a = parser.parse_args()
    if not getattr(a, "preview_growth", False):
        check_device(getattr(a, "device", "CPU"))
    if a.cmd == "lex":
        lex_command(a)
    elif a.cmd == "ingest":
        ingest(a.path)
    elif a.cmd == "train":
        if min(a.steps, a.batch, a.length, a.hidden) < 1:
            raise SystemExit("training dimensions must be positive")
        train(a)
    elif a.cmd == "learn":
        learn(a.prompt, a.response)
    elif a.cmd == "chat":
        chat(a)
    elif a.cmd == "generate":
        model = Native.load()
        model.board_enabled = not a.board_off
        model.use_device(a.device)
        bridge = Bridge()
        f, links = bridge.observe(a.text)
        callback = None
        if model.reasoning_gate.enabled(a.reasoning):
            reasoner = r09.IntermediateReasoner(bridge, STATE, stride=a.reasoning_stride)
            callback = reasoner.generation_callback(a.text, model.vocab)
        print(model.generate(a.text, f, links, dialogue=False, limit=a.tokens, reasoning=callback))
    elif a.cmd == "devices":
        show_devices()
    elif a.cmd == "board":
        model = Native.load()
        model.use_device(a.device)
        # No answer generated, no DSG log written. Observe the direct field only.
        model.generate(a.text, Bridge.frame(), limit=0, dialogue=False)
        sb.report(model.last_board, model.p["B_kernel"])

    elif a.cmd == "status":
        docs, pairs = corpus()
        print("documents:", len(docs))
        print("dialogue samples:", len(pairs))
        print("trained:", MODEL.exists())
        nconcept,ncandidate,nadopted=lx.Ledger(STATE).counts()
        print("lexical concepts:",nconcept)
        print("lexical hypotheses:",ncandidate)
        print("adopted lexical forms:",nadopted)
        if MODEL.exists():
            m = Native.load()
            print("learning steps:", m.steps)
            print("reasoning 0.9a:", m.reasoning_gate.export())
            print("vocabulary:", len(m.vocab.tokens))
            print("relation channels:", RELATIONS)
            print("graph links:", int(np.count_nonzero(m.weights)))
            print("parameters:", sum(p.size for p in m.p.values()))
            print("semantic board:", f"{sb.HEIGHT}x{sb.WIDTH}, recurrent torus")
            print("board parameters:", sum(m.p[k].size for k in sb.KEYS))
            print("board readout norm:", float(np.linalg.norm(m.p["B_out"])))
    elif a.cmd == "peer":
        if a.action == "add":
            peer_add(a)
        else:
            print(json.dumps(peers(), ensure_ascii=False, indent=2))
    elif a.cmd == "ai":
        ai(a)
    elif a.cmd == "mail":
        mail(a)

if __name__ == "__main__":
    try:
        main()
    except (DeviceUnavailable, ValueError) as e:
        raise SystemExit(str(e))
