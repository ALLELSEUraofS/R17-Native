"""0.9a: loss-gated intermediate reasoning. No external LLM or fixed answers.

Full structural records remain separate from the legacy numerical frame.
A projection is a route into Native, not a replacement for an Arrow/CCE graph.
"""
from collections import deque
from dataclasses import asdict
import json
import fcntl
import math
from pathlib import Path
import subprocess
import sys
from arrow.core import Ref
from arrow_v30.core import Graph, pack, uid
from arrow_v30.parser import observe, Document
from particle_power.core import ParticlePower

VERSION = "0.9a"
FEATURE_KEYS = ("observed", "documents", "resolved", "unresolved", "arrows",
                "source_is_arrow", "target_is_arrow", "composition_candidates",
                "cce_paths", "cce_propositions", "cce_analogies",
                "cce_input_relations", "pcs_observations", "tns_frame")


def features(packet):
    """Separate observable features only. The complete graph remains authoritative."""
    graph = packet["graph"]
    docs = packet.get("documents", [packet["document"]])
    cce = (packet.get("cce") or {}).get("active_cce", {})
    active = cce.get("active", {})
    vals = (1, len(docs), sum(d["root"] is not None for d in docs),
            sum(d["root"] is None for d in docs), len(graph["arrows"]),
            sum(r["source"]["kind"] == "arrow" for r in graph["arrows"]),
            sum(r["target"]["kind"] == "arrow" for r in graph["arrows"]),
            sum(e["type"] == "composition-candidate" for e in graph["events"]),
            len(active.get("paths", [])), len(active.get("propositions", [])),
            len(cce.get("analogical_candidates", [])),
            len(cce.get("input_relation_candidates", [])),
            len(packet["pcs"]["observations"]), int(packet["tns_frame"] is not None))
    return [math.log1p(v) for v in vals]



class LossGate:
    def __init__(self, saved=None, *, threshold=None, window=None):
        saved = saved or {}
        self.threshold = float(saved.get("threshold", 4.0) if threshold is None else threshold)
        self.window = int(saved.get("window", 20) if window is None else window)
        if not math.isfinite(self.threshold) or self.threshold <= 0 or self.window < 1:
            raise ValueError("reasoning threshold/window must be positive")
        same = (self.threshold == saved.get("threshold") and self.window == saved.get("window"))
        self.values = deque((v for v in saved.get("values", []) if math.isfinite(v)), maxlen=self.window)
        self.active = bool(saved.get("active", False)) if same else False
        if not same:
            self.values.clear()
        self.activated_step = saved.get("activated_step") if self.active else None

    def observe(self, loss, step):
        if not math.isfinite(loss):
            self.values.clear()
            return False
        self.values.append(float(loss))
        if not self.active and len(self.values) == self.window and self.mean < self.threshold:
            self.active = True
            self.activated_step = int(step)
            return True
        return False

    @property
    def mean(self):
        return sum(self.values)/len(self.values) if self.values else None

    def enabled(self, mode="auto"):
        if mode not in ("auto", "on", "off"):
            raise ValueError("invalid reasoning mode")
        return mode == "on" or (mode == "auto" and self.active)

    def export(self):
        return {"threshold": self.threshold, "window": self.window,
                "values": list(self.values), "active": self.active,
                "activated_step": self.activated_step}


def options(parser, *, train=False):
    parser.add_argument("--reasoning", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--reasoning-stride", type=int, default=16,
                        help="generation tokens between intermediate observations")
    if train:
        parser.add_argument("--reasoning-loss", type=float, default=None)
        parser.add_argument("--reasoning-window", type=int, default=None)
        parser.add_argument("--reasoning-every", type=int, default=20,
                            help="one intermediate training intervention every N batches")


def structure(text, *, origin_frame=None, bindings=(), cce=None, segments=()):
    """An actual V30 graph and PCS ledger; never identify labels across documents."""
    graph = Graph()
    graph.enabled = True
    segments = tuple(segments)
    if segments:
        # A combined transport string is not a single semantic expression.
        # Parse each explicitly separated source independently instead.
        doc = Document(uid(), text, None, "role-segmented transport; no cross-role parse")
        graph.event("segmented-input", metadata={"document": doc.id, "raw": text,
                    "origin": None if origin_frame is None else asdict(origin_frame)})
    else:
        doc = observe(graph, text, origin_frame=origin_frame)
    documents = [doc]
    segment_roles = []
    for role, part in segments:
        if part:
            item = observe(graph, part, origin_frame=origin_frame,
                           metadata={"surface_role": role})
            documents.append(item)
            segment_roles.append({"document": item.id, "role": role})
    pcs = ParticlePower(graph)
    pcs.enabled = bool(bindings)
    for row in bindings:
        row = dict(row)
        # Explicit caller choice; do not infer a linguistic connector or identity.
        if row.pop("bind_root", False):
            if doc.root is None:
                raise ValueError("cannot bind PCS to an unresolved root")
            row["arrow"] = doc.root
        pcs.observe(**row)
    rows = graph.arrows()
    for a in rows:
        ar = Ref("arrow", a.id)
        for endpoint, role in ((a.source, "source"), (a.target, "target")):
            if endpoint.kind == "arrow":
                graph.event("nested-relation", references=(ar, endpoint),
                            metadata={"role": role, "semantic_status": "unconfirmed"})
    # Bounded actual composition candidates; endpoint equality is not entailment.
    examined = 0
    for a in rows:
        for b in rows:
            if examined >= 128:
                break
            examined += 1
            if a.id != b.id and a.target == b.source:
                graph.path((Ref("arrow", a.id), Ref("arrow", b.id)),
                           metadata={"source": "same-explicit-document"})
        if examined >= 128:
            break
    if cce and cce.get("document"):
        graph.event("cce-observation-association",
                    references=(Ref("source-document", doc.id),
                                Ref("cce-document", cce["document"])),
                    metadata={"same_input": True, "concept_identity_asserted": False})
    return {"document": asdict(doc), "documents": [asdict(d) for d in documents], "graph": graph.export(),
            "segment_roles": segment_roles,
            "tns_frame": None if origin_frame is None else asdict(origin_frame),
            "pcs": pcs.export(), "cce": cce}


class IntermediateReasoner:
    """Use actual existing DSG and independent CCE; no replacement engine.

    Called on consumed prefixes, not on the expected next token. The returned
    DSG frame is fed into the next recurrent step; V30/CCE/PCS records are
    separately retained in their original structures.
    """
    def __init__(self, bridge, state, *, stride=16, cce=True):
        self.bridge = bridge
        self.state = Path(state)
        self.stride = int(stride)
        if self.stride < 1:
            raise ValueError("reasoning stride must be positive")
        self.use_cce = cce
        self.last = None
        self.events = 0
        self.session_id = uid()

    def cce(self, text, event):
        if not self.use_cce:
            return {"status": "disabled"}
        script = Path(__file__).resolve().parent / "legacy/core/affinity/cce_bridge.py"
        payload = {"state": str(self.state / "cce-09a.json"), "context": "native",
                   "view": "mate", "text": text, "source": event}
        try:
            self.state.mkdir(parents=True, exist_ok=True)
            with (self.state / "cce-09a.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                r = subprocess.run([sys.executable, str(script)], input=pack(payload),
                                   text=True, capture_output=True, timeout=45)
            if r.returncode:
                return {"status": "unavailable", "reason": r.stderr[-1000:]}
            return json.loads(r.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            return {"status": "unavailable", "reason": str(e)}

    def step(self, prefix, *, affinity=0.0, dialogue=0.0, origin_frame=None,
             bindings=(), stage="intermediate", segments=()):
        if not prefix.strip():
            return None
        self.events += 1
        frame, links = self.bridge.observe(prefix, affinity, dialogue)
        cce = self.cce(prefix, f"reasoning09a:{self.session_id}:{stage}:{self.events}")
        packet = structure(prefix, origin_frame=origin_frame, bindings=bindings, cce=cce, segments=segments)
        packet.update({"version": VERSION, "session": self.session_id, "stage": stage, "event": self.events,
                       "legacy_frame": [float(x) for x in frame],
                       "legacy_links": links})
        packet["features"] = dict(zip(FEATURE_KEYS, features(packet)))
        self.last = packet
        # Preserve both the structural record and the numerical projection.
        # Write one JSONL event; trained checkpoints are not touched here.
        self.state.mkdir(parents=True, exist_ok=True)
        with (self.state / "reasoning-09a.jsonl").open("a", encoding="utf-8") as out:
            fcntl.flock(out, fcntl.LOCK_EX)
            out.write(pack(packet) + "\n")
        return frame, links, features(packet)

    def generation_callback(self, prompt, vocab, *, affinity=0.0, dialogue=0.0):
        def update(output):
            if not output or len(output) % self.stride:
                return None
            prefix = prompt + "\n" + vocab.decode(output)
            return self.step(prefix, affinity=affinity, dialogue=dialogue,
                             stage="generation", segments=(("received-input", prompt),
                                                           ("native-generated-prefix", vocab.decode(output))))
        return update

def typed_prefix(vocab, tokens):
    """Keep explicit native role markers, without asserting semantic subjects."""
    roles = {0: "sequence-start", 1: "sequence-end", 2: "document",
             3: "received-input", 4: "native-response"}
    result = []
    role, piece = "unknown-prefix", []
    for token in map(int, tokens):
        if token in roles:
            if piece:
                result.append((role, vocab.decode(piece)))
            role, piece = roles[token], []
        else:
            piece.append(token)
    if piece:
        result.append((role, vocab.decode(piece)))
    return tuple(result)
