"""Order-corrected pipeline layer (v2, additive).

Existing modules and defaults are untouched. This layer puts the pieces in
the intended order:

0. Subjects/standpoints first: who exists, who decides.
1. Provenance as traceability, not immutability: texts and IDs may move,
   change, and be renumbered; what is kept is the chain of where they came
   from and what they became. "Never move" is not a requirement.
2. Meaning coordinates: semantic_board_chain (distance, balance).
3. Relation/grammar chains: paths, strength, and provenance are kept;
   nothing is truncated by frequency or renormalized away.
4. Vocabulary emergence: units are proposed from chain cohesion, not raw
   frequency alone.
5. State/balance objectives: balance and distance preservation are measured
   as guides alongside prediction loss, not after it.
6. Hypothesis/evidence/adoption: communication evidence ranks before model
   preference; teacher input enters through the evidence gate, not directly
   as training truth.
7. Structure-preserving operator packets: raw DSG/CCE structure is carried
   alongside any compressed frame, never replaced by it.
"""
import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

import semantic_board_chain as board

# 0. Subjects / standpoints -------------------------------------------------
@dataclass
class Subject:
    name: str
    role: str            # e.g. author, mate, teacher, guest
    decides: tuple = ()  # what this subject may decide (adoption, promotion...)
    standpoint: str = ""

class Subjects:
    def __init__(self):
        self.by_name = {}
    def add(self, subject):
        self.by_name[subject.name] = subject
        return subject
    def may_decide(self, name, what):
        s = self.by_name.get(name)
        return bool(s and what in s.decides)

# 1. Provenance --------------------------------------------------------------
@dataclass
class Source:
    text: str
    origin: str
    subject: str = ""
    sha256: str = ""
    def __post_init__(self):
        self.sha256 = hashlib.sha256(self.text.encode("utf-8")).hexdigest()

class Provenance:
    """Traceability, not immutability. Texts may be revised and IDs may be
    renumbered; every move is recorded as a chain step so nothing becomes
    untraceable. Freezing the original is not required and not done."""
    def __init__(self):
        self.sources = []
        self.history = []  # (kind, detail) chain of moves/revisions
    def add(self, text, origin, subject=""):
        src = Source(text, origin, subject)
        self.sources.append(src)
        self.history.append(("add", src.sha256, origin))
        return src
    def revise(self, src, new_text, by_subject=""):
        old = src.sha256
        src.text = new_text
        src.sha256 = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
        self.history.append(("revise", old, src.sha256, by_subject))
        return src
    def renumber(self, id_map, by_subject=""):
        """IDs may move. The map is the record; nothing is frozen."""
        self.history.append(("renumber", dict(id_map), by_subject))
        return id_map

# 3. Relation / grammar chains ------------------------------------------------
@dataclass
class Edge:
    source: str
    relation: str
    target: str
    strength: float = 1.0
    provenance: tuple = ()   # source sha256 / event ids, never dropped

class ChainGraph:
    """Relations as chains: no frequency truncation, no renormalization.
    Ranking is by board distance and evidence, not by how often it appeared."""
    def __init__(self):
        self.edges = []
        self._index = defaultdict(list)
    def add(self, source, relation, target, strength=1.0, provenance=()):
        e = Edge(source, relation, target, float(strength), tuple(provenance))
        self.edges.append(e)
        self._index[source].append(e)
        return e
    def observe_sequence(self, units, provenance=()):
        for a, b in zip(units, units[1:]):
            self.add(a, "next", b, 1.0, provenance)
        for a, b in zip(units, units[2:]):
            self.add(a, "skip1", b, 0.5, provenance)
    def neighbors(self, unit, limit=None):
        out = list(self._index.get(unit, ()))
        def rank(e):
            pa, pb = board.locate(e.source), board.locate(e.target)
            d = board.distance(pa, pb) if pa and pb else 9.0
            return (d, -e.strength)
        out.sort(key=rank)
        return out[:limit] if limit else out
    def paths(self, start, max_depth=4):
        """All chains from start, kept visible even without a composition rule."""
        found = []
        def walk(node, path, seen):
            if path:
                found.append(list(path))
            if len(path) >= max_depth:
                return
            for e in self._index.get(node, ()):
                if e.target in seen:
                    continue
                walk(e.target, path + [e], seen | {e.target})
        walk(start, [], {start})
        return found
    def strength_of(self, source, target):
        return sum(e.strength for e in self._index.get(source, ()) if e.target == target)

# 4. Vocabulary emergence -------------------------------------------------------
def propose_units(sequences, graph, min_cohesion=2.0, span_max=4):
    """Units emerge from chain cohesion: a span is proposed when its internal
    chain strength is high relative to its boundary strength. Frequency is
    recorded but is not the criterion."""
    span_count = Counter()
    for seq in sequences:
        text = "".join(seq)
        for n in range(2, span_max + 1):
            for i in range(len(text) - n + 1):
                span_count[text[i:i + n]] += 1
    proposals = []
    for span, count in span_count.items():
        internal = sum(graph.strength_of(span[i], span[i + 1]) for i in range(len(span) - 1))
        cohesion = internal / max(len(span) - 1, 1)
        if cohesion >= min_cohesion:
            proposals.append({"unit": span, "cohesion": cohesion, "count": count})
    proposals.sort(key=lambda p: (-p["cohesion"], p["unit"]))
    return proposals

# 5. Balance / distance objectives ----------------------------------------------
def balance_objective(field):
    """Guide values, reported beside prediction loss. Lower spread and a
    centroid near the board centre are not 'correct'; they are balance
    readings the author can steer by."""
    b = board.balance(field)
    return {"centroid": b["centroid"], "entropy": b["entropy"],
            "spread": b["spread"],
            "block_mass": None if b["block_mass"] is None else b["block_mass"].tolist()}

def distance_preservation(words, embeddings):
    """Correlation between board distance and embedding distance for board
    words. 1.0 means geometry survived learning; near 0 means it was
    overwritten. A reading, not a verdict."""
    pts = [(board.locate(w), np.asarray(e, float)) for w, e in zip(words, embeddings)]
    pts = [(p, e) for p, e in pts if p is not None]
    if len(pts) < 3:
        return None
    bd, ed = [], []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            bd.append(board.distance(pts[i][0], pts[j][0]))
            ed.append(float(np.linalg.norm(pts[i][1] - pts[j][1])))
    if np.std(bd) == 0 or np.std(ed) == 0:
        return None
    return float(np.corrcoef(bd, ed)[0, 1])

# 6. Evidence before preference ---------------------------------------------------
AXES = ("form", "meaning", "grammar", "communication")
@dataclass
class Candidate:
    surface: str
    concept: str
    model_scores: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)  # (axis, verdict, source)
    status: str = "provisional"
    def axis_support(self, axis):
        sup = sum(1 for a, v, _ in self.evidence if a == axis and v == "support")
        opp = sum(1 for a, v, _ in self.evidence if a == axis and v == "oppose")
        return sup, opp

def rank_candidates(candidates):
    """Communication evidence first, then meaning/grammar/form evidence,
    model preference last. No single scalar decides."""
    def key(c):
        order = []
        for axis in ("communication", "meaning", "grammar", "form"):
            sup, opp = c.axis_support(axis)
            order.append(-(sup - opp))
        order.append(-float(c.model_scores.get("form", 0.0)))
        return tuple(order)
    return sorted(candidates, key=key)

class EvidenceGate:
    """Teacher/operator input enters as evidence with a named source.
    It becomes training material only after explicit adoption by a subject
    who may decide it."""
    def __init__(self, subjects):
        self.subjects = subjects
        self.pending = []
        self.adopted = []
    def submit(self, prompt, response, source_subject):
        item = {"prompt": prompt, "response": response, "source": source_subject,
                "status": "evidence"}
        self.pending.append(item)
        return item
    def adopt(self, item, by_subject):
        if not self.subjects.may_decide(by_subject, "adopt_training"):
            raise PermissionError(f"{by_subject} may not adopt training material")
        item["status"] = "adopted"
        item["adopted_by"] = by_subject
        self.pending.remove(item)
        self.adopted.append(item)
        return item

# 7. Structure-preserving operator packets -----------------------------------------
def operator_packet(raw_packet, frame=None):
    """Carry the raw operator structure alongside any compressed frame.
    Compression is a view, never a replacement."""
    return {"raw": raw_packet, "frame": frame, "structure_preserved": True}

# Pipeline in the intended order -----------------------------------------------------
def run_order(subjects, provenance, sequences):
    """0 subjects -> 1 provenance -> 2 board -> 3 chains -> 4 vocabulary.
    Returns the readings each stage produces, in order."""
    graph = ChainGraph()
    for src, seq in zip(provenance.sources, sequences):
        graph.observe_sequence(seq, provenance=(src.sha256,))
    trace = board.ChainTrace()
    for seq in sequences:
        for unit in seq:
            if board.locate(unit):
                trace.observe(board.anchor_for_word(unit))
    units = propose_units(sequences, graph)
    return {"subjects": list(subjects.by_name),
            "sources": [s.sha256 for s in provenance.sources],
            "chain": trace.summary(),
            "proposed_units": units}

if __name__ == "__main__":
    subjects = Subjects()
    subjects.add(Subject("allelse", "author", decides=("adopt_training", "adopt_word")))
    subjects.add(Subject("mate", "mate"))
    prov = Provenance()
    prov.add("混沌 競技 実力", "note", "allelse")
    prov.add("chaos contest ability", "note-en", "allelse")
    seqs = [["混", "沌", "競", "技", "実", "力"], ["混", "沌", "競", "技"]]
    out = run_order(subjects, prov, seqs)
    assert out["proposed_units"], out
    gate = EvidenceGate(subjects)
    item = gate.submit("q", "a", "teacher")
    try:
        gate.adopt(item, "mate")
        raise AssertionError("mate must not adopt")
    except PermissionError:
        pass
    gate.adopt(item, "allelse")
    c1 = Candidate("x", "c", model_scores={"form": 0.9})
    c2 = Candidate("y", "c", model_scores={"form": 0.1},
                   evidence=[("communication", "support", "allelse")])
    assert rank_candidates([c1, c2])[0] is c2  # evidence before preference
    g = ChainGraph()
    g.add("混沌", "next", "競技", provenance=("src1",))
    g.add("競技", "next", "実力", provenance=("src1",))
    assert g.paths("混沌") and g.neighbors("混沌")[0].provenance == ("src1",)
    pkt = operator_packet({"MAEV": [{"axis": "M", "score": 1.0}]}, frame=[0.0] * 14)
    assert pkt["structure_preserved"] and pkt["raw"]["MAEV"]
    print("order v2 self-test PASS", out["proposed_units"][:3])
