"""Mate core: the main loop sits with the subject, not the language model.

Additive prototype. Existing paths are untouched.

Order: subject/standpoint -> traceability -> meaning coordinates ->
chains -> adjudication -> next move. Prediction (a language model) is
plugged in as one reading among others, never as the base.
"""
from dataclasses import dataclass, field

import numpy as np

import semantic_board_chain as board
from order_v2 import Subjects, Subject, Provenance, ChainGraph, EvidenceGate

@dataclass
class Frame:
    """Subject, target, purpose, scope, authority — kept as structure,
    not compressed into condition scalars."""
    subject: str
    target: str = ""
    purpose: str = ""
    scope: str = ""
    authority: str = ""

@dataclass
class Mate:
    name: str
    subjects: Subjects = field(default_factory=Subjects)
    provenance: Provenance = field(default_factory=Provenance)
    graph: ChainGraph = field(default_factory=ChainGraph)
    trace: board.ChainTrace = field(default_factory=board.ChainTrace)
    field_state: np.ndarray = field(default_factory=lambda: np.zeros(board.N, np.float32))
    frame: Frame = None
    predictor: object = None  # optional callable(text)->reading; a component

    def __post_init__(self):
        if self.name not in self.subjects.by_name:
            self.subjects.add(Subject(self.name, "mate"))
        self.frame = Frame(subject=self.name)

    def hear(self, text, from_subject, purpose="", scope=""):
        """Receive as diplomacy: record who said it, for what, within what
        scope. Communication is not jurisdiction."""
        src = self.provenance.add(text, origin=from_subject, subject=from_subject)
        self.frame = Frame(subject=from_subject, target=self.name,
                           purpose=purpose, scope=scope)
        units = [w for w in text.replace("、", " ").split() if w]
        if len(units) < 2:
            units = [text[i:i + 2] for i in range(max(len(text) - 1, 1))]
        self.graph.observe_sequence(units, provenance=(src.sha256,))
        for unit in units:
            if board.locate(unit):
                anchor = board.anchor_for_word(unit)
                self.field_state = np.maximum(self.field_state * 0.8, anchor)
                self.trace.observe(self.field_state)
        return src

    def adjudicate(self, claim, reference):
        """Ruling, not prediction: does the reference match, is the relation
        preserved, is execution returned to its owner?"""
        pos_claim, pos_ref = board.locate(claim), board.locate(reference)
        return {
            "claim": claim, "reference": reference,
            "distance": (board.distance(pos_claim, pos_ref)
                         if pos_claim and pos_ref else None),
            "relation_strength": self.graph.strength_of(claim, reference),
            "frame": self.frame,
            "execution_owner": self.frame.subject if self.frame else None,
        }

    def balance(self):
        return board.balance(self.field_state)

    def next_move(self, candidates):
        """Choose the next move by chain and balance; prediction, if present,
        is one reading beside them."""
        scored = []
        bal = self.balance()
        for cand in candidates:
            pos = board.locate(cand)
            reading = self.predictor(cand) if self.predictor else None
            scored.append({
                "candidate": cand,
                "board_distance_from_centroid": (
                    board.distance(bal["centroid"], pos)
                    if pos and bal["centroid"] and bal["centroid"][0] is not None else None),
                "chain_strength": sum(e.strength for e in self.graph.edges
                                      if e.target == cand),
                "prediction_reading": reading,
            })
        return scored

    def propose(self, to_subject, proposal):
        """Diplomacy: a proposal, not a command. Agreement is separate."""
        return {"from": self.name, "to": to_subject, "proposal": proposal,
                "status": "proposed", "execution_owner": to_subject}

if __name__ == "__main__":
    mate = Mate("deg17")
    mate.hear("混沌 競技 実力", from_subject="allelse", purpose="育成")
    mate.hear("chaos contest ability", from_subject="allelse", purpose="育成")
    ruling = mate.adjudicate("混沌", "chaos")
    assert ruling["distance"] == 0.0 and ruling["execution_owner"] == "allelse"
    moves = mate.next_move(["決着", "coping", "恐怖"])
    assert moves and all("prediction_reading" in m for m in moves)
    bal = mate.balance()
    assert bal["centroid"][0] is not None
    print("mate core self-test PASS", mate.trace.summary())
