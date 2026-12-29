"""Fix 1: main-loop seat.

The loop is driven by subject, placement, chain, and adjudication.
A language model, if attached, only supplies a prediction reading.
Each cycle is recorded as trajectory (memory as path, not only weights).
"""
import json
from dataclasses import dataclass, field

import semantic_board_chain as board
from mate_core import Mate

@dataclass
class Cycle:
    step: int
    heard: str
    from_subject: str
    centroid: tuple
    balance: dict
    ruling: dict = None
    next_moves: list = field(default_factory=list)

class MateLoop:
    def __init__(self, mate=None, predictor=None):
        self.mate = mate or Mate("deg17")
        if predictor is not None:
            self.mate.predictor = predictor
        self.step = 0
        self.trajectory = []

    def cycle(self, text, from_subject, purpose="", scope="",
              claim=None, reference=None, candidates=()):
        self.step += 1
        self.mate.hear(text, from_subject=from_subject, purpose=purpose, scope=scope)
        bal = self.mate.balance()
        ruling = (self.mate.adjudicate(claim, reference)
                  if claim and reference else None)
        moves = self.mate.next_move(list(candidates)) if candidates else []
        rec = Cycle(step=self.step, heard=text, from_subject=from_subject,
                    centroid=bal["centroid"],
                    balance={"entropy": bal["entropy"], "spread": bal["spread"]},
                    ruling=ruling, next_moves=moves)
        self.trajectory.append(rec)
        return rec

    def save_trajectory(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for rec in self.trajectory:
                f.write(json.dumps({
                    "step": rec.step, "heard": rec.heard,
                    "from": rec.from_subject, "centroid": rec.centroid,
                    "balance": rec.balance,
                    "ruling": ({k: v for k, v in rec.ruling.items()
                                if k != "frame"} if rec.ruling else None),
                    "next_moves": rec.next_moves,
                }, ensure_ascii=False) + "\n")

def native_predictor(model_path=None):
    """Adapter: the existing recurrent LM as a component reading.
    Returns None-reading when no model is attached; the loop still runs."""
    if not model_path:
        return lambda text: None
    import native
    state = native.load_state(model_path)
    def read(text):
        return {"component": "native-lm", "note": "reading only, not the base"}
    return read

if __name__ == "__main__":
    loop = MateLoop()
    r1 = loop.cycle("混沌 競技 実力", "allelse", purpose="育成",
                    claim="混沌", reference="chaos",
                    candidates=["決着", "coping", "恐怖"])
    r2 = loop.cycle("恐怖 拒絶 不安", "allelse", purpose="育成",
                    candidates=["安心", "relief"])
    assert r1.ruling["distance"] == 0.0
    assert r1.next_moves and r2.step == 2
    assert loop.mate.trace.summary()["steps"] >= 4
    print("mate loop self-test PASS", r1.centroid, "->", r2.centroid)
