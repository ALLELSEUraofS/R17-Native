"""Fix 3: emotion as information, not a label or a sign.

MAEV axes keep independent candidates; Heartful branches stay a set of
live possibilities with sources, instead of collapsing to +/-1.
"""
from dataclasses import dataclass, field

AXES = ("M", "A", "E", "V")  # theory, action, emotion, value

@dataclass
class Candidate:
    axis: str
    reading: str
    strength: float = 1.0
    source: str = ""
    context: str = ""

@dataclass
class EmotionField:
    candidates: list = field(default_factory=list)
    branches: set = field(default_factory=set)  # live Heartful branches
    def observe(self, axis, reading, strength=1.0, source="", context=""):
        c = Candidate(axis, reading, strength, source, context)
        self.candidates.append(c)
        return c
    def open_branch(self, branch):
        self.branches.add(branch)
    def by_axis(self, axis):
        return [c for c in self.candidates if c.axis == axis]
    def conflicts(self):
        """Opposing readings on one axis are kept visible, not averaged away."""
        out = {}
        for axis in AXES:
            readings = {c.reading for c in self.by_axis(axis)}
            if len(readings) > 1:
                out[axis] = sorted(readings)
        return out
    def scalar_view(self):
        """Optional lossy reading for components that need numbers."""
        return {axis: sum(c.strength for c in self.by_axis(axis)) for axis in AXES}

if __name__ == "__main__":
    e = EmotionField()
    e.observe("E", "恐怖", 0.8, source="allelse", context="薬品の臭い")
    e.observe("E", "安心", 0.3, source="mate", context="消防確認後")
    e.observe("V", "安全", 1.0, source="allelse")
    e.open_branch("E-"); e.open_branch("V+")
    assert e.conflicts()["E"] == ["安心", "恐怖"]
    assert e.branches == {"E-", "V+"}
    print("fix3 PASS", e.conflicts(), e.scalar_view())
