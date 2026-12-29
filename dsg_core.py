"""DSG core, rebuilt from the original concept.

Purpose: reproduce human-like input/output thinking.
Learning: meaning connections are carved into a neuron-like network
through interaction. Reply comes from tracing connections.
CPU is the base; GPU, if present, is an accelerator reading only.
Neither is exclusive. No CCE. No next-token loss as the base.
"""
from dataclasses import dataclass, field
from collections import defaultdict

import semantic_board_chain as board
from tendency import Tendency, TendencyMemory, Turn, check_output, ConceptX

@dataclass
class Dice:
    """Inner crystal MAEV: shape, size, balance, rotation ease."""
    M: float = 0.5  # theory
    A: float = 0.5  # action
    E: float = 0.5  # emotion
    V: float = 0.5  # value
    priority: tuple = ("E", "V", "M", "A")
    def balance(self):
        vals = [self.M, self.A, self.E, self.V]
        mean = sum(vals) / 4
        spread = max(vals) - min(vals)
        return {"mean": mean, "spread": spread,
                "rotation_ease": 1.0 - spread,
                "existence_strength": mean * (1.0 - spread / 2)}

@dataclass
class DSG:
    name: str = "deg17"
    dice: Dice = field(default_factory=Dice)
    memory: TendencyMemory = field(default_factory=TendencyMemory)
    concepts: ConceptX = field(default_factory=ConceptX)
    links: dict = field(default_factory=lambda: defaultdict(float))
    device: str = "cpu"  # cpu base; gpu optional accelerator, both usable

    def hear(self, text, from_subject, tendency=None):
        tendency = tendency or Tendency(standpoint=from_subject)
        nodes = [w for w in text.replace("、", " ").split() if w] or [text]
        # carve: connections between co-present meanings strengthen
        for a in nodes:
            for b in nodes:
                if a < b:
                    self.links[(a, b)] = self.links[(a, b)] * 0.99 + 0.1
        self.memory.interact(Turn(from_subject, text, tendency), nodes)
        return nodes

    def trace(self, nodes, limit=5):
        """Reply candidates come from tracing connections."""
        scores = defaultdict(float)
        for (a, b), w in self.links.items():
            if a in nodes:
                scores[b] += w
            if b in nodes:
                scores[a] += w
        return sorted(scores.items(), key=lambda kv: -kv[1])[:limit]

    def cycle(self, text, from_subject, tendency=None, reply_tendency=None):
        nodes = self.hear(text, from_subject, tendency)
        candidates = self.trace(nodes)
        check = check_output(reply_tendency or self.memory.current_tendency(),
                             self.memory)
        return {
            "input": text, "from": from_subject, "nodes": nodes,
            "candidates": candidates,
            "dice": self.dice.balance(),
            "tendency_preserved": check["preserved"],
            "device": self.device,
        }

if __name__ == "__main__":
    d = DSG()
    d.hear("混沌 競技 実力", "allelse")
    d.hear("競技 実力 記録", "allelse")
    out = d.cycle("競技", "allelse")
    assert out["candidates"] and out["tendency_preserved"]
    print("dsg core self-test PASS", out)
