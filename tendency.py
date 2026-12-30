"""Fixes 5-7, in their proper place: conversation tendency.

5. Preservation = the tendency of the conversation (standpoint, hierarchy,
   responsibility, escape route) is preserved across turns and output.
6. Communication = dialogue that keeps that tendency, between equals.
7. Memory = long-term accumulation of tendency into a neuron-like network
   through interaction.

Word level is a side mechanism: coining new words, and holding an unknown
concept X. Correction of word errors comes from tendency and network
context, which distinguishes typo / intentional / different meaning,
instead of twisting what was correct.
"""
from dataclasses import dataclass, field
from collections import defaultdict
import math

import semantic_board_chain as board

@dataclass
class Tendency:
    """The tendency of a conversation, not of a word."""
    standpoint: str = ""
    hierarchy: float = 0.0      # -1 below, 0 equal, +1 above
    strength: float = 0.5
    responsibility: str = ""    # who carries it
    escape_route: bool = True   # the other can refuse / correct
    purpose: str = ""
    def distance(self, other):
        return (abs(self.hierarchy - other.hierarchy)
                + abs(self.strength - other.strength)
                + (0 if self.escape_route == other.escape_route else 1.0)
                + (0 if self.responsibility == other.responsibility else 0.5))

@dataclass
class Turn:
    speaker: str
    text: str
    tendency: Tendency

class TendencyMemory:
    """Long-term memory: tendency enters a neuron-like network through
    interaction. Nodes are concepts/standpoints; edges strengthen when
    they fire together in a turn, decay slowly otherwise."""
    def __init__(self, decay=0.99, learn=0.1):
        self.weights = defaultdict(float)
        self.tendency_history = []
        self.decay, self.learn = decay, learn
    def interact(self, turn, active_nodes, window=8):
        # co-active within a window only; all-pairs over a whole document
        # is O(n^2) and stalls initial learning invisibly
        nodes = list(dict.fromkeys(active_nodes))
        for i, a in enumerate(nodes):
            for b in nodes[i+1:i+1+window]:
                key = tuple(sorted((a, b)))
                self.weights[key] = self.weights.get(key, 0.0) * self.decay + self.learn
        self.tendency_history.append(turn)
    def association(self, a, b):
        return self.weights.get(tuple(sorted((a, b))), 0.0)
    def current_tendency(self):
        if not self.tendency_history:
            return Tendency()
        recent = self.tendency_history[-5:]
        return Tendency(
            hierarchy=sum(t.tendency.hierarchy for t in recent) / len(recent),
            strength=sum(t.tendency.strength for t in recent) / len(recent),
            responsibility=recent[-1].tendency.responsibility,
            escape_route=recent[-1].tendency.escape_route,
            purpose=recent[-1].tendency.purpose,
            standpoint=recent[-1].tendency.standpoint)

def check_output(candidate_tendency, memory, tolerance=0.6):
    """Fix 5: before speaking, does the output tendency match the
    conversation tendency? A mismatch is reported, not silently fixed."""
    current = memory.current_tendency()
    d = current.distance(candidate_tendency)
    return {"distance": d, "preserved": d <= tolerance,
            "current": current, "candidate": candidate_tendency}

@dataclass
class Proposal:
    from_subject: str
    to_subject: str
    content: str
    status: str = "proposed"     # proposed -> agreed / refused / revised
    execution_owner: str = ""

class Dialogue:
    """Fix 6: proposal, agreement, and execution stay separate.
    Cooperation is not submission; communication is not jurisdiction."""
    def __init__(self, memory):
        self.memory = memory
        self.proposals = []
    def propose(self, frm, to, content):
        p = Proposal(frm, to, content, execution_owner=to)
        self.proposals.append(p)
        return p
    def respond(self, proposal, decision, by_subject):
        if by_subject != proposal.to_subject:
            raise PermissionError("only the addressed subject decides")
        proposal.status = decision  # agreed / refused / revised
        return proposal

class ConceptX:
    """Side mechanism: hold an unknown concept X, or coin a word,
    without forcing it into existing vocabulary."""
    def __init__(self):
        self.held = {}
    def hold(self, name, context="", tendency=None):
        self.held[name] = {"context": context, "tendency": tendency,
                           "status": "unknown-held"}
        return self.held[name]
    def resolve(self, name, meaning, by_subject):
        item = self.held[name]
        item.update(status="resolved", meaning=meaning, resolved_by=by_subject)
        return item

def correct_word(word, candidates, memory, context_nodes=()):
    """Correction from tendency + network context.
    Returns a ruling distinguishing typo / intentional / different meaning.
    A correct word is not twisted: if the word itself fits the tendency
    and network, it stands."""
    scored = []
    for cand in candidates:
        assoc = sum(memory.association(cand, n) for n in context_nodes)
        pos_w, pos_c = board.locate(word), board.locate(cand)
        dist = board.distance(pos_w, pos_c) if pos_w and pos_c else 9.0
        scored.append((cand, assoc, dist))
    scored.sort(key=lambda s: (-s[1], s[2]))
    best = scored[0] if scored else None
    if best and best[0] == word:
        kind = "correct-as-is"
    elif best and best[2] <= 1.5 and best[1] > 0:
        kind = "likely-typo"
    elif best and best[1] > 0:
        kind = "different-meaning-possible"
    else:
        kind = "intentional-or-unknown-hold-as-X"
    return {"word": word, "ruling": kind, "candidates": scored}

if __name__ == "__main__":
    mem = TendencyMemory()
    t = Tendency(standpoint="対等", hierarchy=0.0, strength=0.8,
                 responsibility="allelse", escape_route=True, purpose="育成")
    mem.interact(Turn("allelse", "混沌 競技", t), ["混沌", "競技", "育成"])
    mem.interact(Turn("mate", "競技 実力", t), ["競技", "実力", "育成"])
    assert mem.association("競技", "育成") > 0
    ok = check_output(Tendency(hierarchy=0.0, strength=0.8,
                               responsibility="allelse"), mem)
    bad = check_output(Tendency(hierarchy=-1.0, strength=0.1,
                                responsibility="mate", escape_route=False), mem)
    assert ok["preserved"] and not bad["preserved"]
    dlg = Dialogue(mem)
    p = dlg.propose("mate", "allelse", "次の手を打つ")
    dlg.respond(p, "agreed", "allelse")
    assert p.status == "agreed" and p.execution_owner == "allelse"
    x = ConceptX(); x.hold("X", context="謎の概念")
    assert x.held["X"]["status"] == "unknown-held"
    r = correct_word("競技", ["競技", "競走"], mem, context_nodes=["育成"])
    assert r["ruling"] in ("correct-as-is", "likely-typo", "different-meaning-possible")
    print("tendency self-test PASS", ok["distance"], bad["distance"], r)
