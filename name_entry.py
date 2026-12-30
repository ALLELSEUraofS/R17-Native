"""Name Entry: first knowledge and registration work.

Registering what the first name is connected to: symbols, particles /
prepositions (direction), board words, unknown X. This is the foundation
work. Once the foundation is done, learning becomes a different kind;
that part has to be seen in operation, not decided here.
"""
from dataclasses import dataclass, field

@dataclass
class Entry:
    word: str
    kind: str  # name / symbol / particle / preposition / board / X
    direction: str = ""
    note: str = ""

@dataclass
class NameEntry:
    center: str
    entries: dict = field(default_factory=dict)
    foundation_done: bool = False

    def register(self, word, kind, direction="", note=""):
        if self.foundation_done:
            return None  # after foundation, learning is a different kind
        self.entries[word] = Entry(word, kind, direction, note)
        return self.entries[word]

    def register_symbols(self, symbols="!?.,"):
        for s in symbols:
            self.register(s, "symbol")
    def register_prepositions(self, words=("to", "from", "with", "for", "against")):
        for w in words:
            self.register(w, "preposition", direction=w)
    def register_particles(self, words=("は", "が", "を", "に", "へ", "と")):
        for w in words:
            self.register(w, "particle", direction=w)

    def finish_foundation(self):
        self.foundation_done = True
        return {"center": self.center, "entries": len(self.entries),
                "kinds": sorted({e.kind for e in self.entries.values()}),
                "next": "別の学習になる。そこは見ないとわからない"}

if __name__ == "__main__":
    ne = NameEntry("Rin")
    ne.register("Rin", "name")
    ne.register_symbols()
    ne.register_prepositions()
    ne.register_particles()
    ne.register("chaos", "board")
    ne.register("X-unknown", "X", note="謎の概念Xとして保持")
    result = ne.finish_foundation()
    assert ne.register("late", "board") is None
    print("name entry PASS", result)
