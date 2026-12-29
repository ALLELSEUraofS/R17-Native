"""Four elements as a regular tetrahedron. No hierarchy, simultaneous,
mutually dependent, recursive: each element is the product of the other
three. Signs decide the state; marks emerge from meaning and structure,
they are not assigned by threshold. Carving strength is relative,
never an absolute number.
"""
from dataclasses import dataclass

ELEMENTS = ("meaning", "action", "emotion", "value")
AXES = (("meaning", "action"), ("meaning", "emotion"), ("meaning", "value"),
        ("action", "emotion"), ("action", "value"), ("emotion", "value"))

STATES = {
    (1, 1, 1): "充実・幸福",
    (1, 1, -1): "葛藤",
    (1, -1, 1): "挫折",
    (1, -1, -1): "逆説的満足",
    (-1, 1, 1): "混乱",
    (-1, 1, -1): "反抗的快楽",
    (-1, -1, 1): "安心",
    (-1, -1, -1): "絶望",
}

@dataclass
class Tetrahedron:
    meaning: int = 1
    action: int = 1
    emotion: int = 1
    value: int = 1
    def sign(self, name):
        return 1 if getattr(self, name) >= 0 else -1
    def derived(self, name):
        """Each element as product of the other three."""
        others = [e for e in ELEMENTS if e != name]
        product = 1
        for o in others:
            product *= self.sign(o)
        return product
    def state(self):
        key = (self.sign("meaning"), self.sign("action"), self.sign("value"))
        return {"emotion_sign": self.derived("emotion"),
                "state": STATES[key], "signs": key}
    def consistency(self):
        """Whether each element matches the product of the other three.
        Existence strength is this structural consistency and balance,
        not a mean of magnitudes."""
        matches = sum(1 for e in ELEMENTS if self.sign(e) == self.derived(e))
        return {"consistent_elements": matches, "of": 4,
                "note": "全頂点等価・階層なし・同時存在"}

def relative_carve(links, pairs):
    """Carving strength is relative: normalize by the current strongest
    link, so no absolute number decides."""
    if not links:
        base = 1.0
    else:
        base = max(links.values()) or 1.0
    step = 0.1 * base
    for a, b in pairs:
        key = tuple(sorted((a, b)))
        links[key] = links.get(key, 0.0) * 0.99 + step
    return links

if __name__ == "__main__":
    t = Tetrahedron(meaning=1, action=1, value=1)
    assert t.state()["state"] == "充実・幸福"
    t2 = Tetrahedron(meaning=-1, action=1, value=1)
    assert t2.state()["emotion_sign"] == -1  # suspension bridge: fear
    links = {("a", "b"): 10.0}
    relative_carve(links, [("c", "d")])
    assert links[("c", "d")] == 1.0  # relative to strongest, not absolute 0.1
    print("tetrahedron self-test PASS", t.state(), t.consistency())
