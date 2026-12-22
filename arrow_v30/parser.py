"""Explicit arrow notation only. Ordinary language is left unresolved."""
from dataclasses import dataclass
from arrow.core import Ref
from .core import Graph, uid


class Unresolved(ValueError):
    pass


def parse(text):
    """Tree representation; parentheses and direction preserved, no guesses."""
    def expression(raw):
        raw = raw.strip()
        if not raw:
            raise Unresolved("empty expression")
        depth = 0
        arrows = []
        i = 0
        while i < len(raw):
            c = raw[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth < 0:
                    raise Unresolved("unbalanced parentheses")
            elif depth == 0 and (c == "→" or raw.startswith("->", i)):
                n = 1 if c == "→" else 2
                arrows.append((i,n))
                i += n-1
            i += 1
        if depth:
            raise Unresolved("unbalanced parentheses")
        if len(arrows) > 1:
            raise Unresolved("ambiguous chain; preserve grouping explicitly")
        if arrows:
            i,n = arrows[0]
            return ("arrow", expression(raw[:i]), expression(raw[i+n:]))
        if raw.startswith("(") and raw.endswith(")"):
            return expression(raw[1:-1])
        if any(c in raw for c in "()→") or "->" in raw:
            raise Unresolved("unresolved grouping")
        return ("atom",raw)
    ast = expression(text)
    if ast[0] != "arrow":
        raise Unresolved("not explicit arrow notation")
    return ast


@dataclass(frozen=True)
class Document:
    id: str
    raw: str
    root: Ref | None
    unresolved: str | None


def observe(graph: Graph, text: str, *, origin_frame=None, metadata=None):
    if not isinstance(text, str):
        raise TypeError("text required")
    doc = uid()
    from dataclasses import asdict
    if origin_frame is not None:
        from tns.core import Frame
        if not isinstance(origin_frame, Frame):
            raise TypeError("TNS Frame or None required")
    origin = None if origin_frame is None else asdict(origin_frame)
    try:
        ast = parse(text)
    except (Unresolved, RecursionError) as e:
        graph.event("unresolved-input", metadata={"document": doc, "raw": text,
                    "reason": str(e), "origin": origin, "details": metadata})
        return Document(doc, text, None, str(e))
    def build(node):
        if node[0] == "atom":
            # Same label is local to this notation document, never global identity.
            return Ref("expression-local", doc+":"+node[1])
        a,b = build(node[1]),build(node[2])
        return graph.add(a,b,metadata={"document": doc, "origin": origin})
    root = build(ast)
    graph.event("explicit-notation", references=(root,), metadata={
        "document": doc, "raw": text, "origin": origin, "details": metadata})
    return Document(doc, text, root, None)
