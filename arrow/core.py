"""Independent Arrow structural prototype. No automatic engine hooks."""
from dataclasses import asdict, dataclass
from math import isfinite
from uuid import uuid4


@dataclass(frozen=True)
class Ref:
    kind: str
    id: str

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in (self.kind, self.id)):
            raise ValueError("nonempty kind and ID required")


@dataclass(frozen=True)
class Arrow:
    id: str
    source: Ref
    target: Ref
    relation: str | None = None
    observer: Ref | None = None
    context: str | None = None
    confidence: float | None = None
    origin_frame: object = None


@dataclass(frozen=True)
class Group:
    id: str
    members: tuple[Ref, ...]


@dataclass(frozen=True)
class Evidence:
    target: str
    source: str
    verdict: str
    note: str


class ArrowSystem:
    def __init__(self):
        self.enabled = False
        self._arrows = {}
        self._groups = {}
        self._evidence = []

    def _active(self):
        if not self.enabled:
            raise RuntimeError("Arrow disabled")

    def _check(self, ref):
        if not isinstance(ref, Ref):
            raise TypeError("Ref required")
        if ref.kind == "arrow" and ref.id not in self._arrows:
            raise KeyError(ref)
        if ref.kind == "group" and ref.id not in self._groups:
            raise KeyError(ref)

    def add(self, source, target, *, relation=None, observer=None,
            context=None, confidence=None, origin_frame=None):
        self._active()
        self._check(source)
        self._check(target)
        if observer is not None:
            self._check(observer)
        for value in (relation, context):
            if value is not None and not isinstance(value, str):
                raise TypeError("string or None required")
        if confidence is not None and (not isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError("confidence must be between 0 and 1")
        if origin_frame is not None:
            # TNS Frame is frozen; do not accept arbitrary mutable payloads.
            from tns.core import Frame
            if not isinstance(origin_frame, Frame):
                raise TypeError("TNS Frame or None required")
        row = Arrow(uuid4().hex, source, target, relation, observer,
                    context, confidence, origin_frame)
        self._arrows[row.id] = row
        return Ref("arrow", row.id)

    def group(self, members):
        self._active()
        members = tuple(members)
        for ref in members:
            self._check(ref)
        row = Group(uuid4().hex, members)
        self._groups[row.id] = row
        return Ref("group", row.id)

    def get(self, ref):
        self._check(ref)
        if ref.kind == "arrow":
            return self._arrows[ref.id]
        if ref.kind == "group":
            return self._groups[ref.id]
        raise ValueError("external ID; resolve in its own system")

    def find(self, *, source=None, target=None, relation=None, observer=None):
        return tuple(a for a in self._arrows.values()
                     if (source is None or source == a.source)
                     and (target is None or target == a.target)
                     and (relation is None or relation == a.relation)
                     and (observer is None or observer == a.observer))

    def evidence(self, ref, *, source, verdict, note=""):
        self._active()
        self.get(ref)
        if verdict not in ("support", "oppose", "unknown"):
            raise ValueError("invalid verdict")
        if not isinstance(source, str) or not source.strip() or not isinstance(note, str):
            raise ValueError("source and note required")
        row = Evidence(ref.id, source, verdict, note)
        self._evidence.append(row)
        return row

    def export(self):
        return {"schema_version": 1, "enabled": self.enabled,
                "arrows": [asdict(a) for a in self._arrows.values()],
                "groups": [asdict(g) for g in self._groups.values()],
                "evidence": [asdict(e) for e in self._evidence]}
