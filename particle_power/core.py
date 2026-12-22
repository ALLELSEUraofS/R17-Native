"""Independent PCS prototype; retains language/arrow observations, not grammar rules."""
from dataclasses import asdict, dataclass
from math import isfinite
from uuid import uuid4
from arrow.core import ArrowSystem, Ref


@dataclass(frozen=True)
class Observation:
    id: str
    language: str
    text: str
    span: tuple[int, int] | None
    arrow: Ref | None
    source: Ref | None
    target: Ref | None
    function: str | None
    context: str | None
    confidence: float | None
    provenance: str

    @property
    def surface(self):
        return None if self.span is None else self.text[slice(*self.span)]


@dataclass(frozen=True)
class Evidence:
    observation: str
    source: str
    verdict: str
    note: str


class ParticlePower:
    def __init__(self, arrows: ArrowSystem | None = None):
        self.enabled = False
        self.arrows = arrows
        self._rows = {}
        self._evidence = []

    def _active(self):
        if not self.enabled:
            raise RuntimeError("PCS disabled")

    def observe(self, *, language, text, provenance, span=None, arrow=None,
                source=None, target=None, function=None, context=None, confidence=None):
        self._active()
        if not isinstance(text, str):
            raise TypeError("text required")
        for label in (language, provenance):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("language and provenance required")
        for label in (function, context):
            if label is not None and not isinstance(label, str):
                raise TypeError("string or None required")
        if span is not None:
            span = tuple(span)
            if len(span) != 2 or not all(type(i) is int for i in span) or not 0 <= span[0] <= span[1] <= len(text):
                raise ValueError("invalid Unicode span")
        if arrow is not None:
            if not isinstance(arrow, Ref) or arrow.kind != "arrow":
                raise ValueError("arrow reference required")
            if self.arrows is not None:
                self.arrows.get(arrow)
        for ref in (source, target):
            if ref is not None and not isinstance(ref, Ref):
                raise TypeError("Ref or None required")
        if confidence is not None and (not isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError("confidence must be between 0 and 1")
        row = Observation(uuid4().hex, language, text, span, arrow, source,
                          target, function, context, confidence, provenance)
        self._rows[row.id] = row
        return row

    def get(self, id):
        return self._rows[id]

    def candidates(self, *, language=None, arrow=None, surface=None, text=None, function=None):
        return tuple(row for row in self._rows.values()
                     if (language is None or row.language == language)
                     and (arrow is None or row.arrow == arrow)
                     and (surface is None or row.surface == surface)
                     and (text is None or row.text == text)
                     and (function is None or row.function == function))

    def evidence(self, id, *, source, verdict, note=""):
        self._active()
        self.get(id)
        if verdict not in ("support", "oppose", "unknown"):
            raise ValueError("invalid verdict")
        if not isinstance(source, str) or not source.strip() or not isinstance(note, str):
            raise ValueError("source and note required")
        event = Evidence(id, source, verdict, note)
        self._evidence.append(event)
        return event

    def export(self):
        return {"schema_version": 1, "enabled": self.enabled,
                "observations": [dict(asdict(r), surface=r.surface) for r in self._rows.values()],
                "evidence": [asdict(e) for e in self._evidence]}
