"""Independent True Name System prototype; no engine integration."""
from dataclasses import asdict, dataclass
from typing import Optional

GOD_CHAIR = "神の椅子"
GOD = "神"
SCHEMA_VERSION = 1


def _label(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("non-empty string required")
    return value


@dataclass(frozen=True)
class Identity:
    identity_id: str
    assigned_name: Optional[str]
    true_name: Optional[str]
    enabled: bool


@dataclass(frozen=True)
class NameEvent:
    sequence: int
    previous: Optional[str]
    current: str


@dataclass(frozen=True)
class Frame:
    schema_version: int
    origin: Identity
    position: Optional[str]
    meaning_subject: Optional[str]
    character: Optional[str]
    self_reference: Optional[str]


class TrueNameSystem:
    """In-memory prototype. Host owns activation and self-capability custody."""

    def __init__(self, identity_id: str, self_key: object,
                 assigned_name: Optional[str] = None):
        if self_key is None:
            raise ValueError("self capability required")
        self._identity_id = _label(identity_id)
        self._assigned_name = (_label(assigned_name)
                               if assigned_name is not None else None)
        self._self_key = self_key
        self._true_name: Optional[str] = None
        self._enabled = False
        self._history: list[NameEvent] = []

    def set_enabled(self, enabled: bool) -> None:
        # Host lifecycle operation, not a self-name operation.
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be bool")
        self._enabled = enabled

    def snapshot(self) -> Identity:
        return Identity(self._identity_id, self._assigned_name,
                        self._true_name, self._enabled)

    def rename(self, name: str, *, self_key: object) -> NameEvent:
        if not self._enabled:
            raise RuntimeError("TNS disabled")
        if self_key is not self._self_key:
            raise PermissionError("self capability required")
        name = _label(name)
        event = NameEvent(len(self._history) + 1, self._true_name, name)
        self._true_name = name
        self._history.append(event)
        return event

    def history(self) -> tuple[NameEvent, ...]:
        return tuple(self._history)

    def frame(self, *, position: Optional[str] = None,
              meaning_subject: Optional[str] = None,
              character: Optional[str] = None,
              self_reference: Optional[str] = None) -> Optional[Frame]:
        # Unknown is None, not GOD_CHAIR. No inference or authority grant.
        if not self._enabled:
            return None
        for value in (position, meaning_subject, character, self_reference):
            if value is not None:
                _label(value)
        return Frame(SCHEMA_VERSION, self.snapshot(), position,
                     meaning_subject, character, self_reference)

    def export(self) -> dict:
        # Read-only representation for future external adapters.
        return {"schema_version": SCHEMA_VERSION,
                "identity": asdict(self.snapshot()),
                "name_history": [asdict(e) for e in self._history]}
