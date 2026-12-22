"""V30: preserve relations, separate view, exploration and operation.
No automatic truth, authority or identity assignment.
"""
from dataclasses import asdict, dataclass
from uuid import uuid4
import json
from arrow.core import Ref


def uid():
    return uuid4().hex


def pack(value):
    # JSON is the explicit interchange domain. Reject nonfinite floats.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def refdata(ref):
    return asdict(ref) if ref is not None else None


@dataclass(frozen=True)
class Relation:
    id: str
    source: Ref
    target: Ref
    kind: str | None
    metadata_json: str

    def export(self):
        return {"id": self.id, "source": refdata(self.source),
                "target": refdata(self.target), "kind": self.kind,
                "metadata": json.loads(self.metadata_json)}


@dataclass(frozen=True)
class Group:
    id: str
    members: tuple[Ref, ...]
    metadata_json: str

    def export(self):
        return {"id": self.id, "members": [refdata(x) for x in self.members],
                "metadata": json.loads(self.metadata_json)}


@dataclass(frozen=True)
class View:
    id: str
    groups: tuple[Ref, ...]
    metadata_json: str

    def export(self):
        return {"id": self.id, "groups": [refdata(x) for x in self.groups],
                "metadata": json.loads(self.metadata_json)}


class Graph:
    """No inferred equality of labels. Arrow/group IDs may reference a whole batch."""
    def __init__(self):
        self._arrows = {}
        self._groups = {}
        self._views = {}
        self._events = []
        self.enabled = False

    def _active(self):
        if not self.enabled:
            raise RuntimeError("V30 disabled")

    def _check(self, ref, arrows=None, groups=None):
        if not isinstance(ref, Ref):
            raise TypeError("Ref required")
        if ref.kind == "arrow" and ref.id not in (self._arrows if arrows is None else arrows):
            raise KeyError(ref)
        if ref.kind == "group" and ref.id not in (self._groups if groups is None else groups):
            raise KeyError(ref)

    def add_batch(self, *, arrows=(), groups=()):
        """Commit explicit structural records atomically; supports cyclic references.
        Does not establish their truth or authorize external action.
        """
        self._active()
        aa = dict(self._arrows)
        gg = dict(self._groups)
        added = []
        for item in arrows:
            row = Relation(item["id"], item["source"], item["target"],
                           item.get("kind"), pack(item.get("metadata", {})))
            Ref("arrow", row.id)
            if row.id in aa:
                raise ValueError("duplicate arrow ID")
            if row.kind is not None and not isinstance(row.kind, str):
                raise TypeError("kind must be string or None")
            aa[row.id] = row
            added.append(Ref("arrow", row.id))
        for item in groups:
            row = Group(item["id"], tuple(item["members"]), pack(item.get("metadata", {})))
            Ref("group", row.id)
            if row.id in gg:
                raise ValueError("duplicate group ID")
            gg[row.id] = row
            added.append(Ref("group", row.id))
        for ref in added:
            row = aa[ref.id] if ref.kind == "arrow" else gg[ref.id]
            endpoints = (row.source, row.target) if isinstance(row, Relation) else row.members
            for endpoint in endpoints:
                self._check(endpoint, aa, gg)
        self._arrows, self._groups = aa, gg
        return tuple(added)

    def add(self, source, target, *, kind=None, metadata=None, id=None):
        return self.add_batch(arrows=[{"id": id or uid(), "source": source,
                                       "target": target, "kind": kind,
                                       "metadata": {} if metadata is None else metadata}])[0]

    def group(self, members, *, metadata=None, id=None):
        return self.add_batch(groups=[{"id": id or uid(), "members": members,
                                       "metadata": {} if metadata is None else metadata}])[0]

    def get(self, ref):
        self._check(ref)
        if ref.kind == "arrow":
            return self._arrows[ref.id]
        if ref.kind == "group":
            return self._groups[ref.id]
        raise ValueError("external reference: resolve outside Graph")

    def arrows(self, *, source=None, target=None, kind=None):
        return tuple(r for r in self._arrows.values()
                     if (source is None or r.source == source)
                     and (target is None or r.target == target)
                     and (kind is None or r.kind == kind))

    def view(self, groups, *, metadata=None):
        self._active()
        groups = tuple(groups)
        for group in groups:
            if group.kind != "group":
                raise ValueError("view group reference required")
            self._check(group)
        view = View(uid(), groups, pack({} if metadata is None else metadata))
        self._views[view.id] = view
        return view

    def classify(self, arrow, view):
        """Direct group memberships only; no implicit partition or recursion."""
        row = self.get(arrow)
        if not isinstance(row, Relation) or view.id not in self._views or self._views[view.id] != view:
            raise ValueError("relation and registered view required")
        source = tuple(g.id for g in view.groups if row.source in self.get(g).members)
        target = tuple(g.id for g in view.groups if row.target in self.get(g).members)
        return {"source_groups": source, "target_groups": target,
                "shared_groups": tuple(g for g in source if g in target)}

    def event(self, event_type, *, references=(), metadata=None):
        """Append observations/evaluations/operation proposals separately.
        An event is a report, not an automatic physical or logical operation.
        """
        self._active()
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event type required")
        refs = tuple(references)
        for ref in refs:
            self._check(ref)
        event = {"id": uid(), "type": event_type,
                 "references": [refdata(r) for r in refs],
                 "metadata": {} if metadata is None else metadata}
        frozen = pack(event)
        self._events.append(frozen)
        return json.loads(frozen)

    def path(self, references, *, conditions=None, metadata=None):
        """Explore existing relation sequence, preserving individual records.
        Endpoint match is NOT semantic entailment or composition authorization.
        """
        refs = tuple(references)
        rows = [self.get(x) for x in refs]
        if not refs or not all(isinstance(r, Relation) for r in rows):
            raise ValueError("nonempty arrow path required")
        adjacency = [a.target == b.source for a, b in zip(rows, rows[1:])]
        return self.event("composition-candidate", references=refs, metadata={
            "endpoint_matches": adjacency, "conditions": conditions,
            "details": metadata, "semantic_status": "unconfirmed"})

    def propose_bridge(self, source, target, *, proposal=None, conditions=None):
        """Exploration is permitted without an existing path, not auto-promoted."""
        return self.event("bridge-candidate", references=(source, target),
                          metadata={"proposal": proposal, "conditions": conditions,
                                    "semantic_status": "unconfirmed"})

    def export(self):
        return {"schema_version": 30, "enabled": self.enabled,
                "arrows": [r.export() for r in self._arrows.values()],
                "groups": [r.export() for r in self._groups.values()],
                "views": [r.export() for r in self._views.values()],
                "events": [json.loads(e) for e in self._events]}
