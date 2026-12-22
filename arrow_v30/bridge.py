"""Native V30 observation sidecar, opt-in. Legacy hints are NOT V30 relations."""
import json
from dataclasses import asdict
from pathlib import Path
from . import VERSION
from .core import Graph, pack
from .parser import observe


def capture(text, *, origin_frame=None, metadata=None):
    graph = Graph()
    graph.enabled = True
    document = observe(graph, text, origin_frame=origin_frame, metadata=metadata)
    return {"version": VERSION, "document": asdict(document), "graph": graph.export()}


def append(path, packet):
    # Explicit state path, append-only JSONL, no edits to previous models/records.
    data = pack(packet)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(data+"\n")
