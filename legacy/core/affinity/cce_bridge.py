"""Separate process: maintain the original CCE repair module namespace."""
import json, sys
from pathlib import Path
from contextlib import redirect_stdout
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "core/cce"))
with redirect_stdout(sys.stderr):
    from mate import Mate
    data = json.load(sys.stdin)
    m = Mate(Path(data["state"]), data["context"], data["view"])
    report = m.capture(data["text"].encode("utf-8"), data["source"])
    active = report["active_cce"]
print(json.dumps({"document":report["document"], "active_cce":active, "issues":report["issues"],
                  "meaning_status":report["meaning_status"]}, ensure_ascii=False))
