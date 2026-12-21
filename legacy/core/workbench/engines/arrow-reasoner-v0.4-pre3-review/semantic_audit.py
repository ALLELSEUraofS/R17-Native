"""R17 pre2: read-only, annotation-driven semantic audit; NOT a truth/intent classifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from arrowgraph import Graph
from chaosgate import State
from cce import CCE
from learner import profile
from reasoner import canonical, need

SCHEMA = "semantic-audit-v1"
# Independent of ChaosGate evidence, Ladder ratings and DSG's named states.
FIELDS = ("source", "target", "anchor", "operation", "purpose",
          "constraint", "speech_role")
AXES = ("self_defense", "other_respect", "input_open", "output_open",
        "support", "decision_autonomy")
KINDS = ("observed", "reported", "inferred", "hypothesis", "unknown")


def checked_text(x, key):
    return need(x, key, 8192)


def require_dict(x, key):
    if not isinstance(x, dict):
        raise ValueError(key + " must be an object")
    return x


def id_set(x, key):
    if not isinstance(x, list):
        raise ValueError(key + " must be a list")
    result = {checked_text(v, key) for v in x}
    if len(result) != len(x):
        raise ValueError("duplicate " + key)
    return result


def id_list(x, key):
    id_set(x, key)
    return list(x)


def optional(x, key):
    return None if x is None else checked_text(x, key)


def frame(raw):
    raw = require_dict(raw, "frame")
    result = {k: checked_text(raw.get(k), k) for k in
              ("id", "context", "event", "observer", "perspective", "text", "source_ref")}
    result["kind"] = raw.get("kind")
    if result["kind"] not in KINDS:
        raise ValueError("invalid observation kind")
    for k in FIELDS:
        result[k] = optional(raw.get(k), k)
    for k in ("dimensions", "participants"):
        result[k] = None if raw.get(k) is None else sorted(id_set(raw[k], k))
    evidence = raw.get("evidence_state", "N")
    if evidence not in ("T", "F", "B", "N"):
        raise ValueError("invalid evidence state")
    result["evidence_state"] = evidence
    if evidence != "N":
        result["review_ref"] = checked_text(raw.get("review_ref"), "review_ref")
    result["label"] = optional(raw.get("label"), "label")
    # Optional classification from existing learner, never inferred from a keyword.
    for k in ("surface", "content"):
        result[k] = raw.get(k)
        if result[k] not in (None, "支配", "共感"):
            raise ValueError("invalid " + k)
    axes = require_dict(raw.get("axes", {}), "axes")
    if set(axes) - set(AXES):
        raise ValueError("unknown axis")
    for k in AXES:
        if axes.get(k) is not None and type(axes[k]) is not bool:
            raise ValueError(k + " must be bool or null")
    result["axes"] = {k: axes.get(k) for k in AXES}
    return result


REVIEW_NOTES = {
    "SCOPE_MISMATCH": "同一場面・同一定義版か確認。文脈を併合しない。",
    "VIEWPOINT_CHANGE": "観測原点を保持し、変換根拠を確認する。",
    "OBSERVER_ENTERED_SYSTEM": "外部観測者が当事者になった可能性。観測系を更新する。",
    "STRUCTURE_CHANGED": "変更されたスロットを原文・観測記録と照合する。",
    "SAME_LABEL_DIFFERENT_STRUCTURE": "同じ表記でも同義と認定しない。語義・操作の根拠を確認する。",
    "PURPOSE_CONSTRAINT_SWAP": "目的と制約を別スロットとして再確認する。",
    "DIRECTION_REVERSED": "誰から誰への作用か、原文の主語・宛先を確認する。",
    "DIMENSION_OMITTED": "削除した軸が不要なのか、投影で失われたのか確認する。",
    "OBSERVATION_PROMOTION_REVIEW": "報告・仮説・推論を観測事実に昇格させる根拠があるか。",
    "EVIDENCE_CHANGE_REVIEW": "真偽や根拠の版が変わった理由を独立に確認する。",
    "DEFENSE_WITHOUT_OTHER_RESPECT": "自己防御と他者の境界尊重を別々に確かめる。",
    "RESPECT_WITHOUT_SELF_DEFENSE": "本人の拒否・自己防御の余地を確かめる。",
    "INPUT_PORT_CLOSED": "訂正・再入力を受け付ける手段や、拒否の合理的理由を確認する。",
    "OUTPUT_PORT_CLOSED": "意思表示・相談や異議の出力経路が残っているか確認する。",
    "SUPPORT_AUTONOMY_CONFLICT": "支援と選択権の制限を分離し、根拠・同意・代替手段を確認する。",
    "SURFACE_CONTENT_PROFILE_DIFFERENCE": "形式と内容の分類を区別し、単一人物評価に還元しない。",
    "DSG_SLIDE_PATTERN": "拡張・収容・縮小の順序と定義版を確認する。悪意は判定しない。",
    "UNASSIGNED_RESPONSIBILITY": "未割当領域を明示し、担当・専門性・調査の候補を検討する。",
}


def finding(code, **detail):
    # N = unreviewed audit proposition, not "false".
    return dict(code=code, state=State.N.name, candidate_only=True,
                review_note=REVIEW_NOTES[code], **detail)


def compare(left, right):
    """Compare supplied annotations, not the person's hidden motives."""
    a, b = frame(left), frame(right)
    if a["id"] == b["id"]:
        raise ValueError("comparison requires distinct frame IDs")
    findings, unknown = [], []
    def add(code, **kw):
        findings.append(finding(code, **kw))
    same_event = (a["context"], a["event"]) == (b["context"], b["event"])
    same_view = (a["observer"], a["perspective"]) == (b["observer"], b["perspective"])
    if not same_event:
        add("SCOPE_MISMATCH", before=[a["context"], a["event"]],
            after=[b["context"], b["event"]])
    if not same_view:
        add("VIEWPOINT_CHANGE", before=[a["observer"], a["perspective"]],
            after=[b["observer"], b["perspective"]])
    if same_event and a["participants"] is not None and b["participants"] is not None:
        entered = set(b["participants"])-set(a["participants"])
        if b["observer"] in entered:
            add("OBSERVER_ENTERED_SYSTEM", observer=b["observer"])
    if same_event and same_view:
        changes = {}
        for k in FIELDS:
            if a[k] is None or b[k] is None:
                unknown.append(k)
            elif a[k] != b[k]:
                changes[k] = [a[k], b[k]]
        if changes:
            add("STRUCTURE_CHANGED", fields=changes)
            if a["label"] is not None and a["label"] == b["label"]:
                add("SAME_LABEL_DIFFERENT_STRUCTURE", label=a["label"],
                    fields=sorted(changes))
        if ("purpose" in changes and "constraint" in changes and
                a["purpose"] == b["constraint"] and a["constraint"] == b["purpose"]):
            add("PURPOSE_CONSTRAINT_SWAP")
        if (a["source"] is not None and a["target"] is not None and
                a["source"] != a["target"] and a["source"] == b["target"]
                and a["target"] == b["source"]):
            add("DIRECTION_REVERSED")
        if a["dimensions"] is None or b["dimensions"] is None:
            unknown.append("dimensions")
        else:
            lost = sorted(set(a["dimensions"])-set(b["dimensions"]))
            if lost:
                add("DIMENSION_OMITTED", dimensions=lost)
        if a["kind"] in ("inferred", "hypothesis", "reported", "unknown") and b["kind"] == "observed":
            add("OBSERVATION_PROMOTION_REVIEW", before=a["kind"], after=b["kind"])
        if a["evidence_state"] != b["evidence_state"]:
            add("EVIDENCE_CHANGE_REVIEW", before=a["evidence_state"], after=b["evidence_state"])
    else:
        unknown.append("cross_scope_or_view_equivalence")
    return {"left": a, "right": b, "findings": findings,
            "unknown": sorted(unknown), "direct_comparison": same_event and same_view,
            "verified_equivalence": False, "training_allowed": False}


def boundary_audit(raw):
    a = frame(raw)
    x = a["axes"]
    out = []
    if x["self_defense"] is True and x["other_respect"] is False:
        out.append(finding("DEFENSE_WITHOUT_OTHER_RESPECT"))
    if x["self_defense"] is False and x["other_respect"] is True:
        out.append(finding("RESPECT_WITHOUT_SELF_DEFENSE"))
    if x["input_open"] is False:
        out.append(finding("INPUT_PORT_CLOSED"))
    if x["output_open"] is False:
        out.append(finding("OUTPUT_PORT_CLOSED"))
    if x["support"] is True and x["decision_autonomy"] is False:
        out.append(finding("SUPPORT_AUTONOMY_CONFLICT"))
    # Reuse the existing two-axis profile. It is not a personality diagnosis.
    p = profile(a["surface"], a["content"])
    if p in ("疑似支配", "疑似共感"):
        out.append(finding("SURFACE_CONTENT_PROFILE_DIFFERENCE", profile=p))
    return {"frame_id": a["id"], "axes": x, "profile": p,
            "unknown_axes": [k for k in AXES if x[k] is None],
            "findings": out, "training_allowed": False}


def concept_slide(raw):
    """DSG Ver15: same label, strict expansion, new subject, strict contraction.
    Finite explicitly annotated members only; no intent or legitimacy verdict.
    """
    raw = require_dict(raw, "slide")
    rows = raw.get("versions")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("slide requires exactly 3 chronological snapshots")
    context = checked_text(raw.get("context"), "context")
    subject = checked_text(raw.get("subject"), "subject")
    snapshots = []
    for row in rows:
        row = require_dict(row, "snapshot")
        snapshots.append((checked_text(row.get("id"), "version id"),
                          checked_text(row.get("label"), "label"),
                          id_set(row.get("members"), "members"),
                          checked_text(row.get("source_ref"), "source_ref")))
    if len({r[0] for r in snapshots}) != 3:
        raise ValueError("duplicate version id")
    a, b, c = snapshots
    same = a[1] == b[1] == c[1]
    expanded, contracted = a[2] < b[2], c[2] < b[2]
    captured = subject not in a[2] and subject in b[2] and subject in c[2]
    changed = a[2] != c[2]
    pattern = same and expanded and contracted and captured and changed
    return {"context": context, "subject": subject,
            "versions": [{"id": i, "label": label, "members": sorted(m), "source_ref": src}
                         for i, label, m, src in snapshots],
            "expanded": expanded, "contracted": contracted, "new_subject_retained": captured,
            "definition_members_changed": changed, "same_label": same,
            "findings": [finding("DSG_SLIDE_PATTERN", added=sorted(c[2]-a[2]),
                                removed=sorted(a[2]-c[2]))] if pattern else [],
            "training_allowed": False}


def responsibility_gaps(raw):
    """Finite responsibility coverage, not a judgement of workers."""
    raw = require_dict(raw, "coverage")
    universe = id_set(raw.get("universe"), "universe")
    regions = require_dict(raw.get("regions"), "regions")
    coverage = {checked_text(k, "region"): id_set(v, "assigned members")
                for k, v in regions.items()}
    if any(v - universe for v in coverage.values()):
        raise ValueError("region contains members outside defined universe")
    covered = set().union(*coverage.values())
    gaps = sorted(universe - covered)
    overlaps = {k: sorted(n for n, v in coverage.items() if k in v)
                for k in sorted(universe)}
    overlaps = {k: v for k, v in overlaps.items() if len(v) > 1}
    return {"universe": sorted(universe), "covered": sorted(covered),
            "unassigned": gaps, "overlaps": overlaps,
            "findings": [finding("UNASSIGNED_RESPONSIBILITY", members=gaps)] if gaps else [],
            "training_allowed": False}


def observer_graph(raw):
    """Use original ArrowGraph's typed edge endpoints. No CCE schema change."""
    raw = require_dict(raw, "observer graph")
    context = checked_text(raw.get("context"), "context")
    g = Graph()
    refs = {("node", i): g.node(i) for i in id_list(raw.get("nodes"), "nodes")}
    ids, records = set(), []
    for edge in raw.get("edges", []):
        edge = require_dict(edge, "edge")
        i = checked_text(edge.get("id"), "edge id")
        if i in ids:
            raise ValueError("duplicate edge ID")
        ids.add(i)
        def ref(key):
            x = edge.get(key)
            if not isinstance(x, list) or len(x) != 2 or tuple(x) not in refs:
                raise ValueError("unknown or forward endpoint: " + key)
            return refs[tuple(x)]
        a, b = ref("source"), ref("target")
        r = checked_text(edge.get("relation"), "relation")
        observer = checked_text(edge.get("observer"), "observer")
        if ("node", observer) not in refs:
            raise ValueError("observer missing")
        perspective = checked_text(edge.get("perspective"), "perspective")
        source_ref = checked_text(edge.get("source_ref"), "source_ref")
        relation = "audit:"+canonical([context, observer, perspective, r])
        if (a, relation, b) in g.index:
            raise ValueError("duplicate scoped arrow")
        refs[("edge", i)] = g.observe(a, b, relation, State.N, source_ref)
        records.append({"id": i, "graph_ref": refs[("edge", i)].key,
                        "observer": observer, "perspective": perspective,
                        "source": edge["source"], "target": edge["target"],
                        "relation": r, "source_ref": source_ref})
    return {"context": context, "records": records, "graph": g.dump(),
            "training_allowed": False}


def cce_audit(doc):
    """Read-only inspection of already supported scoped CCE edges and evidence."""
    c = CCE(doc)
    engine = c.engine()
    edges = [e for i, node in c.nodes.items() for p in node["perspectives"]
             for e in c.view(i, p, engine)["edges"]]
    by_label = {}
    for i, node in c.nodes.items():
        by_label.setdefault(node["name"], []).append(i)
    same_labels = {k: sorted(v) for k, v in by_label.items() if len(v) > 1}
    return {"context": c.context, "edges": edges, "same_label_distinct_ids": same_labels,
            "reviewed_event_count": len(engine.events),
            "notice": "original evidence states retained; no new training events",
            "training_allowed": False}


def audit(doc):
    doc = require_dict(doc, "document")
    if doc.get("schema") != SCHEMA:
        raise ValueError("expected " + SCHEMA)
    frames = {}
    for raw in doc.get("frames", []):
        f = frame(raw)
        if f["id"] in frames:
            raise ValueError("duplicate frame ID")
        frames[f["id"]] = f
    comparisons = []
    for pair in doc.get("comparisons", []):
        if not isinstance(pair, list) or len(pair) != 2 or any(i not in frames for i in pair):
            raise ValueError("comparison needs two known frame IDs")
        comparisons.append(compare(*(frames[i] for i in pair)))
    return {"schema": "semantic-audit-report-v1",
            "input_sha256": hashlib.sha256(canonical(doc).encode()).hexdigest(),
            "comparisons": comparisons,
            "boundaries": [boundary_audit(a) for a in frames.values()],
            "slides": [concept_slide(x) for x in doc.get("slides", [])],
            "coverage": [responsibility_gaps(x) for x in doc.get("coverage", [])],
            "observer_graphs": [observer_graph(x) for x in doc.get("observer_graphs", [])],
            "training_allowed": False}


def classify_candidate(model, text, mode="whole"):
    """Existing trained n-gram classifier only: no new rules, no frame filling."""
    checked_text(text, "text")
    result = model.classify(text, mode)
    return {"schema": "semantic-audit-classifier-candidate-v1", "raw_text": text,
            "classification": result, "state": State.N.name,
            "candidate_only": True, "training_allowed": False,
            "notice": "既存分類器による候補のみ。意図・行為・観測・境界を自動確定しない。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cce", action="store_true", help="inspect cce-v1 without DB writes")
    mode.add_argument("--model", type=Path, help="optional existing exported learner model; input file is plain text")
    parser.add_argument("--mode", choices=("whole", "slots"), default="whole")
    args = parser.parse_args()
    try:
        raw = args.file.read_text(encoding="utf-8")
        if args.model:
            from trainer import imported_model
            report = classify_candidate(imported_model(args.model), raw, args.mode)
        else:
            doc = json.loads(raw)
            report = cce_audit(doc) if args.cce else audit(doc)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as e:
        print("error:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
