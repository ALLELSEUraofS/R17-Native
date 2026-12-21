"""R17 pre3: independently reviewed audit predicates; no automatic truth promotion."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from chaosgate import State
from reasoner import Engine, canonical, need
from semantic_audit import (FIELDS, compare, boundary_audit, concept_slide,
                            responsibility_gaps, frame, require_dict)

SCHEMA = "audit-review-dataset-v1"
REVIEW_SCHEMA = "audit-review-evidence-v1"
SPLITS = ("train", "validation", "test")
REL = "audit:reviewed_condition_present"
COMPARE = {
    "SCOPE_MISMATCH": (),
    "VIEWPOINT_CHANGE": (),
    "OBSERVER_ENTERED_SYSTEM": ("participants",),
    "STRUCTURE_CHANGED": FIELDS,
    "SAME_LABEL_DIFFERENT_STRUCTURE": (*FIELDS,"label"),
    "PURPOSE_CONSTRAINT_SWAP": ("purpose","constraint"),
    "DIRECTION_REVERSED": ("source","target"),
    "DIMENSION_OMITTED": ("dimensions",),
    "OBSERVATION_PROMOTION_REVIEW": ("kind",),
    "EVIDENCE_CHANGE_REVIEW": ("evidence_state",),
}
BOUNDARY = {
    "DEFENSE_WITHOUT_OTHER_RESPECT": ("self_defense","other_respect"),
    "RESPECT_WITHOUT_SELF_DEFENSE": ("self_defense","other_respect"),
    "INPUT_PORT_CLOSED": ("input_open",),
    "OUTPUT_PORT_CLOSED": ("output_open",),
    "SUPPORT_AUTONOMY_CONFLICT": ("support","decision_autonomy"),
    "SURFACE_CONTENT_PROFILE_DIFFERENCE": (),
}
PROBES = {"comparison":set(COMPARE), "boundary":set(BOUNDARY),
          "slide":{"DSG_SLIDE_PATTERN"}, "coverage":{"UNASSIGNED_RESPONSIBILITY"}}


def sha(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def normalize_text(s):
    return "".join(unicodedata.normalize("NFKC",s).casefold().split())


def predict(case):
    """Probe-specific abstention policy above the UNCHANGED pre2 detector."""
    kind, probe, payload = case["kind"], case["probe"], case["payload"]
    if kind not in PROBES or probe not in PROBES[kind]:
        raise ValueError("probe not applicable to kind")
    adequate = True
    if kind == "comparison":
        if not isinstance(payload,list) or len(payload) != 2:
            raise ValueError("comparison payload must contain two frames")
        report = compare(*payload)
        a,b = report["left"],report["right"]
        adequate = all(a[k] is not None and b[k] is not None for k in COMPARE[probe])
        if probe == "OBSERVER_ENTERED_SYSTEM":
            adequate = adequate and (a["context"],a["event"]) == (b["context"],b["event"])
        elif probe not in ("SCOPE_MISMATCH","VIEWPOINT_CHANGE"):
            adequate = adequate and report["direct_comparison"]
    elif kind == "boundary":
        a=frame(payload)
        report=boundary_audit(a)
        adequate=all(a["axes"][k] is not None for k in BOUNDARY[probe])
        if probe=="SURFACE_CONTENT_PROFILE_DIFFERENCE":
            adequate=a["surface"] is not None and a["content"] is not None
    elif kind=="slide":
        report=concept_slide(payload)
    else:
        report=responsibility_gaps(payload)
    flags = [x for x in report["findings"] if x["code"]==probe]
    return {"prediction":"present" if flags else "absent" if adequate else "unknown",
            "adequate":bool(adequate),"findings":flags,"candidate_only":True,
            "state":"N","training_allowed":False}


def leakage_keys(case):
    """Prevent declared family and exact normalized frame text/source leakage.
    Semantic paraphrases still need human grouping. IDs are not the only keys.
    """
    kind=case["kind"]; payload=case["payload"]
    keys={("family",case["family"]),("payload",sha([kind,payload]))}
    frames=payload if kind=="comparison" else [payload] if kind=="boundary" else []
    for raw in frames:
        a=frame(raw)
        keys.add(("text",sha(normalize_text(a["text"]))))
        keys.add(("source_ref",a["source_ref"]))
        keys.add(("event",sha([a["context"],a["event"]])))
    if kind=="slide":
        for v in payload["versions"]:
            keys.add(("source_ref",v["source_ref"]))
    # Also guard copied slide/coverage structures under different snapshot IDs.
    if kind=="slide":
        keys.add(("slide",sha([payload["subject"],[
            [v["label"],sorted(v["members"])] for v in payload["versions"]]])))
    elif kind=="coverage":
        keys.add(("coverage",sha([sorted(payload["universe"]),
                                  {k:sorted(v) for k,v in payload["regions"].items()}])))
    return keys


class Dataset:
    def __init__(self, doc):
        doc=json.loads(canonical(require_dict(doc,"dataset")))
        if doc.get("schema")!=SCHEMA:
            raise ValueError("wrong dataset schema")
        if doc.get("origin") not in ("synthetic","review_corpus"):
            raise ValueError("dataset origin required")
        self.origin=doc["origin"]
        self.digest=sha(doc)
        self.cases={}
        self.predictions={}
        splits={}
        seen_probes=set()
        if not isinstance(doc.get("cases"),list) or not doc["cases"]:
            raise ValueError("dataset needs cases")
        for c in doc["cases"]:
            c=require_dict(c,"case")
            if set(c)!={"id","family","split","kind","probe","payload"}:
                raise ValueError("case fields must be explicit; no embedded answer")
            i=need(c["id"],"case id",160)
            need(c["family"],"family",160)
            if i in self.cases or c["split"] not in SPLITS:
                raise ValueError("duplicate case id or bad split")
            signature=sha([c["kind"],c["probe"],c["payload"]])
            if signature in seen_probes:
                raise ValueError("duplicate probe/payload")
            seen_probes.add(signature)
            self.predictions[i]=predict(c)
            for key in leakage_keys(c):
                if key in splits and splits[key]!=c["split"]:
                    raise ValueError("cross-split leakage: "+key[0])
                splits[key]=c["split"]
            self.cases[i]=c


class Reviews:
    def __init__(self,dataset,doc):
        doc=json.loads(canonical(require_dict(doc,"reviews")))
        if doc.get("schema")!=REVIEW_SCHEMA or doc.get("dataset_sha256")!=dataset.digest:
            raise ValueError("reviews require exact dataset revision")
        self.dataset=dataset
        self.digest=sha(doc)
        self.rows=defaultdict(list)
        self.total=0
        seen={}
        if not isinstance(doc.get("reviews"),list):
            raise ValueError("reviews must be list")
        for r in doc["reviews"]:
            r=require_dict(r,"review")
            if set(r)!={"case_id","case_sha256","reviewer","origin","verdict","annotation_status","evidence"}:
                raise ValueError("invalid review fields")
            i=need(r["case_id"],"case_id",160)
            if i not in dataset.cases or r["case_sha256"]!=sha(dataset.cases[i]):
                raise ValueError("review requires exact case revision")
            who=need(r["reviewer"],"reviewer",160)
            need(r["evidence"],"independent evidence",8192)
            if r["verdict"] not in ("present","absent","unknown"):
                raise ValueError("review verdict required")
            if r["annotation_status"] not in ("valid","invalid","unknown"):
                raise ValueError("annotation status required")
            if r["origin"] not in ("human","synthetic_fixture"):
                raise ValueError("review origin required")
            if dataset.origin=="review_corpus" and r["origin"]!="human":
                raise ValueError("fixture evidence cannot review real corpus")
            key=(i,who)
            if key in seen:
                if canonical(seen[key]) != canonical(r):
                    raise ValueError("reviewer conflict; publish a new review revision, do not overwrite")
                continue
            seen[key]=r
            self.rows[i].append(r)
            self.total+=1

    def consensus(self,i):
        rows=self.rows[i]
        votes={r["verdict"] for r in rows}
        bits=(State.T if "present" in votes else State.N)|(State.F if "absent" in votes else State.N)
        state=State(bits).name
        # Unknown vote blocks admission even if T or F evidence is also present.
        usable=votes in ({"present"},{"absent"})
        annotations={r["annotation_status"] for r in rows}
        return {"review_state":state,"unanimous":usable,"review_count":len(rows),
                "unknown_vote":"unknown" in votes,
                "annotation_validated":annotations=={"valid"},
                "annotation_statuses":sorted(annotations),
                "reference_label":next(iter(votes)) if usable else "unknown",
                "review_digests":sorted(sha(r) for r in rows)}

    def status(self):
        counts=Counter()
        results=[]
        for i,c in self.dataset.cases.items():
            v=self.consensus(i)
            p=self.dataset.predictions[i]
            # Neither detector agreement nor disagreement decides evidence admission.
            eligible=c["split"]=="train" and v["unanimous"] and v["annotation_validated"] and p["adequate"]
            counts[c["split"]+":"+v["review_state"]]+=1
            results.append({"case_id":i,"split":c["split"],"probe":c["probe"],
                            "prediction":p["prediction"],"adequate":p["adequate"],
                            **v,"training_eligible":eligible})
        return {"dataset_sha256":self.dataset.digest,"origin":self.dataset.origin,
                "unique_reviews":self.total,"counts":dict(sorted(counts.items())),
                "training_eligible":sum(x["training_eligible"] for x in results),"cases":results}

    def evaluate(self,split):
        if split not in ("validation","test"):
            raise ValueError("evaluation only for held-out splits")
        matrix=Counter(); details=[]
        for row in self.status()["cases"]:
            if row["split"]!=split:continue
            actual=row["reference_label"]; predicted=row["prediction"]
            # Unknown reference and detector abstention remain separate dimensions.
            matrix[(actual,predicted)]+=1
            details.append(row)
        if not details:
            raise ValueError("empty held-out split")
        labels=("present","absent","unknown")
        known=sum(matrix[(a,p)] for a in labels[:2] for p in labels)
        decided=sum(matrix[(a,p)] for a in labels[:2] for p in labels[:2])
        tp=matrix[("present","present")];tn=matrix[("absent","absent")]
        fp=matrix[("absent","present")];fn=matrix[("present","absent")]
        return {"split":split,"origin":self.dataset.origin,"cases":len(details),
                "matrix":{a:{p:matrix[(a,p)] for p in labels} for a in labels},
                "TP":tp,"TN":tn,"FP":fp,"FN":fn,"known_reference":known,
                "abstained_known":known-decided,"unknown_reference":len(details)-known,
                "decided_coverage":decided/known if known else None,
                "accuracy_decided_only":(tp+tn)/decided if decided else None,
                "accuracy_including_known_abstentions":(tp+tn)/known if known else None,
                "invalid_or_unverified_annotations":sum(not x["annotation_validated"] for x in details),
                "details":details,"training_allowed":False}

    def engine(self,allow_synthetic=False):
        """Explicit, fresh projection. No mutation of CCE, no selected rule training."""
        if self.dataset.origin=="synthetic" and not allow_synthetic:
            raise ValueError("fixture projection needs --allow-synthetic")
        status=self.status()
        scope="audit-review:"+self.dataset.origin+":"+self.dataset.digest
        events=[]
        for row in status["cases"]:
            if not row["training_eligible"]:continue
            i=row["case_id"]; c=self.dataset.cases[i]
            # T/F expresses only the audited predicate about this annotated case.
            # Evidence links to independent reviews, not detector-generated findings.
            proof=sha(sorted(row["review_digests"]))
            events.append(dict(id="audit-reviewed:"+sha([self.dataset.digest,i,proof]),
                               scope=scope,split="train",op="assert",source="case:"+sha(c),
                               target=c["probe"],relation=REL,state=row["review_state"],
                               reviewer="independent-review-consensus",
                               evidence="review-set-sha256:"+proof))
        return Engine(events)


def new_snapshot(path,engine):
    """Never clobber an existing DB, even on repeated invocation or races."""
    path=Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("destination exists; use a new snapshot path")
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(canonical(engine.export())+"\n")
            f.flush();os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.link(temp,path)  # fails if destination already exists
    finally:
        temp.unlink(missing_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True);ap.add_argument("--reviews")
    sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("status")
    tp=sub.add_parser("review-template");tp.add_argument("--split",choices=SPLITS,required=True)
    ev=sub.add_parser("evaluate");ev.add_argument("--split",choices=SPLITS[1:],required=True)
    pr=sub.add_parser("project");pr.add_argument("--db",required=True,type=Path)
    pr.add_argument("--allow-synthetic",action="store_true")
    a=ap.parse_args()
    try:
        data=Dataset(read(a.dataset))
        if a.command=="review-template":
            result={"schema":REVIEW_SCHEMA,"dataset_sha256":data.digest,"reviews":[
                {"case_id":i,"case_sha256":sha(c),"reviewer":None,"origin":None,
                 "verdict":None,"annotation_status":None,"evidence":None}
                for i,c in data.cases.items() if c["split"]==a.split]}
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0
        if not a.reviews:
            raise ValueError("--reviews is required")
        rev=Reviews(data,read(a.reviews))
        if a.command=="status":
            result=rev.status()
        elif a.command=="evaluate":
            result=rev.evaluate(a.split)
        else:
            engine=rev.engine(a.allow_synthetic)
            new_snapshot(a.db,engine)
            result={"snapshot":str(a.db),"scope":"audit-only",
                    "origin":data.origin,"engine":engine.status(),
                    "new_rules":0,"review_source_sha256":rev.digest}
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        return 0
    except (ValueError,TypeError,KeyError,OSError) as e:
        print("error:",e,file=sys.stderr);return 2


if __name__=="__main__":
    raise SystemExit(main())
