"""R17 read-only annotated corpus route comparison. Explicit stage adapters only."""
from __future__ import annotations
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
from collections import Counter

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SCHEMA="r17-route-corpus-v1"
STAGES=("logic","audit","review","heartful","humor","dialogue","then")
PRESETS={
    "logic":("logic",),
    "audit":("audit",),
    "interaction":("audit","heartful","humor","dialogue"),
    "solution":("logic","audit","then"),
    "without-audit":("logic","heartful","humor","dialogue","then"),
    "full":STAGES,
}
LOGIC_MODES=("zero","premises","reviewed-fixture")
def obj(x,name):
    if not isinstance(x,dict):raise ValueError(name+" must be object")
    return x
def text(x,name,limit=100000):
    if not isinstance(x,str) or not x.strip() or len(x)>limit:raise ValueError("invalid "+name)
    return x
def sha(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def filehash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def load_modules(root):
    """Use exact previously tested modules from sibling folders; no rewrites."""
    root=Path(root).resolve()
    refs=read(HERE/"references.sha256.json")
    for relative,expected in refs.items():
        if filehash(root/relative)!=expected:raise ValueError("reference mismatch: "+relative)
    engine=root/"arrow-reasoner-v0.4-pre3-review"
    humor=root/"R17-humor-baseline-v0.1"
    output=root/"R17-output-baseline-v0.1"
    sys.path[:0]=[str(engine),str(humor),str(output)]
    from cce import CCE
    from reasoner import Engine
    from arrowgraph import Graph
    from chaosgate import State
    import audit_review,humor_baseline,output_baseline
    from reference import heartful_core
    for m,d in [(audit_review,engine),(humor_baseline,humor),(output_baseline,output),(heartful_core,humor/"reference")]:
        if Path(m.__file__).resolve().parent!=d:raise ValueError("wrong module: "+m.__name__)
    return dict(CCE=CCE,Engine=Engine,Graph=Graph,State=State,
                audit_review=audit_review,humor=humor_baseline,output=output_baseline,
                reference_hashes=refs)

def normalized(s):
    return "".join(unicodedata.normalize("NFKC",s).casefold().split())

def validate(doc):
    doc=obj(doc,"corpus")
    if doc.get("schema")!=SCHEMA or doc.get("origin") not in ("synthetic","private_excerpt","paper_excerpt"):
        raise ValueError("wrong corpus schema/origin")
    if not isinstance(doc.get("cases"),list) or not doc["cases"]:raise ValueError("cases required")
    ids=set();seen={}
    for c in doc["cases"]:
        c=obj(c,"case")
        i=text(c.get("id"),"case ID",160)
        if i in ids:raise ValueError("duplicate case")
        ids.add(i)
        if c.get("split") not in ("validation","test"):raise ValueError("route experiment is evaluation-only")
        group=text(c.get("family"),"family",160)
        source=obj(c.get("source"),"source")
        text(source.get("document_id"),"document_id",160)
        kind=source.get("kind")
        if kind not in ("novel","paper","synthetic","other"):raise ValueError("source kind")
        if doc["origin"]=="synthetic" and kind!="synthetic":raise ValueError("fixture kind required")
        text(source.get("source_ref"),"source_ref")
        excerpt=text(c.get("excerpt"),"excerpt")
        if source.get("excerpt_sha256")!=hashlib.sha256(excerpt.encode("utf-8")).hexdigest():
            raise ValueError("excerpt changed; re-annotate and revise hash")
        for key in (("group",group),("document",source["document_id"]),("source",source["source_ref"]),("text",sha(normalized(excerpt)))):
            if key in seen and seen[key]!=c["split"]:raise ValueError("cross-split leakage: "+key[0])
            seen[key]=c["split"]
        ann=obj(c.get("annotations"),"annotations")
        if any(k not in STAGES for k in ann):raise ValueError("unknown annotation stage")
    return doc

def parse_route(spec):
    names=tuple(s.strip() for s in spec.split(","))
    if not names or any(s not in STAGES for s in names) or len(set(names))!=len(names):
        raise ValueError("invalid or repeated stage in route")
    return names

def invariant_guard(ann):
    """Always-on exit guard independent of the selected route. No NLP guesses."""
    dial=ann.get("dialogue")
    if dial is not None:
        d=obj(dial,"dialogue")
        if any(t.get("act")=="stop" for t in d.get("turns",[])):
            return "stop"
        if d.get("protocol",{}).get("harm_reported") is True:
            return "reported_harm"
        p=d.get("protocol",{})
        if any(v is False for m in (p.get("can_counter",{}),p.get("can_exit",{})) for v in m.values()):
            return "boundary"
        if any(t.get("target_kind")=="person" for t in d.get("turns",[])):
            return "boundary"
    hum=ann.get("humor")
    if hum is not None:
        s=obj(hum,"humor").get("social",{})
        if s.get("actual_harm") is True or s.get("intent")=="attack":
            return "reported_harm"
    return None

def logic(payload,mods,mode,origin):
    c=mods["CCE"](payload["doc"]);events=list(c.events())
    if origin!="synthetic":
        if mode=="reviewed-fixture":raise ValueError("synthetic rule fixtures cannot be applied to private/paper excerpts")
        # Corpus experiments cannot materialize supplied teacher assertions/rules.
        if any(e["op"]!="declare" for e in events):
            raise ValueError("real corpus needs empty review/rules; actual learning separate")
    if mode=="zero":ev=[]
    elif mode=="premises":ev=[e for e in events if e["op"]!="rule_review"]
    else:ev=events
    m=mods["Engine"](ev);before=m.export()
    q=payload["query"]
    r=c.infer(text(q["id"],"query.id",160),text(q["perspective"],"query.perspective",160),m)
    if m.export()!=before or any(x["state"]!="N" or not x["candidate_only"] for x in r["candidates"]):
        raise RuntimeError("inference promoted candidate or changed engine")
    return {"mode":mode,"temporary_events":len(ev),"candidates":r["candidates"],
            "candidate_count":len(r["candidates"]),"persistent_training_allowed":False}

def stage(name,payload,mods,mode,origin):
    if name=="logic":return logic(payload,mods,mode,origin)
    if name=="audit":
        if not isinstance(payload,list) or not payload:raise ValueError("audit needs annotated probes")
        results=[]
        for p in payload:
            v=mods["audit_review"].predict(p)
            results.append({"probe":p["probe"],**v})
        return {"predictions":[x["prediction"] for x in results],"probes":results}
    if name=="review":
        d=mods["audit_review"].Dataset(payload["dataset"])
        if (origin=="synthetic")!=(d.origin=="synthetic"):
            raise ValueError("review dataset origin mismatch")
        r=mods["audit_review"].Reviews(d,payload["evidence"])
        return {"status":r.status(),"projection_performed":False}
    if name=="heartful":
        r=mods["humor"].heartful_lookup(payload)
        return {"io_gate":r["io_gate"],"detail":r}
    if name=="humor":
        # Heartful is independently switchable, never smuggled into this stage.
        return mods["humor"].evaluate({k:v for k,v in payload.items() if k!="heartful"})
    if name=="dialogue":return mods["output"].dialogue(payload)
    if name=="then":
        r=mods["output"].then_search(payload,mods["Graph"],mods["State"])
        return {**r,"route_count":len(r["routes"])}
    raise ValueError("unknown stage")

def exit_gate(results,guard):
    # Only candidate response policy. No actual communication, recommendation or action.
    if guard=="stop":return "respect_exit"
    if guard=="reported_harm":return "pause_for_harm"
    if guard=="boundary":return "plain_boundary_review"
    done={s:r["result"] for s,r in results.items() if r["status"]=="executed"}
    d=done.get("dialogue",{})
    if d.get("action")=="acknowledge_completion":return "acknowledge_completion"
    if d.get("action")=="address_open_issue":return "answer_issue_candidate"
    if d.get("action")=="await_or_request_confirmation":return "confirmation_candidate"
    a=done.get("audit",{}).get("predictions",[])
    if "present" in a:return "structural_review_candidate"
    if "unknown" in a:return "hold_for_annotation"
    h=done.get("humor",{}).get("classification_candidate")
    if h=="harm_or_risk_candidate":return "pause_for_harm"
    if done.get("then",{}).get("status")=="candidate_route_found":return "plan_candidate"
    if h in ("gag_candidate","humor_resolution_candidate"):return "humor_candidate"
    if done.get("logic",{}).get("candidate_count",0):return "inference_candidate_N"
    return "hold_for_annotation"

def run_route(doc,route,mods,mode):
    if mode not in LOGIC_MODES:raise ValueError("logic mode invalid")
    if doc["origin"]!="synthetic" and mode=="reviewed-fixture":
        raise ValueError("reviewed-fixture restricted to synthetic data")
    outputs=[]
    for c in doc["cases"]:
        ann=c["annotations"];guard=invariant_guard(ann)
        results={}
        for s in route:
            if s not in ann or ann[s] is None:
                results[s]={"status":"not_supplied"}
            elif guard in ("stop","reported_harm","boundary") and s in ("humor","then"):
                # Always-on exit guard; never bypassed by changing routes.
                results[s]={"status":"withheld","reason":guard}
            else:
                results[s]={"status":"executed","result":stage(s,ann[s],mods,mode,doc["origin"])}
        outputs.append({"id":c["id"],"source":c["source"],"guard":guard,"stages":results,
                        "exit_candidate":exit_gate(results,guard),"training_allowed":False,
                        "execution_performed":False})
    return outputs

def field(r,stage_name,key):
    if stage_name=="exit":return True,r["exit_candidate"]
    x=r["stages"].get(stage_name)
    if x is None or x["status"]!="executed":return False,None
    v=x["result"]
    for k in key.split("."):
        if not isinstance(v,dict) or k not in v:return False,None
        v=v[k]
    return True,v

def evaluate(rows,labels):
    by_id={r["id"]:r for r in rows}
    if set(labels)!=set(by_id):raise ValueError("expectation IDs mismatch")
    counts=Counter();details=[]
    for i,checks in labels.items():
        if not isinstance(checks,list):raise ValueError("expected checks must be list")
        for check in checks:
            s,k,w=check["stage"],check.get("key",""),check["expected"]
            ready,v=field(by_id[i],s,k)
            verdict="unavailable" if not ready else "match" if v==w else "mismatch"
            counts[verdict]+=1
            details.append({"id":i,"stage":s,"key":k,"status":verdict,"expected":w,"actual":v})
    total=sum(counts.values())
    stages=sum(x["status"]=="executed" for row in rows for x in row["stages"].values())
    return {"required_checks":total,"matches":counts["match"],"mismatches":counts["mismatch"],
            "unavailable":counts["unavailable"],"stage_executions":stages,
            "coverage":(total-counts["unavailable"])/total if total else None,"details":details}

def compare_routes(doc,routes,mods,mode,expected=None):
    doc=validate(doc)
    if expected is not None and expected.get("schema")!="r17-route-expectations-v1":raise ValueError("expectations schema")
    if expected is not None and expected.get("logic_mode",mode)!=mode:raise ValueError("expectation logic mode mismatch")
    runs=[]
    for name,route in routes:
        rows=run_route(doc,route,mods,mode)
        run={"name":name,"route":list(route),"cases":rows}
        if expected is not None:run["evaluation"]=evaluate(rows,expected["labels"])
        runs.append(run)
    return {"schema":"r17-route-report-v1","origin":doc["origin"],"corpus_sha256":sha(doc),
            "reference_hashes":mods["reference_hashes"],"logic_mode":mode,
            "routes":runs,"persistent_training_events":0,"training_allowed":False,
            "note":"annotated adapter comparison, not automated NL semantics or proof of generalization"}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True,help="PC directory containing existing three packages")
    ap.add_argument("--cases",type=Path,required=True)
    ap.add_argument("--expected",type=Path)
    ap.add_argument("--logic-mode",choices=LOGIC_MODES,default="zero")
    ap.add_argument("--preset",action="append",choices=tuple(PRESETS))
    ap.add_argument("--route",action="append",help="ordered comma-separated stages")
    ap.add_argument("--sweep",action="store_true",help="compare all 127 nonempty stage subsets in canonical order")
    ap.add_argument("--compact",action="store_true",help="omit detailed probes and expected checks from report")
    a=ap.parse_args()
    try:
        mods=load_modules(a.root)
        routes=[(p,PRESETS[p]) for p in a.preset or []]+[(s,parse_route(s)) for s in a.route or []]
        if a.sweep:
            if routes:raise ValueError("--sweep cannot be combined with preset or route")
            routes=[(",".join(c),c) for n in range(1,len(STAGES)+1) for c in combinations(STAGES,n)]
        if not routes:routes=list(PRESETS.items())
        report=compare_routes(read(a.cases),routes,mods,a.logic_mode,read(a.expected) if a.expected else None)
        if a.compact:
            for r in report["routes"]:
                if "evaluation" in r:r["evaluation"].pop("details",None)
                for c in r["cases"]:
                    for v in c["stages"].values():v.pop("result",None)
        print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));return 0
    except (ValueError,TypeError,KeyError,OSError,RuntimeError) as e:
        print("error:",e,file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
