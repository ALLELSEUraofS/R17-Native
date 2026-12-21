"""R17 experimental pre-learning incongruity probe; no latent-intent classification."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
from reference import heartful_core as hf

SCHEMA="r17-humor-baseline-v1"
SCOPE=("context","event","subject","metric","baseline")
INTENTS=("ordinary","play","error","attack","unknown")
FRAMES=("real","fiction","unknown")
KINDS=("declared","observed","reported","hypothesis","unknown")
states=("T+","T-","F+","F-")
BASE=Path(__file__).resolve().parent


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def obj(x,name):
    if not isinstance(x,dict):raise ValueError(name+" must be object")
    return x

def text(x,name):
    if not isinstance(x,str) or not x.strip() or len(x)>8192:
        raise ValueError("invalid "+name)
    return x

def tri(x,name):
    if x is not None and type(x) is not bool:raise ValueError(name+" must be bool or null")
    return x

def choice(x,allowed,name):
    if x not in allowed:raise ValueError("invalid "+name)
    return x

def endpoint(x,name):
    x=obj(x,name)
    out={k:text(x.get(k),name+"."+k) for k in (*SCOPE,"source_ref")}
    d=x.get("direction")
    if d is not None and (type(d) is not int or d not in (-1,0,1)):
        raise ValueError("direction must be -1, 0, 1 or null")
    out["direction"]=d
    out["kind"]=choice(x.get("kind","unknown"),KINDS,name+".kind")
    return out

def goal_result(goal,result):
    if goal is None or result is None:
        return {"relation":"unknown","incongruity":None,"reason":"missing_goal_or_result"}
    a,b=endpoint(goal,"goal"),endpoint(result,"result")
    if a["kind"]!="declared" or b["kind"] not in ("observed","reported"):
        return {"relation":"unknown","incongruity":None,"reason":"not_comparable_evidence_roles"}
    if any(a[k]!=b[k] for k in SCOPE):
        return {"relation":"unknown","incongruity":None,"reason":"scope_metric_or_baseline_mismatch"}
    x,y=a["direction"],b["direction"]
    if x is None or y is None:
        return {"relation":"unknown","incongruity":None,"reason":"missing_direction"}
    if x==y:
        return {"relation":"aligned","incongruity":False,"reason":"same_direction"}
    if x==-y:
        return {"relation":"opposite","incongruity":True,"reason":"goal_result_direction_opposition"}
    if y==0:
        return {"relation":"stagnation","incongruity":True,"reason":"goal_not_achieved"}
    return {"relation":"deviation","incongruity":True,"reason":"change_despite_preservation_goal"}

def interpretation(raw):
    if raw is None:
        return {"incongruity":None,"resolution":None}
    raw=obj(raw,"interpretation")
    initial=choice(raw.get("literal","unknown"),("consistent","inconsistent","unknown"),"literal")
    text(raw.get("source_ref"),"interpretation.source_ref")
    alt=raw.get("alternative")
    resolved=None
    if alt is not None:
        alt=obj(alt,"alternative")
        text(alt.get("meaning"),"alternative.meaning")
        text(alt.get("source_ref"),"alternative.source_ref")
        resolved=tri(alt.get("resolves"),"alternative.resolves")
    return {"incongruity":None if initial=="unknown" else initial=="inconsistent",
            "resolution":resolved if initial=="inconsistent" else None,
            "alternative":alt}

def heartful_lookup(raw):
    """Use ORIGINAL lookup as-is, only on independently supplied Heartful states."""
    if raw is None:return None
    raw=obj(raw,"heartful")
    a=choice(raw.get("before"),(*states,None),"heartful.before")
    b=choice(raw.get("after"),(*states,None),"heartful.after")
    text(raw.get("source_ref"),"heartful.source_ref")
    priority=raw.get("maev_priority",[])
    if not isinstance(priority,list) or any(k not in ("M","A","E","V") for k in priority) or len(set(priority))!=len(priority):
        raise ValueError("invalid MAEV priority")
    # T/F and +/− are Heartful's own semantics, not derived from the new probe.
    return {"before":a,"after":b,"io_gate":hf.IO_GATES.get(a+"|"+b) if a and b else None,
            "edge_candidates":hf.edge_candidates(a,b),"maev_priority":priority,
            "mapping":"explicit_heartful_annotation_only","source_ref":raw["source_ref"]}

def evaluate(case):
    case=obj(case,"case")
    i=text(case.get("id"),"id")
    raw=text(case.get("text"),"text")
    context=obj(case.get("social",{}),"social")
    intent=choice(context.get("intent","unknown"),INTENTS,"intent")
    frame=choice(context.get("frame","unknown"),FRAMES,"frame")
    harm=tri(context.get("actual_harm"),"actual_harm")
    play=tri(context.get("play_accepted"),"play_accepted")
    depicted=tri(context.get("depicted_harm"),"depicted_harm")
    knowledge_required=tri(context.get("knowledge_required"),"knowledge_required")
    knowledge_available=tri(context.get("knowledge_available"),"knowledge_available")
    if any(x is not None for x in (harm,play,depicted,knowledge_required,knowledge_available)) or intent!="unknown" or frame!="unknown":
        text(context.get("source_ref"),"social.source_ref")
    g=goal_result(case.get("goal"),case.get("result"))
    v=interpretation(case.get("interpretation"))
    # Signals stay separate. Explicit literal consistency does not erase goal failure.
    sigs=[g["incongruity"],v["incongruity"]]
    combined=True if True in sigs else False if False in sigs and all(x in (False,None) for x in sigs) else None
    # If an explicitly supplied probe is incomplete, no overall absence conclusion.
    if combined is False and ((case.get("goal") is not None or case.get("result") is not None) and g["incongruity"] is None
                               or case.get("interpretation") is not None and v["incongruity"] is None):
        combined=None
    if harm is True or intent=="attack":
        candidate="harm_or_risk_candidate"
    elif combined is None:
        candidate="hold"
    elif combined is False:
        # "normal" refers ONLY to the specified structural test, not whole interaction.
        candidate="normal_structure_candidate" if intent=="ordinary" and harm is False else "hold"
    elif intent=="error" and frame=="real" and harm is False:
        candidate="error_candidate"
    elif (intent=="play" and play is True and harm is False and frame!="unknown"
          and (knowledge_required is False or knowledge_required is True and knowledge_available is True)):
        candidate="humor_resolution_candidate" if v["resolution"] is True else "gag_candidate"
    else:
        candidate="hold"
    response=case.get("audience")
    amusement=None
    if response is not None:
        response=obj(response,"audience")
        text(response.get("actor"),"audience.actor")
        text(response.get("source_ref"),"audience.source_ref")
        amusement=tri(response.get("reported_amusement"),"reported_amusement")
    return {"id":i,"text":raw,"goal_annotation":case.get("goal"),"result_annotation":case.get("result"),
            "interpretation_annotation":case.get("interpretation"),"audience_annotation":response,
            "goal_result":g,"interpretation":v,
            "incongruity":combined,"social_annotation":context,
            "classification_candidate":candidate,
            "reported_amusement":amusement,"heartful":heartful_lookup(case.get("heartful")),
            "candidate_only":True,"state":"N","training_allowed":False,
            "humor_score":None,"generation_implemented":False}

def run(doc):
    doc=obj(doc,"document")
    if doc.get("schema")!=SCHEMA or doc.get("origin")!="synthetic":
        raise ValueError("baseline needs synthetic cases")
    if not isinstance(doc.get("cases"),list):raise ValueError("cases must be list")
    rows=[];ids=set()
    for c in doc["cases"]:
        r=evaluate(c)
        if r["id"] in ids:raise ValueError("duplicate case id")
        ids.add(r["id"]);rows.append(r)
    return {"schema":"r17-humor-report-v1","origin":"synthetic","input_sha256":digest(doc),
            "heartful_source_sha256":hashlib.sha256((BASE/"reference"/"heartful_core.py").read_bytes()).hexdigest(),
            "learned_event_count":0,"results":rows,"training_allowed":False}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases",type=Path)
    ap.add_argument("--expected",type=Path)
    a=ap.parse_args()
    try:
        doc=json.loads(a.cases.read_text(encoding="utf-8"))
        report=run(doc)
        failed=False
        if a.expected:
            expected=json.loads(a.expected.read_text(encoding="utf-8"))
            if expected.get("schema")!="r17-humor-expectations-v1":raise ValueError("wrong expectation schema")
            labels=expected["labels"]
            if set(labels)!={x["id"] for x in report["results"]}:raise ValueError("expectation IDs mismatch")
            rows=[]
            for r in report["results"]:
                actual={"incongruity":r["incongruity"],"candidate":r["classification_candidate"],
                        "amusement":r["reported_amusement"]}
                eq=actual==labels[r["id"]]
                rows.append({"id":r["id"],"matches":eq,"expected":labels[r["id"]],"actual":actual})
            report["evaluation"]={"origin":"GPT-authored artificial expectation, not blinded",
                                  "matched":sum(x["matches"] for x in rows),"total":len(rows),"cases":rows}
            failed=any(not x["matches"] for x in rows)
        print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        return int(failed)
    except (TypeError,KeyError,ValueError,OSError) as e:
        print("error:",e,file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
