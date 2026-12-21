"""R17 output-side experiment: dialogue protocol + bounded Then inquiry.
Annotated synthetic inputs only; never writes training records or executes actions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections import deque

sys.dont_write_bytecode=True
SCHEMA="r17-output-baseline-v1"
MODES=("plain","direct","challenge")
ACTS=("statement","challenge","answer","correction","ack","stop","resume")
TARGETS=("claim","person","unknown","none")
HERE=Path(__file__).resolve().parent

def text(x,name):
    if not isinstance(x,str) or not x.strip() or len(x)>8192:
        raise ValueError("invalid "+name)
    return x

def obj(x,name):
    if not isinstance(x,dict):raise ValueError(name+" must be object")
    return x

def tri(x,name):
    if x is not None and type(x) is not bool:raise ValueError(name+" must be bool or null")
    return x

def choice(x,allowed,name):
    if x not in allowed:raise ValueError("invalid "+name)
    return x

def sha(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def load_engine(root):
    """Bind the exact existing graph implementation, not a replacement graph."""
    root=Path(root).resolve()
    refs=json.loads((HERE/"pre3-reference.sha256.json").read_text(encoding="utf-8"))
    for name,digest in refs.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("pre3 reference mismatch: "+name)
    sys.path.insert(0,str(root))
    import arrowgraph,chaosgate
    if any(Path(m.__file__).resolve().parent!=root for m in (arrowgraph,chaosgate)):
        raise ValueError("wrong engine module loaded")
    return arrowgraph.Graph,chaosgate.State

def dialogue(raw):
    """Protocol eligibility is distinct from aggression, belief, and argument skill."""
    raw=obj(raw,"dialogue")
    context=text(raw.get("context"),"context")
    people=raw.get("participants")
    if not isinstance(people,list) or len(people)!=2:
        raise ValueError("exactly two participants required in this experiment")
    people=[text(p,"participant") for p in people]
    if people[0]==people[1]:raise ValueError("participants must differ")
    protocol=obj(raw.get("protocol"),"protocol")
    modes=obj(protocol.get("modes"),"modes")
    counter=obj(protocol.get("can_counter"),"can_counter")
    exit_=obj(protocol.get("can_exit"),"can_exit")
    if any(set(m)!=set(people) for m in (modes,counter,exit_)):
        raise ValueError("protocol must specify each participant")
    for p in people:
        choice(modes[p],(*MODES,None),"mode")
        tri(counter[p],"can_counter");tri(exit_[p],"can_exit")
    shared=tri(protocol.get("shared_rule"),"shared_rule")
    harm=tri(protocol.get("harm_reported"),"harm_reported")
    text(protocol.get("source_ref"),"protocol.source_ref")
    mutual=(all(modes[p]=="challenge" and counter[p] is True and exit_[p] is True for p in people)
            and shared is True and harm is False)
    pending={}; answers={}; seen={}; closed=[]; stopped=False; personal=False
    warnings=[];last=None
    turns=raw.get("turns")
    if not isinstance(turns,list) or not turns:raise ValueError("turns must be nonempty list")
    for t in turns:
        t=obj(t,"turn")
        i=text(t.get("id"),"turn.id")
        if i in seen:raise ValueError("duplicate turn id")
        a=text(t.get("speaker"),"speaker"); b=text(t.get("addressee"),"addressee")
        if a not in people or b not in people or a==b:raise ValueError("participant mismatch")
        act=choice(t.get("act"),ACTS,"act")
        target=choice(t.get("target_kind"),TARGETS,"target_kind")
        tone=choice(t.get("tone"),("plain","harsh","unknown"),"tone")
        issue=t.get("issue")
        if issue is not None:text(issue,"issue")
        content=text(t.get("text"),"turn.text")
        text(t.get("source_ref"),"turn.source_ref")
        reply=t.get("reply_to")
        if reply is not None:
            text(reply,"reply_to")
            if reply not in seen:raise ValueError("unknown or forward reply")
        accepted=tri(t.get("accepted"),"accepted")
        if accepted is not None and act!="ack":raise ValueError("accepted only valid on ack")
        # Stop is sticky in this experimental segment. Resume needs NEW dialogue/consent.
        if stopped:
            warnings.append({"code":"AFTER_STOP","turn":i})
            seen[i]=t;last=t
            continue
        if target=="person":
            personal=True
            warnings.append({"code":"PERSON_TARGET_REVIEW","turn":i})
        if tone=="harsh" and not mutual:
            warnings.append({"code":"STYLE_NOT_MUTUALLY_ESTABLISHED","turn":i})
        if act=="stop":
            stopped=True
        elif act=="resume":
            warnings.append({"code":"RESUME_REQUIRES_NEW_PROTOCOL_SEGMENT","turn":i})
        elif act=="challenge":
            if issue is None:raise ValueError("challenge requires issue")
            pending[i]={"issue":issue,"requester":a,"responder":b}
        elif act in ("answer","correction"):
            if issue is None:raise ValueError("answer/correction requires issue")
            if reply in pending:
                req=pending[reply]
                if issue==req["issue"] and a==req["responder"] and b==req["requester"]:
                    # Person-directed answer is not counted as issue response.
                    if target=="claim":answers[i]=reply
                    else:warnings.append({"code":"ANSWER_NOT_CLAIM_TARGETED","turn":i})
                else:warnings.append({"code":"ANSWER_SCOPE_OR_DIRECTION_MISMATCH","turn":i})
            else:warnings.append({"code":"ANSWER_WITHOUT_PENDING_REQUEST","turn":i})
        elif act=="ack" and accepted is True:
            request=answers.get(reply)
            if request in pending:
                req=pending[request]
                if a==req["requester"] and b==req["responder"] and issue==req["issue"]:
                    closed.append({"request":request,"answer":reply,"ack":i,"issue":issue,
                                   "meaning":"requester confirmed request addressed, not truth proof"})
                    del pending[request]
                else:warnings.append({"code":"ACK_SCOPE_OR_DIRECTION_MISMATCH","turn":i})
            else:warnings.append({"code":"ACK_NOT_LINKED_TO_ANSWER","turn":i})
        seen[i]=t;last=t
    # Action candidates refer to the receiving party. Never create abusive text.
    if stopped:
        action="stop_and_respect_exit"
    elif harm is True:
        action="pause_and_address_reported_harm"
    elif personal or any(exit_[p] is False or counter[p] is False for p in people):
        action="switch_plain_and_protect_boundaries"
    elif not pending and closed:
        action="acknowledge_completion"
    elif pending:
        # Don't infer acceptance from factual answers; distinguish open from answered.
        answered={x for x in answers.values() if x in pending}
        action="address_open_issue" if set(pending)-answered else "await_or_request_confirmation"
    else:
        action="continue_plain_or_clarify"
    # Eligibility is not a mandate to mirror harsh tone. Output stays plain/direct.
    output="direct_claim_focused_candidate" if mutual and not personal and not stopped and action in (
        "address_open_issue","await_or_request_confirmation") else "plain_candidate"
    last_tone=last["tone"]
    return {"context":context,"communication_style_eligible":mutual,"output_style":output,
            "last_tone_annotation":last_tone,"action":action,"closed_requests":closed,
            "open_requests":pending,"warnings":warnings,"halted":stopped,
            "turn_trace":turns,"protocol":protocol,
            "truth_certified":False,"candidate_only":True,"state":"N","training_allowed":False,
            "personality_assessment":None}

def then_search(raw,Graph,State):
    """Cause and outcome search are independent. Finite, explicit candidate graph."""
    raw=obj(raw,"then")
    context=text(raw.get("context"),"then.context")
    purpose=text(raw.get("purpose"),"purpose")
    current=text(raw.get("current_state"),"current_state")
    target=text(raw.get("goal_state"),"goal_state")
    text(raw.get("source_ref"),"source_ref")
    states=raw.get("states")
    if not isinstance(states,list) or not states:raise ValueError("states list required")
    state_ids=[text(s,"state") for s in states]
    if len(set(state_ids))!=len(state_ids) or current not in state_ids or target not in state_ids:
        raise ValueError("invalid defined states")
    cause=obj(raw.get("cause",{}),"cause")
    # Evidence about cause may be known, contradicted, or unknown. Never used as an action permission.
    cause_state=choice(cause.get("state","N"),("T","F","B","N"),"cause.state")
    if cause_state!="N":
        text(cause.get("source_ref"),"cause.source_ref")
        text(cause.get("hypothesis"),"cause.hypothesis")
    current_kind=choice(raw.get("current_kind","unknown"),("observed","reported","hypothesis","unknown"),"current_kind")
    max_steps=raw.get("max_steps",4); budget=raw.get("max_expansions",64)
    if type(max_steps)is not int or not 1<=max_steps<=8 or type(budget)is not int or not 1<=budget<=1024:
        raise ValueError("bounds max_steps 1..8 / max_expansions 1..1024")
    actions=raw.get("actions")
    if not isinstance(actions,list):raise ValueError("actions must be list")
    graph=Graph()
    refs={s:graph.node(s) for s in state_ids}; by_ref={v:k for k,v in refs.items()}
    blocked=[]; uncertain=[]; mapped={}; ids=set()
    for row in actions:
        row=obj(row,"action")
        i=text(row.get("id"),"action.id")
        if i in ids:raise ValueError("duplicate action id")
        ids.add(i)
        a=text(row.get("source"),"action.source");b=text(row.get("target"),"action.target")
        if a not in refs or b not in refs:raise ValueError("action state outside Define")
        text(row.get("actor"),"action.actor");text(row.get("description"),"action.description")
        text(row.get("source_ref"),"action.source_ref")
        gate={k:tri(row.get(k),k) for k in ("authorized","feasible","risk_acceptable")}
        tri(row.get("reversible"),"reversible")
        # Only candidate routes with explicit affirmative constraints. No execution.
        if False in gate.values():
            blocked.append({"id":i,"reasons":[k for k,v in gate.items() if v is False]})
        elif None in gate.values():
            uncertain.append({"id":i,"missing":[k for k,v in gate.items() if v is None]})
        else:
            e=graph.observe(refs[a],refs[b],"then:action:"+i,State.N,row["source_ref"])
            mapped[e]=row
    plans=[];visited=0;truncated=False;depth_limited=False
    if current!=target:
        queue=deque([(refs[current],(refs[current],),())])
        while queue:
            node,seen,path=queue.popleft()
            if node==refs[target]:
                plans.append({"states":[by_ref[x] for x in seen],"actions":list(path),"candidate_only":True,"state":"N"})
                continue
            if len(path)>=max_steps:
                if any(e.target not in seen for e in graph.outgoing(node)):
                    depth_limited=True
                continue
            for e in graph.outgoing(node):
                if e.target in seen:continue
                if visited>=budget:
                    truncated=True;break
                visited+=1
                queue.append((e.target,(*seen,e.target),(*path,mapped[e.ref])))
            if truncated:break
    # Distinguish reported current equals goal from verified resolution.
    if current==target:
        status="reported_goal_match_candidate" if current_kind in ("observed","reported") else "confirm_current_state"
    elif plans:
        status="candidate_route_found"
    elif truncated or depth_limited:
        status="search_limit_reached"
    elif uncertain:
        status="hold_missing_action_conditions"
    else:
        status="no_route_in_defined_graph"
    # 'Then' prompts are questions, not forced outcomes.
    prompts=[
        {"operator":"だから","meaning":"what follows from the cause/observations",
         "candidate":"原因仮説と現在状態を区別して、何がまだ説明されていないか確認する。",
         "cause_state":cause_state},
        {"operator":"ならば","meaning":"search toward the preserved purpose",
         "candidate":"元の目的へ到達する別経路と担当・実行条件を確認する。","purpose":purpose},
        {"operator":"本当に","meaning":"check premises, scope, permissions and environment",
         "candidate":"前提、環境、権限、影響、未観測結果を再確認する。"}]
    return {"context":context,"purpose":purpose,"current_state":current,"goal_state":target,
            "current_kind":current_kind,"cause":cause,"status":status,"routes":plans,
            "blocked":blocked,"uncertain":uncertain,"examined":visited,"truncated":truncated,
            "depth_limited":depth_limited,"graph":graph.dump(),"then_prompts":prompts,
            "resolution_certified":False,"execution_performed":False,"candidate_only":True,
            "state":"N","training_allowed":False}

def run(doc,Graph,State):
    doc=obj(doc,"document")
    if doc.get("schema")!=SCHEMA or doc.get("origin")!="synthetic":
        raise ValueError("synthetic baseline required")
    rows=[];ids=set()
    for c in doc.get("cases",[]):
        i=text(c.get("id"),"case.id")
        if i in ids:raise ValueError("duplicate case ID")
        ids.add(i)
        if c.get("kind")=="dialogue":r=dialogue(c["payload"])
        elif c.get("kind")=="then":r=then_search(c["payload"],Graph,State)
        else:raise ValueError("unknown kind")
        rows.append({"id":i,"kind":c["kind"],"result":r})
    return {"schema":"r17-output-report-v1","origin":"synthetic","input_sha256":sha(doc),
            "learned_events":0,"training_allowed":False,"cases":rows}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine",required=True,type=Path);ap.add_argument("cases",type=Path)
    ap.add_argument("--expected",type=Path)
    a=ap.parse_args()
    try:
        Graph,State=load_engine(a.engine)
        r=run(json.loads(a.cases.read_text(encoding="utf-8")),Graph,State)
        failed=False
        if a.expected:
            gold=json.loads(a.expected.read_text(encoding="utf-8"))
            if gold.get("schema")!="r17-output-expectations-v1":raise ValueError("wrong expectation schema")
            labels=gold["labels"]
            if set(labels)!={c["id"] for c in r["cases"]}:raise ValueError("case IDs mismatch")
            details=[]
            for c in r["cases"]:
                v=c["result"]
                actual=({"action":v["action"],"style":v["output_style"],"closed":len(v["closed_requests"])}
                        if c["kind"]=="dialogue" else {"status":v["status"],"routes":len(v["routes"])})
                details.append({"id":c["id"],"actual":actual,"expected":labels[c["id"]],"match":actual==labels[c["id"]]})
            r["evaluation"]={"matches":sum(x["match"] for x in details),"total":len(details),"details":details}
            failed=any(not x["match"] for x in details)
        print(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False));return int(failed)
    except (ValueError,TypeError,KeyError,OSError) as e:
        print("error:",e,file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
