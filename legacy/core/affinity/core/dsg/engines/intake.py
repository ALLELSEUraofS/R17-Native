#!/usr/bin/env python3
"""R17 lossless raw input and uncommitted surface hypotheses. No answer labels."""
from __future__ import annotations
import argparse, hashlib, json, re, sys, unicodedata, zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

SCHEMA="r17-raw-intake-v1.1"
MAX_BYTES=1024*1024
DELIMS={"「":"」","『":"』","（":"）","(":")","【":"】","［":"］","[":"]","〈":"〉","《":"》","〔":"〕","{":"}","“":"”","‘":"’"}
QUOTES={"「","『","“","‘",'"'}
CLOSERS=set(DELIMS.values())
# Literal glyph classes; no affect or intent inferred from punctuation.
SIGNALS={"!":(1,0),"！":(1,0),"?":(0,1),"？":(0,1),"‼":(2,0),"⁉":(1,1),"⁈":(1,1),"⁇":(0,2),"‽":(1,1)}
ENDS=set("。｡")|set(SIGNALS)
SEPARATORS=set("、，,；;：:\n\r")
# Grammar marker possibilities only. These literal strings may instead be parts
# of words or endings. No topic-specific vocabulary or semantic classifiers.
MARKERS={
 "が":["subject","contrast"],"は":["topic","contrast"],"を":["object","path"],
 "に":["destination","time","recipient","location"],"へ":["direction"],
 "から":["origin","cause"],"まで":["limit"],"より":["comparison","origin"],
 "で":["location","means","cause"],"と":["quotation","association"],
 "の":["modification","nominalization"],"も":["addition","emphasis"],
 "なら":["condition","topic"],"もし":["conditional_cue"],"では":["topic","condition","location"],
 "なく":["possible_negation_form"],"ない":["possible_negation_form"],
 "ません":["possible_negation_form"],"ず":["possible_negation_form"],
 "か":["question","alternative"],"けど":["contrast"],"ので":["cause"],
 "ため":["purpose","cause"],"ために":["purpose","cause"]
}
# Original CCE concepts: particles, direction, perspectives. No mappings to
# truth, intent, personality, diagnosis, humor, or approval.
CONTRACTS={
 "logic":["concept identities","relation types","evidence or applicable rules"],
 "audit":["comparable semantic frames","observer and scope","operation or role"],
 "review":["independently reviewed annotations"],"heartful":["independently supplied Heartful states"],
 "humor":["semantic comparison","context or intent evidence"],
 "dialogue":["participant identities","turn action annotations","interaction conditions"],
 "then":["purpose","current state","candidate actions and conditions"]
}
def hashbytes(x):return hashlib.sha256(x).hexdigest()
def jsonbytes(x):return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")
def script(ch):
    n=ord(ch)
    if ch.isspace():return "space"
    if ch=="\ufeff":return "bom"
    if 0x3040<=n<=0x309f:return "hiragana"
    if 0x30a0<=n<=0x30ff or 0x31f0<=n<=0x31ff or 0xff66<=n<=0xff9f:return "katakana"
    if 0x3400<=n<=0x9fff or 0x20000<=n<=0x2fa1f or ch in "々〆":return "han"
    category=unicodedata.category(ch)
    if category.startswith("N"):return "number"
    if category.startswith("P"):return "punctuation"
    if category.startswith("M"):return "combining"
    if category.startswith("L"):return "letter"
    return "other"
def parse(raw,source_ref):
    if not isinstance(raw,bytes) or len(raw)>MAX_BYTES:raise ValueError("input must be bytes <= 1 MiB; split larger documents explicitly")
    if not isinstance(source_ref,str) or not source_ref.strip():raise ValueError("source reference required")
    # utf-8 (not utf-8-sig): preserve BOM exactly. Invalid UTF-8 rejected, not replaced.
    s=raw.decode("utf-8")
    offsets=[0]
    for ch in s:offsets.append(offsets[-1]+len(ch.encode("utf-8")))
    digest=hashbytes(raw)
    def span(a,b):return dict(start=a,end=b,byte_start=offsets[a],byte_end=offsets[b])
    units=[];scopes=[];stack=[];issues=[]
    start=0
    def emit(a,b,kind):
        if b>a:units.append(dict(id=f"u{len(units)}",kind=kind,span=span(a,b),text=s[a:b],scopes=list(stack)))
    # Lexical partitions are lossless; scope delimiters are their own units.
    for i,ch in enumerate(s):
        if ch=='"':
            # Backslash escape in quoted input. An odd preceding run escapes.
            j=i-1
            while j>=0 and s[j]=="\\":j-=1
            if (i-1-j)%2:continue
        closing=bool(stack and (ch==scopes[stack[-1]]["expected_close"]))
        opening=ch in DELIMS or ch=='"'
        if closing:
            emit(start,i,"content");emit(i,i+1,"scope_close")
            q=scopes[stack.pop()];q.update(close=span(i,i+1),content=span(q["open"]["end"],i),closed=True)
            start=i+1
        elif opening:
            emit(start,i,"content")
            qid=len(scopes)
            scopes.append(dict(id=qid,kind="quote" if ch in QUOTES else "bracket",parent=stack[-1] if stack else None,
                               open=span(i,i+1),expected_close=DELIMS.get(ch,ch),close=None,content=None,closed=False,
                               speaker=None,turn_role=None))
            emit(i,i+1,"scope_open");stack.append(qid);start=i+1
        elif ch in CLOSERS:
            emit(start,i,"content");emit(i,i+1,"unmatched_close")
            issues.append(dict(code="unmatched_close",span=span(i,i+1)));start=i+1
        elif ch in ENDS or ch in SEPARATORS:
            # Period is only a signal when followed by whitespace/end;
            # decimal and URL dots remain in content.
            emit(start,i,"content");emit(i,i+1,"delimiter");start=i+1
        elif ch=="." and (i+1==len(s) or s[i+1].isspace()):
            emit(start,i,"content");emit(i,i+1,"delimiter");start=i+1
    emit(start,len(s),"content")
    for qid in stack:
        q=scopes[qid];q["content"]=span(q["open"]["end"],len(s))
        issues.append(dict(code="unclosed_scope",scope=qid,span=q["open"]))
    # Retain contiguous expressive punctuation, its exact glyph order and
    # physical adjacency. Never infer anger, humor, question intent or tone.
    signals=[];i=0
    closed_by_start={q["close"]["start"]:q for q in scopes if q["close"] is not None}
    while i<len(units):
        u=units[i]
        if u["kind"]!="delimiter" or u["text"] not in SIGNALS:i+=1;continue
        j=i+1
        while j<len(units) and units[j]["kind"]=="delimiter" and units[j]["text"] in SIGNALS and units[j]["scopes"]==u["scopes"]:j+=1
        seq=units[i:j];lit="".join(x["text"] for x in seq)
        sig=dict(id=f"s{len(signals)}",span=span(u["span"]["start"],seq[-1]["span"]["end"]),literal=lit,
                 units=[x["id"] for x in seq],scopes=list(u["scopes"]),glyph_count=len(lit),
                 exclamation_components=sum(SIGNALS[c][0] for c in lit),question_components=sum(SIGNALS[c][1] for c in lit),
                 previous_content=None,adjacent_closed_scope=None,anchor_status="unresolved",
                 semantic_force=None,emotion=None,speaker=None,state="N")
        # Whitespace on the same line is permitted between content and signal.
        prev=i-1
        while prev>=0 and units[prev]["kind"]=="content" and not units[prev]["text"].strip():prev-=1
        if prev>=0:
            before=units[prev]
            if before["kind"]=="content" and before["text"].strip() and before["scopes"]==u["scopes"]:
                sig["previous_content"]=before["id"];sig["anchor_status"]="same_scope_adjacency"
            elif before["kind"]=="scope_close":
                closed=closed_by_start.get(before["span"]["start"])
                if closed is not None:
                    sig["adjacent_closed_scope"]=closed["id"];sig["anchor_status"]="outside_closed_scope_candidate"
        signals.append(sig);i=j
    pieces=[];markers=[];frames=[];lex=defaultdict(list);labels=[];max_per_unit=256
    for u in units:
        a,b=u["span"]["start"],u["span"]["end"]
        k=a
        # Script runs, explicitly NOT word boundaries.
        while k<b:
            kind=script(s[k]);j=k+1
            while j<b and script(s[j])==kind:j+=1
            pid=f"p{len(pieces)}";piece=dict(id=pid,unit=u["id"],script=kind,span=span(k,j),text=s[k:j])
            pieces.append(piece)
            if kind in ("han","katakana","hiragana","letter","number"):lex[(kind,s[k:j])].append(pid)
            k=j
        if u["kind"]!="content":continue
        # Search for every occurrence, keeping overlap. Never select a parse.
        n=0
        spans=[]
        for i in range(a,b):
            for token,roles in MARKERS.items():
                if i+len(token)<=b and s.startswith(token,i):
                    if n>=max_per_unit:
                        if n==max_per_unit:issues.append(dict(code="marker_budget_exceeded",unit=u["id"],limit=max_per_unit))
                        n+=1;continue
                    n+=1
                    h=dict(id=f"m{len(markers)}",unit=u["id"],span=span(i,i+len(token)),literal=token,
                           role_options=roles+["part_of_word_or_ending","unresolved"],
                           left_context=span(max(a,i-24),i),right_context=span(i+len(token),min(b,i+len(token)+24)),
                           state="N",selected_role=None,semantic_relation=None)
                    markers.append(h);spans.append(h["id"])
        u["marker_ids"]=spans
        # Build alternate clause partition hypotheses, not a parser's conclusion.
        # Use generic case/topic markers only; preserve inner-word alternatives.
        slot_markers={"が","は","を","に","へ","から","まで","で","と","も","より"}
        usable=[m for m in markers[-len(spans):] if m["literal"] in slot_markers] if spans else []
        usable.sort(key=lambda m:(m["span"]["start"],-len(m["literal"])))
        if len(usable)>12:issues.append(dict(code="clause_marker_budget_exceeded",unit=u["id"],limit=12))
        usable=usable[:12]
        u["clause_candidate_ids"]=[]
        # Explicitly include no split; that option is unresolved and not ranked.
        def trimmed(x,y):
            while x<y and s[x].isspace():x+=1
            while y>x and s[y-1].isspace():y-=1
            return (x,y)
        limit=32;budget_noted=False
        for nslots in (1,2,3):
            for selection in combinations(usable,nslots):
                left=a;parts=[];valid=True
                for m in selection:
                    x,y=m["span"]["start"],m["span"]["end"]
                    lo,hi=trimmed(left,x)
                    if lo>=hi or x<left:valid=False;break
                    parts.append(dict(span=span(lo,hi),text=s[lo:hi],marker_id=m["id"],
                                      role_options=m["role_options"],selected_role=None))
                    left=y
                lo,hi=trimmed(left,b)
                if not valid or lo>=hi:continue
                if len(u["clause_candidate_ids"])>=limit:
                    if not budget_noted:
                        issues.append(dict(code="clause_candidate_budget_exceeded",unit=u["id"],limit=limit));budget_noted=True
                    continue
                f=dict(id=f"f{len(frames)}",unit=u["id"],parts=parts,
                       tail=dict(span=span(lo,hi),text=s[lo:hi],role_options=["predicate_candidate","other_text"],selected_role=None),
                       state="N",selected=False,proposition=None)
                frames.append(f);u["clause_candidate_ids"].append(f["id"])
        u["unsegmented_alternative"]=True
        u["meaning"]=dict(grammatical_subject=None,semantic_subject=None,speaker=None,observer=None,
                          perspective=None,context=None,predicate=None,polarity=None,modality=None,
                          proposition=None,state="N",candidate_only=True)
    # Bracketed short prefix is a possible explicit semantic-subject declaration.
    # It is NEVER silently converted into a truth tag, even when text says 事実.
    for q in scopes:
        if not q["closed"] or q["kind"]!="bracket":continue
        a,b=q["open"]["start"],q["content"]["end"]
        v=s[q["content"]["start"]:b]
        prev=a-1
        while prev>=0 and s[prev] in " \t\ufeff":prev-=1
        if 0<len(v)<=40 and not any(c in v for c in "\n\r。！？") and (prev<0 or s[prev] in "\n\r「『"):
            labels.append(dict(scope=q["id"],literal=v,span=q["content"],interpretations=["explicit_role_label","ordinary_bracketed_text","unresolved"],selected=None,state="N"))
    # Repeated exact script runs for dictionary acquisition; count is NOT evidence.
    vocab=[dict(script=k,text=v,count=len(ids),piece_ids=ids,state="N",type="script_run_not_word") for (k,v),ids in sorted(lex.items(),key=lambda x:(-len(x[1]),x[0]))]
    report=dict(schema=SCHEMA,source=dict(ref=source_ref,sha256=digest,byte_count=len(raw),character_count=len(s),encoding="utf-8"),
          units=units,scopes=scopes,pieces=pieces,surface_signals=signals,marker_hypotheses=markers,clause_hypotheses=frames,label_hypotheses=labels,
          lexical_inventory=vocab,issues=issues,stage_gate={k:dict(status="blocked_missing_semantics",requires=v) for k,v in CONTRACTS.items()},
          state="N",semantic_claims=[],training_allowed=False)
    # Partition assertions check exact characters and bytes including whitespace.
    assert "".join(u["text"] for u in units)==s
    assert "".join(p["text"] for p in pieces)==s
    return report
def summary(r):
    return dict(source_sha256=r["source"]["sha256"],bytes=r["source"]["byte_count"],characters=r["source"]["character_count"],
      units=len(r["units"]),script_runs=len(r["pieces"]),quotes=sum(q["kind"]=="quote" for q in r["scopes"]),
      scopes=len(r["scopes"]),surface_signal_groups=len(r["surface_signals"]),marker_hypotheses=len(r["marker_hypotheses"]),clause_hypotheses=len(r["clause_hypotheses"]),label_hypotheses=len(r["label_hypotheses"]),
      distinct_script_runs=len(r["lexical_inventory"]),issues=Counter(x["code"] for x in r["issues"]),
      semantic_claims=len(r["semantic_claims"]),stage_gate={k:v["status"] for k,v in r["stage_gate"].items()},training_allowed=False)
def attach_tokens(report,raw,doc):
    """Accept separately produced token spans, without trusting a parser's claims."""
    if doc.get("schema")!="r17-external-token-spans-v1" or doc.get("source_sha256")!=report["source"]["sha256"]:
        raise ValueError("token source hash/schema mismatch")
    name=doc.get("producer")
    if not isinstance(name,str) or not name.strip():raise ValueError("producer required")
    text=raw.decode("utf-8");out=[];end=0
    if not isinstance(doc.get("tokens"),list):raise ValueError("tokens required")
    for t in doc["tokens"]:
        a,b=t["start"],t["end"]
        if type(a)is not int or type(b)is not int or not end<=a<b<=len(text) or text[a:b]!=t.get("text"):
            raise ValueError("invalid or overlapping/unmatched token spans")
        if text[end:a].strip():raise ValueError("non-whitespace gap in external tokens")
        out.append(dict(start=a,end=b,text=t["text"],pos=t.get("pos"),lemma=t.get("lemma"),state="N"))
        end=b
    if text[end:].strip():raise ValueError("external tokens leave unparsed non-whitespace tail")
    report["external_tokens"]=dict(producer=name,tokens=out,semantic_claims=[],status="unverified_parser_output")
def read_raw(args):
    if args.file:
        with args.file.open("rb") as f:return f.read(MAX_BYTES+1),str(args.file)
    if args.zip:
        if not args.member:raise ValueError("--zip needs --member")
        with zipfile.ZipFile(args.zip) as z:
            if z.getinfo(args.member).file_size>MAX_BYTES:raise ValueError("archive member too large")
            return z.read(args.member),str(args.zip)+"!"+args.member
    return sys.stdin.buffer.read(MAX_BYTES+1),"stdin"
def write_run(out,raw,r):
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name,blob in (("raw.txt",raw),("intake.json",jsonbytes(r)),("summary.json",jsonbytes(summary(r)))):
        p=out/name
        with p.open("xb") as f:f.write(blob)
        p.chmod(0o600)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--file",type=Path);g.add_argument("--zip",type=Path);g.add_argument("--stdin",action="store_true")
    p.add_argument("--member");p.add_argument("--source-ref");p.add_argument("--external-tokens",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    try:
        raw,ref=read_raw(a);r=parse(raw,a.source_ref or ref)
        if a.external_tokens:attach_tokens(r,raw,json.loads(a.external_tokens.read_text(encoding="utf-8")))
        write_run(a.out,raw,r);print(jsonbytes(summary(r)).decode(),end="");return 0
    except (ValueError,OSError,UnicodeError,KeyError,TypeError,zipfile.BadZipFile) as e:print("error:",e,file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
