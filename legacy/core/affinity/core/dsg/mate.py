#!/usr/bin/env python3
"""DSG whole-building integration. Existing engines compose through a live packet."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, re, shlex, subprocess, sys, time, unicodedata, uuid
from collections import defaultdict, deque
from pathlib import Path
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "engines"))
from cognitive_vm import VM, Frame
from arrowgraph import Graph
from chaosgate import State, new_and
from ladder_core import convert
from reasoner import Engine, atomic
from meaning import Meaning, propose
from maev import MAEV
from heartful_core import HeartfulCore
import semantic_board as board
import board as legacy_board
from cce import CCE
from semantic_audit import compare
from output_baseline import then_search
from dialogue import Check, actspeak
import imi_core

ROUTE = ("I","space","MAEV","R","gate","TFS","alpha","subject","Then","O","C")
# These are operators, NOT input/answer examples. Other relations stay open.
DEFAULT_RULES = (("is_a","is_a","is_a"),("part_of","part_of","part_of"),
                 ("greater_than","greater_than","greater_than"),
                 ("less_than","less_than","less_than"))

def uid(): return uuid.uuid4().hex
def scope(context,perspective): return json.dumps([context,perspective],ensure_ascii=False)
def triple(a,r,b,origin="input",state="N"):
    return {"source":a.strip(),"relation":r.strip(),"target":b.strip(),
            "state":state,"origin":origin}
def jobject(s):
    try:return json.loads(s)
    except json.JSONDecodeError:
        a,b=s.find("{"),s.rfind("}")
        if a>=0 and b>a:return json.loads(s[a:b+1])
        raise
def uniq(rows, keys):
    result=[]; seen=set()
    for x in rows:
        k=tuple(x.get(i) for i in keys)
        if k not in seen:seen.add(k);result.append(x)
    return result

def native(text):
    """Small open syntax adapter; hypotheses, not a complete Japanese parser."""
    rows=[]
    # Explicit typed arrow notation is a native language of the reasoning core.
    for part in re.split(r"[。；;\n]+",text):
        p=part.strip()
        if not p:continue
        arrow=re.fullmatch(r"(.+?)\s*(?:--|-)\[([^\]]+)\](?:--?>|→)\s*(.+)",p)
        if arrow:rows.append(triple(*arrow.groups(),"explicit-arrow"));continue
        arrow=re.fullmatch(r"(.+?)\s*(?:→|->)\s*(.+)",p)
        if arrow:rows.append(triple(arrow[1],"connects",arrow[2],"explicit-arrow"));continue
        # Numeric relations are computed using Decimal; no example answers.
        for m in re.finditer(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(>=|<=|!=|==|>|<|=|≠|≥|≤)\s*([+-]?\d+(?:\.\d+)?)",unicodedata.normalize("NFKC",p)):
            a,op,b=m.groups(); x,y=Decimal(a),Decimal(b)
            rel,ok={">":("greater_than",x>y),"<":("less_than",x<y),"=":("equal",x==y),"==":("equal",x==y),"!=":("not_equal",x!=y),"≠":("not_equal",x!=y),">=":("at_least",x>=y),"≥":("at_least",x>=y),"<=":("at_most",x<=y),"≤":("at_most",x<=y)}[op]
            rows.append(triple(a,rel,b,"arithmetic","T" if ok else "F"))
        for m in re.finditer(r"([^、。！？!?\n]+?)\s+(is not|are not|is|are)\s+([^、。！？!?\n]+)",p, re.I):
            rows.append(triple(m[1],"not:is_a" if "not" in m[2].lower() else "is_a",m[3],"copula-hypothesis"))
        # Grammatical operators, not fixed answer pairs. Keep raw whole sentence too.
        for clause in re.split(r"[、,！？!?]",p):
            m=re.fullmatch(r"(.+?)(?:は|が)(.+?)(?:ではない|じゃない|である|です|だ)",clause.strip())
            if m:
                neg=clause.endswith(("ではない","じゃない"))
                rows.append(triple(m[1],"not:is_a" if neg else "is_a",m[2],"copula-hypothesis"))
                continue
            m=re.fullmatch(r"(.+?)(?:が|は)(.+?)(?:を|に|へ)(.+)",clause.strip())
            if m:rows.append(triple(m[1],m[3],m[2],"predicate-hypothesis"))
    return uniq(rows,("source","relation","target","state"))

def model_call(model,prompt):
    # Local translator only; no network/API or automatic teacher approval.
    r=subprocess.run(["ollama","run",model],input=prompt,text=True,capture_output=True,timeout=120)
    if r.returncode:raise RuntimeError(r.stderr[-500:])
    return r.stdout

class Mate:
    def __init__(self,path,context="local",perspective="observer",route=ROUTE,model=None,hops=4):
        self.path=Path(path); self.context=context; self.perspective=perspective
        self.route=tuple(route); self.model=model; self.hops=max(1,min(12,hops))
        self.data=json.loads(self.path.read_text()) if self.path.exists() else {"schema":"r17-dsg-build-v1","events":[],"documents":[],"rules":{},"aliases":{},"axis":{}}
        if self.data.get("schema")!="r17-dsg-build-v1":raise ValueError("Use a new DSG database; existing engines are not overwritten.")
        self.world=Engine(self.data["events"])
        self.priority=("M","A","E","V")
        self.maev=MAEV(self.priority); self.heart=HeartfulCore(); self.goal=None; self.last=None
        self.pair=None; self.blend=None; self.transition=None
        self.vm=VM()
        for name,group,fn in (
            ("I","OBSERVE",self.incoming),("space","FRAME",self.space),("MAEV","FRAME",self.axes),
            ("R","RELATE",self.structure),("CCE","TRANSFORM",self.crystal),("gate","EXPLORE",self.explore),("TFS","VERIFY",self.tfs),
            ("alpha","TRANSFORM",self.alpha),("subject","META",self.subject),("Then","EXPLORE",self.then),
            ("O","GENERATE",self.output),("C","META",self.connect)):
            self.vm.register(name,group,dict,dict,fn)
    @property
    def key(self):return scope(self.context,self.perspective)
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        atomic(self.path,json.dumps(self.data,ensure_ascii=False,separators=(",",":"))+"\n")
        os.chmod(self.path,0o600)
    def event(self,op,**kw):
        e=dict(id=uid(),scope=self.key,op=op,split="train",**kw)
        self.world.add(e);self.data["events"].append(e);self.save()
        return e["id"]
    def teach(self,a,r,b,state="T"):
        return self.event("assert",source=a,relation=r,target=b,state=State[state].name,reviewer="operator",evidence="Explicit operator input "+uid())
    def rules(self):
        return list(DEFAULT_RULES)+[tuple(x) for x in self.data["rules"].get(self.key,[])]
    def incoming(self,p):
        raw=p["raw"]; doc=p["id"]; rows=native(raw)
        # Retain both original input and alternatives; no forced equivalence.
        if self.model:
            try:
                question={"text":raw,"context":self.context,"perspective":self.perspective,
                          "goal":self.goal,"known_relations":sorted({e.relation for e in self.world.get(self.key).g.edges.values()})[:80]}
                prompt=("Act only as an input representation translator, not an answer engine. Return JSON object only: "
                        '{"triples":[{"source":"literal or proposed concept","relation":"relation name","target":"literal or proposed concept"}],"purpose":null,"speaker":null,"subject":null,"target":null}. '
                        "Preserve negation, quotation and uncertainty. Do not solve the question or assign fact/truth. "
                        "If ambiguous, offer alternatives. Input JSON: "+json.dumps(question,ensure_ascii=False))
                v=jobject(model_call(self.model,prompt))
                for x in v.get("triples",[])[:100]:
                    if all(isinstance(x.get(k),str) and x[k].strip() for k in ("source","relation","target")):
                        rows.append(triple(x["source"],x["relation"],x["target"],"local-translator"))
                p["input_proposals"]={k:v.get(k) for k in ("purpose","speaker","subject","target") if isinstance(v.get(k),str)}
            except Exception as e:p["notices"].append("Local translator: "+str(e))
        # User-taught expression references are separate from equivalence claims.
        labels=set(self.world.get(self.key).g.nodes.values())
        aliases=self.data["aliases"].get(self.key,{})
        matches=[{"expression":s,"concept":c} for s,c in aliases.items() if s in raw]
        for word in labels:
            if word and word in raw:matches.append({"expression":word,"concept":word})
        p["input"]={"candidates":uniq(rows,("source","relation","target","state")),"matches":matches,
                    "document":doc,"raw":raw}
        return p
    def space(self,p):
        terms={v for t in p.get("input",{}).get("candidates",[]) for v in (t["source"],t["target"])}
        terms.update(m["concept"] for m in p.get("input",{}).get("matches",[]))
        positions=[]
        for w in sorted(terms):
            for pos in board.locate(w):
                # Geometric moves are alternatives, not semantic assertions.
                neighbors=[{"position":board.step(pos,dy,dx),"word":board.word(board.step(pos,dy,dx)),"delta":[dy,dx]} for dy,dx in ((1,0),(-1,0),(0,1),(0,-1))]
                positions.append({"term":w,"position":pos,"neighbors":neighbors})
            for pos in legacy_board.locate(w):
                positions.append({"term":w,"legacy_position":pos})
        p["space"]={"vector":positions,"torsor":"separate","boundary":self.perspective,
                    "unmapped":sorted(terms-{v["term"] for v in positions})}
        return p
    def axes(self,p):
        # No value/affect determined from syntax alone. User-selected readings can coexist.
        readings=self.data["axis"].get(self.key,{})
        for a in self.priority:
            v=readings.get(a,{})
            self.maev.update("self","current",a,truth=v.get("truth"),value=v.get("value"),
                             score=v.get("score"),evidence="operator axis input" if v.get("truth") else None)
        p["MAEV"]=list(self.maev.readings("self","current"))
        return p
    def structure(self,p):
        s=self.world.get(self.key)
        g=copy.deepcopy(s.g); ids={label:ref for ref,label in g.nodes.items()}
        def node(label):
            if label not in ids:ids[label]=g.node("word:"+label,label)
            return ids[label]
        doc=g.node("document:"+p["id"],p["raw"])
        seeds=[]
        for x in p.get("input",{}).get("candidates",[]):
            a,b=node(x["source"]),node(x["target"])
            edge=g.observe(a,b,x["relation"],State[x["state"]],p["id"]+":"+x["origin"])
            g.observe(doc,edge,"contains_proposal",State.N,p["id"])
            seeds.extend([a,b])
        for x in p.get("input",{}).get("matches",[]):
            ref=node(x["concept"]);g.observe(doc,ref,"mentions",State.N,p["id"]);seeds.append(ref)
        # Reopen prior input hypotheses in the same context, independently of truth.
        # These are NOT derived conclusions, never enter the reviewed training ledger.
        recent=[d for d in self.data["documents"][-200:] if d.get("context")==self.context and d.get("perspective")==self.perspective]
        active={g.nodes[r] for r in seeds}
        frontier=set(active)
        for _ in range(2):
            expanded=set()
            for d in recent:
                for x in d.get("input_candidates",[]):
                    if x["source"] in frontier or x["target"] in frontier or x["source"] in p["raw"] or x["target"] in p["raw"]:
                        a,b=node(x["source"]),node(x["target"])
                        g.observe(a,b,x["relation"],State.N,"previous-input:"+d["id"])
                        if x["source"] in p["raw"]:seeds.append(a)
                        if x["target"] in p["raw"]:seeds.append(b)
                        expanded.update((x["source"],x["target"]))
            frontier=expanded-active;active.update(expanded)
            if not frontier:break
        # IMI's graph key is an index for input structures, not an equality test for meaning.
        triples=p.get("input",{}).get("candidates",[])
        if triples:
            symbols=sorted({v for t in triples for v in (t["source"],t["relation"],t["target"])})
            numbers={v:i+1 for i,v in enumerate(symbols)}
            p["IMI"]={"symbols":symbols,"graph":imi_core.graph_key(json.dumps([[numbers[t[k]] for k in ("source","relation","target")] for t in triples]))}

        for v in p.get("space",{}).get("vector",[]):
            a=node(v["term"]);seeds.append(a)
            for n in v.get("neighbors",[]):
                g.observe(a,node(n["word"]),"board:adjacent",State.N,p["id"])
        if not seeds:
            # Whole unknown message is still an addressable concept candidate.
            seeds.append(doc)
        p["_g"]=g; p["_seeds"]=list(dict.fromkeys(seeds))
        p["R"]={"scope":self.key,"nodes":len(g.nodes),"edges":len(g.edges),"seeds":[g.nodes[r] for r in p["_seeds"]]}
        return p
    def explore(self,p):
        g=p.get("_g",Graph()); seeds=p.get("_seeds",[])
        by_relation=defaultdict(set)
        for a,b,c in self.rules():by_relation[(a,b)].add(c)
        # Directed paths and separate converse exploration; never manufacture converse facts.
        paths=[]; derived=[]; seen=set(); queue=deque((r,(r,),(),State.B) for r in seeds)
        expansions=0
        def label(r):return g.nodes.get(r, "edge:"+r.key)
        while queue and expansions<2000 and len(paths)<160:
            start,visited,steps,cons=queue.popleft()
            last=visited[-1]
            if len(steps)>=self.hops:continue
            for edge in g.outgoing(last):
                if edge.target in visited:continue
                expansions+=1
                a,b=label(edge.source),label(edge.target)
                step={"source":a,"relation":edge.relation,"target":b,"state":edge.state.name,"evidence":list(edge.provenance)}
                new_steps=steps+(step,); nxt=new_and(cons,edge.state)
                record={"start":label(start),"end":b,"steps":list(new_steps),"consensus":nxt.name,"state":"N"}
                paths.append(record)
                if len(new_steps)>1:
                    rels=[new_steps[0]["relation"]]
                    for st in new_steps[1:]:
                        rels=sorted({o for r in rels for o in by_relation[(r,st["relation"])]})
                    for r in rels:
                        k=(label(start),r,b)
                        if k in seen:continue
                        seen.add(k);derived.append({**triple(*k,"composition"),"path":list(new_steps),"premise_consensus":nxt.name})
                if len(paths)<160:queue.append((start,visited+(edge.target,),new_steps,nxt))
                if expansions>=2000 or len(paths)>=160:break
        # The former reviewed reasoner is an additional route, not a prerequisite.
        reviewed=[]
        for r in seeds:
            if r in g.nodes:reviewed.extend(self.world.get(self.key).infer(g.nodes[r])["candidates"])
        p["exploration"]={"paths":paths,"candidates":derived,"reviewed_candidates":reviewed,
                          "expanded":expansions,"truncated":bool(queue)}
        return p
    def tfs(self,p):
        g=p.get("_g",Graph()); conflicts=[]; evalu=[]
        # Compare identical semantic relation and explicit negation, not exact sentence agreement.
        for e in g.edges.values():
            if e.state==State.B:conflicts.append({"edge":e.ref.key,"reason":"both evidence bits","relation":e.relation})
            if e.relation.startswith("not:"):
                pos=g.index.get((e.source,e.relation[4:],e.target))
                if pos:conflicts.append({"edges":[pos.key,e.ref.key],"reason":"positive and negative relation proposals","state":"N"})
        for c in p.get("exploration",{}).get("candidates",[]):
            refs=[r for r,v in g.nodes.items() if v==c["source"]]; targets=[r for r,v in g.nodes.items() if v==c["target"]]
            collision=[]
            for a in refs:
                for b in targets:
                    for relation in (c["relation"],"not:"+c["relation"]):
                        k=g.index.get((a,relation,b))
                        if k:collision.append({"relation":relation,"state":g.edges[k].state.name})
            c["existing"]=collision
            if any(x["relation"].startswith("not:") or x["state"] in ("F","B") for x in collision):
                conflicts.append({"candidate":{k:c[k] for k in ("source","relation","target")},"reason":"counterevidence or negative proposal","state":"N"})
        # Ladder translates signed evaluation ticks only; no invented belief probability.
        for x in p.get("MAEV",[]):
            tick=x["score"]
            if tick is not None:evalu.append({"axis":x["axis"],"ticks":{str(s):convert(tick,70,s,"neutral") for s in (70,566,3754)}})
        p["TFS"]={"conflicts":conflicts,"ratings":evalu,"unknown_not_false":True,
                  "slide":"unresolved unless semantic change is observed"}
        return p
    def alpha(self,p):
        # Feed MAEV results into Heartful; retain both directions when not determined.
        payload={"actor":"self","target":"current","frame":self.key,"maev_priority":list(self.priority)}
        if self.pair:
            a,b=self.pair
            payload["pair"]={"a":a,"b":b,"kind":"event_perception","a_owner":"event","b_owner":"perception","evidence":"operator pair input"}
        else:
            readings={x["axis"]:x["candidates"] for x in p.get("MAEV",[])}
            a=readings.get("M",());b=readings.get("E",())
            if len(a)==1 or len(b)==1:
                payload["pair"]={"a":a[0] if len(a)==1 else None,"b":b[0] if len(b)==1 else None,"kind":"event_perception","a_owner":"M interpretation","b_owner":"E reading","evidence":"explicit MAEV readings; provisional bridge"}
        if self.blend:payload.update(blend=self.blend,blend_evidence="operator direction input")
        if self.transition:payload.update(before=self.transition[0],after=self.transition[1],transition_evidence="operator transition input")
        h=self.heart.evaluate(payload)
        p["alpha"]={"directions":["+alpha","-alpha"],"pair_candidates":h["pair_candidates"],"transition":h["transition"],"expression":h["expression"],"selected_blend":h["selected_blend"]}
        return p
    def subject(self,p):
        q=p.get("input_proposals",{})
        m=Meaning(p["raw"],"operator",q.get("subject","unknown"),q.get("target","unknown"),
                  self.goal or q.get("purpose","explore"),self.context,"none",("観測",),"")
        f=Frame(self.perspective,self.context,"R","observer","operator",m.subject,m.target,"none")
        p["meaning"]=asdict(m);p["frame"]={k:getattr(f,k) for k in f.__slots__}
        # An expression conversion is a proposal retaining the original meaning object.
        alias=self.data["aliases"].get(self.key,{})
        translated=p["raw"]
        for expression,concept in sorted(alias.items(),key=lambda a:-len(a[0])):
            if expression in translated:translated=translated.replace(expression,concept)
        if translated!=p["raw"]:p["rewrite"]=asdict(propose(m,translated,"operator expression mapping; equivalence not established"))
        if self.last and self.last.get("meaning"):
            old=self.last["meaning"]
            # For explicit alternative expressions, compare only on the same source.
            if old["original"]==m.original:
                base={"context":self.context,"event":hashlib.sha256(m.original.encode()).hexdigest(),"observer":self.perspective,"perspective":self.perspective,"kind":"hypothesis","text":m.original,"source_ref":p["id"]}
                p["meaning_change"]=compare(dict(base,id="old",purpose=old["purpose"],source=old["subject"],target=old["target"]),dict(base,id="new",purpose=m.purpose,source=m.subject,target=m.target))["findings"]
        return p
    def then(self,p):
        paths=p.get("exploration",{}).get("paths",[])
        p["Then"]={"goal":self.goal,"goal_paths":[x for x in paths if self.goal and x["end"]==self.goal],
                   "frontier":list(dict.fromkeys(x["end"] for x in paths)),"execution_performed":False}
        # Existing Then engine receives states and actions only when these are explicitly
        # supplied as action relations. Unknown authorization is not treated as permission.
        if self.goal and paths:
            states={self.goal};actions=[];current=paths[0]["start"]
            for x in paths:
                for st in x["steps"]:
                    states.update((st["source"],st["target"]))
                    if st["relation"].startswith("action:"):
                        actions.append((st["source"],st["target"],st["relation"]))
            raw={"context":self.context,"purpose":self.goal,"current_state":current,"goal_state":self.goal,"source_ref":p["id"],"states":sorted(states|{current}),"actions":[{"id":str(i),"source":a,"target":b,"description":r,"actor":"unknown","source_ref":p["id"],"authorized":None,"feasible":None,"risk_acceptable":None,"reversible":None} for i,(a,b,r) in enumerate(dict.fromkeys(actions))]}
            p["Then"]["action_analysis"]=then_search(raw,Graph,State)
        return p
    def output(self,p):
        e=p.get("exploration",{}); inp=p.get("input",{})
        # Output directly reflects changing runtime structures, not prewritten answers.
        lines=[]
        for x in inp.get("candidates",[]):lines.append(f'[{x["state"]}] {x["source"]} --{x["relation"]}--> {x["target"]}')
        for x in e.get("candidates",[]):lines.append(f'[N] {x["source"]} --{x["relation"]}--> {x["target"]}  via '+ " → ".join(s["target"] for s in x["path"]))
        for x in e.get("reviewed_candidates",[]):lines.append(f'[N reviewed] {x["source"]} --{x["relation"]}--> {x["target"]} via {x["via"]}')
        # Open relation chains remain visible even when no composition rule is known.
        for x in e.get("paths",[]):
            if len(x["steps"])>=2:
                lines.append("[N path] "+x["start"]+"".join(" --"+st["relation"]+"--> "+st["target"] for st in x["steps"]))
                if len(lines)>=35:break
        if not lines:
            lines.extend("[N path] "+" → ".join([x["start"]]+[s["target"] for s in x["steps"]]) for x in e.get("paths",[])[:12])
        p["output"]={"lines":lines,"unresolved_input":not bool(inp.get("candidates") or inp.get("matches")),
                     "conflicts":p.get("TFS",{}).get("conflicts",[]),
                     "purpose":p.get("meaning",{}).get("purpose",self.goal),"next_frontier":p.get("Then",{}).get("frontier",[])}
        p["output"]["action"]=actspeak(Check("not_applicable","unknown","unknown"))
        p["output"]["MAEV"]=[{"axis":x["axis"],"candidates":x["candidates"],"score":x["score"]} for x in p.get("MAEV",[])]
        p["output"]["alpha"]=p.get("alpha",{}).get("selected_blend")
        p["output"]["ratings"]=p.get("TFS",{}).get("ratings",[])
        return p
    def connect(self,p):
        # Store observations and trace; no inference candidate becomes a teacher assertion.
        self.data["documents"].append({"id":p["id"],"context":self.context,"perspective":self.perspective,
                                      "raw":p["raw"],"time":time.time(),"route":list(self.route),
                                      "input_candidates":p.get("input",{}).get("candidates",[]),
                                      "imi":p.get("IMI")})
        self.save();p["C"]={"source":p["id"],"observations":len(self.data["documents"]),"teacher_events":len(self.data["events"]),
                           "candidate_promotion":False}
        return p
    def run(self,text):
        p={"id":uid(),"raw":text,"notices":[]}
        p,trace=self.vm.execute(p,self.route)
        if "_g" in p:p["graph"]=p.pop("_g").dump()
        p.pop("_seeds",None);p["executed"]=list(trace);self.last=p
        return p
    def crystal(self,p):
        # Optional view over the same R packet. Failure does not erase the graph.
        try:p["CCE"]=self.cce_view(p.get("_g"))
        except ValueError as e:p["notices"].append("CCE projection: "+str(e))
        return p
    def cce_view(self,g=None):
        # Optional projection, not the ingestion gate.
        if g is None:g=self.world.get(self.key).g
        names={r:"n"+str(i) for i,r in enumerate(g.nodes)}
        edges=[];reviews=[]
        for e in g.edges.values():
            if e.source not in names or e.target not in names or e.relation=="@near":continue
            eid="e"+e.ref.key
            edges.append(dict(id=eid,source=names[e.source],target=names[e.target],perspective=self.perspective,relation=e.relation,weight=0,source_ref="ledger:"+e.ref.key))
            reviews.append(dict(id="r"+e.ref.key,edge=eid,state=e.state.name,split="train",reviewer="ledger",evidence=" ".join(e.provenance)))
        c=CCE(dict(schema="cce-v1",context=self.context,nodes=[dict(id=i,name=g.nodes[r],perspectives=[self.perspective]) for r,i in names.items()],edges=edges,reviews=reviews,rules=[]))
        return [c.view(i,self.perspective) for i in names.values()]

def display(report,full=False):
    if full:print(json.dumps(report,ensure_ascii=False,indent=2));return
    out=report.get("output",{})
    print("\n".join(out.get("lines",[])) or "[N] "+report["raw"])
    for x in out.get("conflicts",[]):print("≠",json.dumps(x,ensure_ascii=False))
    if out.get("next_frontier"):print("R:", " / ".join(out["next_frontier"][:15]))
    if report.get("Then",{}).get("goal"):print("Then:",report["Then"]["goal"]," / paths=",len(report["Then"]["goal_paths"]))
    if out.get("ratings"):print("MAEV/Ladder:",json.dumps(out["ratings"],ensure_ascii=False))
    if out.get("alpha"):print("α:", " / ".join(x["label"] for x in out["alpha"][:8]))
    if out.get("unresolved_input"):print("I: semantic interpretation unresolved; raw retained")
    if report.get("notices"):print("NOTICE:",*report["notices"],sep="\n")
    print("C:",report.get("C",{})," route:", "→".join(report["executed"]))

def repl(m,full):
    print("e-Knockmate R17 / DSG   :help")
    while True:
        try:s=input("DSG> ")
        except (EOFError,KeyboardInterrupt):print();break
        if not s.strip():continue
        try:
            if not s.startswith(":"):display(m.run(s),full);continue
            words=shlex.split(s[1:]);cmd,*a=words
            if cmd in ("quit","exit"):break
            if cmd=="help":
                print(":teach SOURCE RELATION TARGET [T/F/B/N] | :rule R S OUT | :review-rule A R B S C OUT pass/fail | :goal TEXT | :axis M/A/E/V T/F/N +/-/N TICKS/N | :alias EXPRESSION CONCEPT | :pair T+/T-/F+/F-/N T+/T-/F+/F-/N | :blend +alpha/-alpha/N | :transition BEFORE AFTER | :priority M A E V | :context NAME | :view NAME | :route I,space,MAEV,R,gate,TFS,alpha,subject,Then,O,C | :cce | :last | :status | :quit")
            elif cmd=="teach":print(m.teach(*a))
            elif cmd=="rule":
                if len(a)!=3:raise ValueError("three relation names")
                m.data["rules"].setdefault(m.key,[]).append(a);m.save()
            elif cmd=="review-rule":
                x,r,y,t,z,out,v=a
                print(m.event("rule_review",path=[x,y,z],relations=[r,t],output=out,verdict=v,reviewer="operator",evidence="explicit path review "+uid()))
            elif cmd=="goal":m.goal=" ".join(a) or None
            elif cmd=="context":m.context=" ".join(a)
            elif cmd=="view":m.perspective=" ".join(a)
            elif cmd=="route":
                route=tuple(a[0].split(","))
                if not route or any(x not in m.vm.ops for x in route):raise ValueError("unknown stage")
                m.route=route
            elif cmd=="axis":
                ax,t,v,tick=a
                if ax not in m.priority or t not in ("T","F","N") or v not in ("+","-","N"):raise ValueError("axis/T/F/N/+/-")
                m.data["axis"].setdefault(m.key,{})[ax]=dict(truth=None if t=="N" else t,value=None if v=="N" else v,score=None if tick=="N" else int(tick));m.save()
            elif cmd=="alias":
                expr,concept=a;m.data["aliases"].setdefault(m.key,{})[expr]=concept;m.save()
            elif cmd=="pair":
                if len(a)!=2 or any(x not in ("T+","T-","F+","F-","N") for x in a):raise ValueError("two states or N")
                m.pair=tuple(None if x=="N" else x for x in a)
            elif cmd=="blend":
                if len(a)!=1 or a[0] not in ("+alpha","-alpha","N"):raise ValueError("direction")
                m.blend=None if a[0]=="N" else a[0]
            elif cmd=="transition":
                if len(a)!=2 or any(x not in ("T+","T-","F+","F-","N") for x in a):raise ValueError("two states or N")
                m.transition=tuple(None if x=="N" else x for x in a)
            elif cmd=="priority":
                m.maev=MAEV(a);m.priority=tuple(a)
            elif cmd=="cce":print(json.dumps(m.cce_view(),ensure_ascii=False,indent=2))
            elif cmd=="last":print(json.dumps(m.last,ensure_ascii=False,indent=2))
            elif cmd=="status":print(json.dumps(m.world.status(),ensure_ascii=False,indent=2))
            else:print("Unknown command:",cmd)
        except Exception as e:print("ERROR:",e,file=sys.stderr)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",type=Path,default=Path("dsg.local.json"));ap.add_argument("--context",default="local");ap.add_argument("--perspective",default="observer")
    ap.add_argument("--model",help="Optional local Ollama input translator");ap.add_argument("--route",default=",".join(ROUTE));ap.add_argument("--hops",type=int,default=4)
    ap.add_argument("--json",action="store_true");ap.add_argument("text",nargs="?")
    a=ap.parse_args();m=Mate(a.db,a.context,a.perspective,a.route.split(","),a.model,a.hops)
    if a.text is None:repl(m,a.json)
    else:display(m.run(a.text),a.json)
if __name__=="__main__":main()
