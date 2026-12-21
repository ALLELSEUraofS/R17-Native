#!/usr/bin/env python3
"""Local, interactive integration of R17's existing engines. No seeded teacher data."""
from __future__ import annotations
import argparse, base64, copy, fcntl, hashlib, json, os, shlex, sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ENGINES = ROOT / "engines"
sys.path[:0] = [str(ENGINES / "R17-route-lab-v0.1"), str(ENGINES / "R17-raw-intake-v0.1.1")]
import route_lab as lab
import intake
MOD = lab.load_modules(ENGINES)
from cce import CCE, scope
from reasoner import Engine, atomic, canonical
from chaosgate import State, evaluate, RAW
from ladder_core import convert
from active_cce import Crystal, vertex

SCHEMA = "r17-workbench-v1"
def digest(b): return hashlib.sha256(b).hexdigest()
def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def emit(x): print(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False))
def req(x, name):
    if not isinstance(x, str) or not x.strip(): raise ValueError(name + " required")
    return x

def fresh():
    return dict(schema=SCHEMA, contexts={}, documents={}, events=[])

def verify_state(data):
    if data.get("schema") != SCHEMA: raise ValueError("not a Workbench state; not overwritten")
    m = Engine(data["events"])
    expected = {}
    for k,d in data["contexts"].items():
        if d["context"] != k: raise ValueError("context mismatch")
        c = CCE(d)
        for edge in c.edges.values():
            for role,binding in edge.get("bindings",{}).items():
                if role not in ("source","target") or not isinstance(binding,dict):raise ValueError("invalid edge binding")
                for key,val in binding.items():
                    if key not in ("direction","particle") or val not in c.nodes[edge[role]].get(key+"s",[]):raise ValueError("invalid edge binding slot")
        for e in c.events():
            if e["id"] in expected: raise ValueError("duplicate event")
            expected[e["id"]] = e
    if m.events != expected: raise ValueError("CCE metadata / event log mismatch")
    for k,d in data["documents"].items():
        if digest(base64.b64decode(d["raw_b64"], validate=True)) != k:
            raise ValueError("document hash mismatch")
    return m

class Mate:
    def __init__(self, path, context="local", perspective="observer"):
        self.path = Path(path)
        self.data = read_json(path) if self.path.exists() else fresh()
        self.engine = verify_state(self.data)
        self.context, self.perspective = req(context,"context"), req(perspective,"perspective")
    def _doc(self, data=None):
        data = self.data if data is None else data
        return data["contexts"].get(self.context, dict(schema="cce-v1", context=self.context, nodes=[], edges=[], reviews=[], rules=[]))
    def mutate(self, fn):
        data = copy.deepcopy(self.data)
        doc = data["contexts"].setdefault(self.context, self._doc(data))
        result = fn(data, doc)
        c = CCE(doc)
        # Old events retain their chronological order. New evidence cannot make
        # a past rule review disappear: the original engine invalidates its paths.
        known = {e["id"]:e for e in data["events"]}
        for e in c.events():
            if e["id"] in known:
                if known[e["id"]] != e: raise ValueError("attempt to overwrite event")
            else:
                data["events"].append(e); known[e["id"]] = e
        m = verify_state(data)
        atomic(self.path, canonical(data)+"\n")
        os.chmod(self.path, 0o600)
        self.data, self.engine = data, m
        return result
    def status(self):
        s=self.engine.get(scope(self.context, self.perspective))
        return {"context":self.context,"perspective":self.perspective,"documents":len(self.data["documents"]),
                "nodes":len(self._doc()["nodes"]),"edges":len(self._doc()["edges"]),
                "rules":[{"relations":list(k),**s.rule_stats(k)} for k in s.rules],
                "engine":self.engine.status()}
    def crystal(self,perspective=None):
        return Crystal(CCE(self._doc()),lambda p:self.engine.get(scope(self.context,p)),
                       self.context,self.perspective if perspective is None else perspective,self.document)
    def active_input(self,k,hops=3,budget=128,perspective=None):
        k,raw,sources=self.document(k);r=intake.parse(raw,sources[0]);text=raw.decode("utf8")
        cr=self.crystal(perspective)
        seeds=cr.add_input(text,r["units"])
        concept_seeds=list(dict.fromkeys(v for v,m in cr.vertices.items()
                         if v[0]=="concept" and m["name"] in text))
        return {"document":k,"text":text,"active":cr.explore(seeds,hops,budget),
                "analogical_candidates":cr.analogies(concept_seeds,budget),
                "input_vertices":[{"id":x[1],**m} for x,m in cr.vertices.items() if x[0] in ("input","span")],
                "input_relation_candidates":[e for e in cr.edges if e["origin"]=="learned_context" and "pattern_edge" in e],
                "surface_signals":r["surface_signals"]}
    def active_explore(self,i,hops=3,budget=256,perspective=None):
        cr=self.crystal(perspective)
        seeds=[v for v,m in cr.vertices.items() if (v[0]=="concept" and v[1]==i) or
               (v[0]=="board" and (v[1]==i or m["name"]==i))]
        if not seeds:raise ValueError("concept or board coordinate not found")
        return {"seeds":[{"kind":v[0],"id":v[1],"perspective":v[2]} for v in seeds],
                **cr.explore(seeds,hops,budget),
                "analogical_candidates":cr.analogies(seeds,budget)}
    def node_slots(self,i,filename):
        fields=read_json(filename)
        if not isinstance(fields,dict) or not set(fields)<= {"directions","particles","boundaries"}:
            raise ValueError("slots JSON: directions / particles / boundaries")
        def change(_,d):
            n=next((n for n in d["nodes"] if n["id"]==i),None)
            if n is None or self.perspective not in n["perspectives"]:raise ValueError("node not found in current perspective")
            n.update(fields)
            return {"id":i,"slots":fields}
        return self.mutate(change)
    def bind_edge(self,i,filename):
        binding=read_json(filename)
        if not isinstance(binding,dict) or not set(binding)<= {"source","target"}:
            raise ValueError("bindings require source and/or target")
        def change(_,d):
            e=next((e for e in d["edges"] if e["id"]==i),None)
            if e is None or e["perspective"]!=self.perspective:raise ValueError("edge not found")
            nodes={n["id"]:n for n in d["nodes"]}
            for role,v in binding.items():
                n=nodes[e[role]]
                if not isinstance(v,dict) or not set(v)<= {"direction","particle"}:raise ValueError("unknown binding")
                for k,val in v.items():
                    if val not in n.get(k+"s",[]):raise ValueError("binding not declared on node")
            e["bindings"]=binding;return {"id":i,"bindings":binding}
        return self.mutate(change)
    def capture(self,raw, source):
        r=intake.parse(raw, source)
        if not raw: raise ValueError("empty document")
        key=r["source"]["sha256"]
        def add(d,_):
            row=d["documents"].setdefault(key,{"raw_b64":base64.b64encode(raw).decode("ascii"),"sources":[]})
            if source not in row["sources"]:row["sources"].append(source)
        self.mutate(add)
        return self.inspect(key)
    def document(self,k):
        if k not in self.data["documents"]:
            keys=[x for x in self.data["documents"] if x.startswith(k)]
            if len(keys)!=1:raise ValueError("document ID not found or ambiguous")
            k=keys[0]
        row=self.data["documents"][k]
        return k,base64.b64decode(row["raw_b64"],validate=True),row["sources"]
    def provenance(self, ref):
        req(ref,"source reference")
        if not ref.startswith("doc:"):return ref
        parts=ref.split(":")
        if len(parts) not in (2,4):raise ValueError("doc:ID or doc:ID:START:END required")
        k,raw,_=self.document(parts[1]);s=raw.decode("utf-8")
        a,b=(0,len(s)) if len(parts)==2 else (int(parts[2]),int(parts[3]))
        if not 0<=a<b<=len(s):raise ValueError("source span out of range")
        return f"doc:{k}:{a}:{b}"
    def surface(self, k):
        k,raw,src=self.document(k);r=intake.parse(raw,src[0])
        graph=MOD["Graph"]();doc=graph.node("doc:"+k,k)
        units={u["id"]:graph.node(u["id"],u["text"]) for u in r["units"]}
        scopes={q["id"]:graph.node("scope:"+str(q["id"]),q["kind"]) for q in r["scopes"]}
        for q in r["scopes"]:
            parent=doc if q["parent"] is None else scopes[q["parent"]]
            graph.observe(parent,scopes[q["id"]],"surface:contains_scope",State.T,"doc:"+k)
        for i,u in enumerate(r["units"]):
            ref=units[u["id"]];sp=u["span"];p=f"doc:{k}:{sp['start']}:{sp['end']}"
            graph.observe(doc,ref,"surface:contains_unit",State.T,p)
            if i:graph.observe(units[r["units"][i-1]["id"]],ref,"surface:next",State.T,p)
            if u["scopes"]:graph.observe(scopes[u["scopes"][-1]],ref,"surface:inside",State.T,p)
        for sig in r["surface_signals"]:
            node=graph.node(sig["id"],sig["literal"])
            p=f"doc:{k}:{sig['span']['start']}:{sig['span']['end']}"
            graph.observe(doc,node,"surface:contains_signal",State.T,p)
            for i in sig["units"]:graph.observe(node,units[i],"surface:has_glyph",State.T,p)
            if sig["previous_content"] is not None:
                graph.observe(units[sig["previous_content"]],node,"surface:adjacent_signal",State.T,p)
            if sig["adjacent_closed_scope"] is not None:
                graph.observe(scopes[sig["adjacent_closed_scope"]],node,"surface:outside_signal",State.T,p)
        return {"document":k,"source_refs":src,"intake":r,"observation_graph":graph.dump(),
                "note":"T in observation_graph means literal/layout observation only; not semantic truth"}
    def inspect(self,k):
        k,raw,sources=self.document(k);s=raw.decode("utf-8")
        r=intake.parse(raw,sources[0]);c=CCE(self._doc())
        matches=[]
        for n in c.nodes.values():
            if self.perspective not in n["perspectives"]:continue
            label=n["name"]
            start=0; positions=[]
            while True:
                i=s.find(label,start)
                if i<0:break
                positions.append([i,i+len(label)]);start=i+1
            if positions:
                matches.append({"id":n["id"],"label":label,"spans":positions,
                    "identity_status":"N","known_relations":c.view(n["id"],self.perspective,self.engine)["edges"],
                    "inference_candidates":c.infer(n["id"],self.perspective,self.engine)["candidates"]})
        return {"document":k,"source_ref":"doc:"+k,"source_refs":sources,"text":s,"context":self.context,"perspective":self.perspective,
                "signals":r["surface_signals"],"scopes":r["scopes"],"issues":r["issues"],
                "concept_lookup_candidates":matches,
                "active_cce":self.active_input(k),"meaning_status":"unresolved","note":"Exact label matches are retrieval hints, not established identities. Existing relations and inferences are looked up from the live reviewed graph, not asserted about this document."}
    def node(self,i,label,kind="concept"):
        def add(_,d):
            old=next((n for n in d["nodes"] if n["id"]==i),None)
            if old:
                if old["name"]!=label or old["type"]!=kind:raise ValueError("identity metadata conflict; use a new ID")
                if self.perspective not in old["perspectives"]:old["perspectives"].append(self.perspective)
            else:d["nodes"].append(dict(id=i,name=label,type=kind,perspectives=[self.perspective]))
            return {"id":i,"label":label,"perspective":self.perspective}
        return self.mutate(add)
    def edge(self,i,a,r,b,ref,weight=0):
        ref=self.provenance(ref); weight=float(weight)
        def add(_,d):
            c=CCE(d)
            if any(x not in c.nodes or self.perspective not in c.nodes[x]["perspectives"] for x in (a,b)):
                raise ValueError("declare both endpoints in current perspective")
            if i in c.edges:raise ValueError("edge ID exists; use review")
            d["edges"].append(dict(id=i,source=a,target=b,relation=r,perspective=self.perspective,weight=weight,source_ref=ref))
            return {"edge":i,"state":"N","source_ref":ref}
        return self.mutate(add)
    def review(self,i,e,state,who,why):
        why=req(why,"evidence")
        def add(_,d):
            c=CCE(d)
            if e not in c.edges or c.edges[e]["perspective"]!=self.perspective:
                raise ValueError("edge not found in current perspective")
            d["reviews"].append(dict(id=i,edge=e,state=state,split="train",reviewer=who,evidence=why))
            return {"review":i,"edge":e,"submitted_state":state}
        result=self.mutate(add)
        edge=CCE(self._doc()).edges[e]
        actual=self.engine.get(scope(self.context,self.perspective)).edge(edge["source"],edge["relation"],edge["target"])
        return {**result,"combined_state":actual.state.name}
    def rule(self,i,e1,e2,out,verdict,who,why):
        def add(_,d):
            c=CCE(d)
            if any(e not in c.edges or c.edges[e]["perspective"]!=self.perspective for e in (e1,e2)):
                raise ValueError("both edges must be in current perspective")
            d["rules"].append(dict(id=i,edges=[e1,e2],output=out,verdict=verdict,split="train",reviewer=who,evidence=why))
            return {"rule_review":i}
        result=self.mutate(add);c=CCE(self._doc())
        key=(c.edges[e1]["relation"],c.edges[e2]["relation"],out)
        return {**result,"stats":self.engine.get(scope(self.context,self.perspective)).rule_stats(key)}
    def import_cce(self, path, reviewed=False):
        incoming=read_json(path);c=CCE(incoming)
        if (c.reviews or c.rules) and not reviewed:
            raise ValueError("reviews/rules present; use import-cce FILE reviewed only when intentionally adopting reviewed evidence")
        data=copy.deepcopy(self.data)
        if c.context in data["contexts"]:raise ValueError("context already exists; import never merges or overwrites")
        data["contexts"][c.context]=incoming
        data["events"].extend(c.events())
        m=verify_state(data)
        atomic(self.path,canonical(data)+"\n");os.chmod(self.path,0o600)
        self.data,self.engine=data,m
        return {"context":c.context,"nodes":len(c.nodes),"edges":len(c.edges),
                "reviews":len(c.reviews),"rules":len(c.rules),"perspectives":sorted({p for n in c.nodes.values() for p in n["perspectives"]})}
    def operation(self,op,args):
        c=CCE(self._doc())
        if op=="inspect":return self.inspect(args["document"])
        if op=="surface":return self.surface(args["document"])
        if op=="view":return c.view(args["id"],self.perspective,self.engine)
        if op=="infer":
            result=c.infer(args["id"],self.perspective,self.engine)
            return {**result,"active_cce":self.active_explore(args["id"],args.get("hops",3),args.get("budget",128))}
        if op=="explore":return self.active_explore(args["id"],args.get("hops",3),args.get("budget",256),args.get("perspective"))
        if op=="query":return self.active_input(args["document"],args.get("hops",3),args.get("budget",128),args.get("perspective"))
        if op=="realize":return self.crystal(args.get("perspective")).realize(args["edge"],args.get("source"),args.get("target"))
        if op=="project":return self.crystal("*").project(args["id"],args["source_p"],args["target_p"])
        if op=="walk":return self.engine.get(scope(self.context,self.perspective)).walk(args["id"],args.get("hops",3),args.get("direction","both"))
        if op=="gate":return {"state":evaluate(args["name"],[State[x] for x in args["states"]]).name}
        if op=="ladder":return {"value":convert(args["value"],args["src"],args["dst"],args.get("mode","neutral")),"scale":args["dst"]}
        if op in lab.STAGES and op!="logic":
            origin=args.get("origin","private_excerpt")
            if origin not in ("private_excerpt","paper_excerpt","synthetic"):raise ValueError("invalid origin")
            return lab.stage(op,args["payload"],MOD,"zero",origin)
        raise ValueError("unknown operation: "+op)
    def flow(self,steps):
        if not isinstance(steps,list) or not 1<=len(steps)<=64:raise ValueError("flow must contain 1..64 steps")
        results={}
        def resolve(x):
            if isinstance(x,dict) and set(x)=={"$ref"}:
                path=x["$ref"].split(".");ref=results[path[0]]
                for p in path[1:]:ref=ref[int(p)] if isinstance(ref,list) else ref[p]
                return copy.deepcopy(ref)
            if isinstance(x,dict):return {k:resolve(v) for k,v in x.items()}
            if isinstance(x,list):return [resolve(v) for v in x]
            return x
        trace=[]
        for step in steps:
            i=req(step["id"],"step ID")
            if i in results or "." in i:raise ValueError("duplicate/invalid step ID")
            args=resolve(step["args"]);v=self.operation(step["op"],args)
            results[i]=v;trace.append(dict(id=i,op=step["op"],resolved_args=args,result=v))
        return {"trace":trace,"results":results,"writes":False}
    def command(self,line):
        # Free text preserves punctuation and interior spaces rather than shlex.
        if line.startswith("text "):return self.capture(line[5:].encode("utf-8"),"terminal")
        a=shlex.split(line)
        if not a:return None
        cmd,*b=a
        if cmd=="help":return HELP
        if cmd=="status":return self.status()
        if cmd=="use":
            if len(b)!=2:raise ValueError("use CONTEXT PERSPECTIVE")
            self.context,self.perspective=map(lambda x:req(x,"scope"),b);return {"context":self.context,"perspective":self.perspective}
        if cmd=="capture":
            with Path(b[0]).open("rb") as f:raw=f.read(intake.MAX_BYTES+1)
            return self.capture(raw,str(Path(b[0])))
        if cmd=="documents":return [{"id":k,"sources":v["sources"]} for k,v in self.data["documents"].items()]
        if cmd=="inspect":return self.inspect(b[0])
        if cmd=="surface":return self.surface(b[0])
        if cmd=="node":return self.node(*b)
        if cmd=="slots":return self.node_slots(*b)
        if cmd=="bind":return self.bind_edge(*b)
        if cmd=="explore":return self.active_explore(b[0],int(b[1]) if len(b)>1 else 3,int(b[2]) if len(b)>2 else 256,b[3] if len(b)>3 else None)
        if cmd=="query":return self.active_input(b[0],int(b[1]) if len(b)>1 else 3,int(b[2]) if len(b)>2 else 128,b[3] if len(b)>3 else None)
        if cmd=="realize":return self.crystal().realize(*b)
        if cmd=="project":return self.crystal("*").project(*b)
        if cmd=="edge":return self.edge(*b)
        if cmd=="review":return self.review(*b)
        if cmd=="rule":return self.rule(*b)
        if cmd=="import-cce":
            if len(b) not in (1,2) or (len(b)==2 and b[1]!="reviewed"):raise ValueError("import-cce FILE [reviewed]")
            return self.import_cce(b[0],len(b)==2)
        if cmd=="concepts":return self._doc()
        if cmd in ("view","infer"):return self.operation(cmd,{"id":b[0]})
        if cmd=="walk":return self.operation(cmd,{"id":b[0],"hops":int(b[1]) if len(b)>1 else 3,"direction":b[2] if len(b)>2 else "both"})
        if cmd=="gates":return list(RAW)+["New_And","Info_Join_EXPERIMENT"]
        if cmd=="gate":return self.operation(cmd,{"name":b[0],"states":b[1:]})
        if cmd=="ladder":return self.operation(cmd,{"value":int(b[0]),"src":int(b[1]),"dst":int(b[2]),"mode":b[3] if len(b)>3 else "neutral"})
        if cmd=="stage":return self.operation(b[0],{"payload":read_json(b[1]),"origin":b[2] if len(b)>2 else "private_excerpt"})
        if cmd=="flow":return self.flow(read_json(b[0]))
        if cmd=="export":
            p=Path(b[0]);fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,"w",encoding="utf-8") as f:f.write(canonical(self._doc())+"\n")
            return {"export":str(p)}
        raise ValueError("unknown command; type help")

HELP = {
  "text TEXT":"原文をそのまま取得。既存概念候補・推論を照会",
  "capture FILE":"UTF-8ファイル全文を取得",
  "documents / inspect DOC / surface DOC":"原文・候補・全文表記グラフ",
  "use CONTEXT PERSPECTIVE":"文脈と視点を切換",
  "node ID LABEL [TYPE]":"概念登録（意味の確定でない）",
  "slots ID FILE / bind EDGE FILE":"方向・助詞・境界、端点スロットを設定",
  "explore ID [HOPS] [BUDGET] [PERSPECTIVE]":"未承認も含むCCE/原意味ボードの経路探索。*で明示的に視点横断",
  "query DOC [HOPS] [BUDGET] [PERSPECTIVE]":"原文→表記・ボード・結晶→構造候補",
  "realize EDGE [SOURCE_TEXT] [TARGET_TEXT]":"学習した表現パターンと助詞スロットから命題候補を組み立て",
  "project ID SOURCE_P TARGET_P":"同じ概念IDの視点間の差分を抽出（同一視しない）",
  "edge ID FROM RELATION TO SOURCE_REF [WEIGHT]":"関係候補。出典は doc:ID[:START:END] または明示的な外部出典",
  "review ID EDGE T|F|B|N REVIEWER EVIDENCE":"明示レビューを学習台帳へ追加",
  "rule ID EDGE1 EDGE2 OUTPUT pass|fail REVIEWER EVIDENCE":"確認済み二辺の合成をレビュー",
  "import-cce FILE [reviewed]":"既存CCEを新規文脈として取り込む。レビューは明示許可が必要",
  "concepts / status / view ID / infer ID / walk ID [HOPS] [out|in|both]":"永続グラフと推論を照会",
  "gate NAME STATE [STATE] / gates":"ChaosGate",
  "ladder VALUE SRC DST [MODE]":"Ladder",
  "stage audit|review|heartful|humor|dialogue|then PAYLOAD.json [ORIGIN]":"既存演算を個別実行",
  "flow STEPS.json":"前段出力参照付きの任意連結",
  "export FILE":"CCE文書を新規保存（学習イベントの時系列はstateに保持）",
  "quit":"終了",
}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state",type=Path,default=Path("private-cce-repair/state.json"))
    ap.add_argument("--context",default="local");ap.add_argument("--perspective",default="observer")
    ap.add_argument("--command","-c",help="single REPL command; quote as needed")
    ns=ap.parse_args()
    os.umask(0o077);ns.state.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    if ns.state.resolve().is_relative_to(ENGINES.resolve()):ap.error("state must be outside engines")
    lock=Path(str(ns.state)+".lock")
    with lock.open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:ap.error("workspace is in use")
        try:
            mate=Mate(ns.state,ns.context,ns.perspective)
            if ns.command is not None:
                emit(mate.command(ns.command));return 0
            if sys.stdin.isatty():print("R17 Workbench | help | quit | no seeded knowledge")
            while True:
                try:line=input(f"{mate.context}/{mate.perspective}> " if sys.stdin.isatty() else "")
                except EOFError:break
                except KeyboardInterrupt:print();continue
                if line.strip() in ("quit","exit"):break
                try:
                    result=mate.command(line)
                    if result is not None:emit(result)
                except (ValueError,KeyError,TypeError,IndexError,OSError) as e:print("error:",e,file=sys.stderr)
        except (ValueError,KeyError,TypeError,IndexError,OSError) as e:print("error:",e,file=sys.stderr);return 2
    return 0
if __name__=="__main__":raise SystemExit(main())
