"""Arrow Reasoner v0.3: scoped, evidence-first experimental relation learner."""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, json, os, re, sys, tempfile
from pathlib import Path
from arrowgraph import Graph, Ref, read_imi, read_r3_weights
from chaosgate import State, new_and, info_join
from ladder_core import convert

SCHEMA = "arrow-reasoner-events-v1"
MAX_EVENTS = 100000
MAX_TOKENS = 256
MAX_PATHS = 512

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
def need(x, name, limit=1024):
    if not isinstance(x,str) or not x.strip() or len(x)>limit:
        raise ValueError("invalid "+name)
    return x
def terms(x, n=None):
    if not isinstance(x,list) or (n is not None and len(x)!=n) or not 1<=len(x)<=MAX_TOKENS:
        raise ValueError("invalid terms")
    return [need(t,"term") for t in x]
def relation(s):
    s=need(s,"relation")
    if s=="@near":raise ValueError("@near is reserved for context only")
    return s
def reviewer(e):
    return need(e.get("reviewer"),"reviewer"), need(e.get("evidence"),"evidence",8192)
def node(g,x):
    return g.node("word:"+x,x)
def ref(x):
    return Ref("node","word:"+x)

class Scope:
    def __init__(self):
        self.g=Graph()
        self.anchors={}
        self.rules=collections.defaultdict(dict)
        self.evidence = collections.defaultdict(dict)
        self.context_sources = set()
        self.rule_sources = set()
    def edge(self,a,r,b):
        i=self.g.index.get((ref(a),r,ref(b)))
        return self.g.edges[i] if i else None
    def assure(self,*xs):
        for x in xs:node(self.g,x)
    def apply(self,e):
        op=e["op"]; key=e["id"]; g=self.g
        if op=="observe":
            ts=terms(e.get("tokens")); source=need(e.get("source"),"source",8192)
            # Identical source+token sequence is a single occurrence; repeated
            # genuine examples should have distinct document/span identifiers.
            signature=(source,tuple(ts))
            if signature in self.context_sources:raise ValueError("duplicate context observation")
            window=e.get("window",2)
            if type(window)!=int or not 1<=window<=8:raise ValueError("window must be 1..8")
            self.context_sources.add(signature); self.assure(*ts)
            for i,a in enumerate(ts):
                for b in ts[i+1:i+1+window]:
                    if a!=b:
                        g.observe(ref(a),ref(b),"@near",State.N,key)
                        g.observe(ref(b),ref(a),"@near",State.N,key)
        elif op=="declare":
            self.assure(need(e.get("term"),"term"))
        elif op=="assert":
            a,b=terms([e.get("source"),e.get("target")],2)
            r=relation(e.get("relation")); who,why=reviewer(e)
            state=State[e.get("state")]
            # N is an explicit unresolved edge; B is two evidence bits.
            triple=(a,r,b)
            sig=(who,why,state.name)
            if sig in self.evidence[triple]:raise ValueError("duplicate reviewed evidence")
            self.evidence[triple][sig]=key
            self.assure(a,b)
            g.observe(ref(a),ref(b),r,state,key)
        elif op=="anchor":
            a,b=terms([e.get("term"),e.get("reference")],2)
            reviewer(e)
            if a==b:raise ValueError("self-anchor")
            self.assure(a,b)
            self.anchors[key]=(a,b,e["reviewer"],e["evidence"])
        elif op=="unanchor":
            reviewer(e)
            aid=need(e.get("anchor_id"),"anchor_id")
            if aid not in self.anchors:raise ValueError("unknown or already released anchor")
            del self.anchors[aid]
        elif op=="rule_review":
            a,b,c=terms(e.get("path"),3)
            if len({a,b,c})!=3:raise ValueError("rule path must be acyclic")
            rs=e.get("relations")
            if not isinstance(rs,list) or len(rs)!=2:raise ValueError("two premise relations required")
            r,s=map(relation,rs); out=relation(e.get("output"))
            reviewer(e)
            verdict=e.get("verdict")
            if verdict not in ("pass","fail"):raise ValueError("rule verdict")
            es=(self.edge(a,r,b),self.edge(b,s,c))
            if not all(x and x.state==State.T for x in es):
                raise ValueError("rule examples need two uncontradicted T premises")
            # Individual training paths count once; divergent reviews
            # for same path are retained separately as disagreement.
            rulesig=(r,s,out,tuple([a,b,c]),e["reviewer"],e["evidence"],verdict)
            if rulesig in self.rule_sources:raise ValueError("duplicate rule review")
            self.rule_sources.add(rulesig)
            self.rules[(r,s,out)].setdefault((a,b,c),set()).add(verdict)
        else:raise ValueError("unknown op "+op)
    def rule_stats(self,key):
        cases=self.rules[key]
        # Premises can become contradictory AFTER training; exclude invalidated examples.
        r,s,_=key
        usable=[]
        for (a,b,c),v in cases.items():
            es=(self.edge(a,r,b),self.edge(b,s,c))
            if all(x and x.state==State.T for x in es):usable.append(v)
        p=sum(v=={"pass"} for v in usable)
        f=sum("fail" in v for v in usable)
        n=p+f
        t70=(70*p)//n if n else 0
        return {"pass_paths":p,"fail_or_disputed_paths":f,"total_paths":len(cases),
                "invalidated_paths":len(cases)-len(usable),
                "support_ratio":p/n if n else None,
                "ladder_ticks":{str(scale):convert(t70,70,scale,"neutral") for scale in (70,566,3754)},
                "eligible":p>=2 and f==0}
    def describe(self,word):
        if not self.g.has(ref(word)):
            return {"term":word,"status":"unregistered","edges":[],"anchors":[]}
        anchors=[{"id":k,"reference":v[1],"reviewer":v[2],"evidence":v[3]}
                 for k,v in self.anchors.items() if v[0]==word]
        edges=[]
        for e in self.g.edges.values():
            if e.source==ref(word) or e.target==ref(word):
                edges.append({"from":self.g.nodes[e.source],"to":self.g.nodes[e.target],
                              "relation":e.relation,"state":e.state.name,"count":e.count,
                              "event_ids":list(e.provenance)})
        return {"term":word,"status":"anchored" if anchors else "provisional",
                "anchors":anchors,"edges":edges}
    def walk(self,word,hops=3,direction="both",budget=512):
        if type(hops)!=int or not 1<=hops<=8 or not 1<=budget<=MAX_PATHS:
            raise ValueError("hops 1..8, budget 1..512")
        adj=collections.defaultdict(list)
        for e in self.g.edges.values():
            if direction in ("out","both"):adj[e.source].append((e.target,e))
            if direction in ("in","both"):adj[e.target].append((e.source,e))
        q=collections.deque([(ref(word),(ref(word),),[])])
        found=[]; expanded=0; truncated=False
        while q:
            a,seen,steps=q.popleft()
            if len(steps)>=hops:continue
            for nxt,e in adj[a]:
                if expanded>=budget:
                    truncated=True; return {"paths":found,"expanded":expanded,"truncated":truncated}
                expanded+=1
                if nxt in seen:continue
                st={"from":self.g.nodes[e.source],"to":self.g.nodes[e.target],
                    "relation":e.relation,"state":e.state.name,"edge_id":e.ref.key}
                path=steps+[st]
                found.append({"nodes":[self.g.nodes[x] for x in (*seen,nxt)],"edges":path})
                q.append((nxt,(*seen,nxt),path))
        return {"paths":found,"expanded":expanded,"truncated":truncated}
    def infer(self,word,budget=512):
        if not 1<=budget<=MAX_PATHS:raise ValueError("budget 1..512")
        result=[]; attempts=0; g=self.g
        by_r=collections.defaultdict(list)
        for key in self.rules:
            stat=self.rule_stats(key)
            if stat["eligible"]:by_r[key[0]].append((key,stat))
        for e in g.outgoing(ref(word)):
            if e.state!=State.T:continue
            for (r,s,out),stats in by_r[e.relation]:
                for f in g.outgoing(e.target,s):
                    attempts+=1
                    if attempts>budget:return {"candidates":result,"examined":budget,"truncated":True}
                    if f.state!=State.T or f.target in (e.source,e.target) or e.source==e.target:continue
                    a,b,c=(g.nodes[x] for x in (e.source,e.target,f.target))
                    if (a,b,c) in self.rules[(r,s,out)]:continue
                    existing=self.edge(a,out,c)
                    # A candidate cannot overwrite any observed evidence.
                    result.append({"source":a,"relation":out,"target":c,"via":b,
                                   "state":"N","candidate_only":True,
                                   "premise_consensus":new_and(e.state,f.state).name,
                                   "observed_conclusion":existing.state.name if existing else None,
                                   "conflicts_with_observation":bool(existing and existing.state in (State.F,State.B)),
                                   "review_stats":stats,"premise_events":[list(e.provenance),list(f.provenance)]})
        return {"candidates":result,"examined":attempts,"truncated":False}

class Engine:
    def __init__(self,events=()):
        self.events={};self.scopes={}
        for e in events:self.add(e)
    def get(self,name):
        return self.scopes.get(name,Scope())
    def add(self,e):
        if not isinstance(e,dict):raise ValueError("event must be object")
        key=need(e.get("id"),"id")
        scope=need(e.get("scope"),"scope")
        need(e.get("op"),"op")
        # Prevent test/validation material from becoming training events.
        if e.get("split")!="train":raise ValueError("only explicit train events admitted")
        if key in self.events:
            if canonical(self.events[key])!=canonical(e):raise ValueError("event ID collision")
            return False
        if len(self.events)>=MAX_EVENTS:raise ValueError("event limit")
        # Public mutator is used only on a disposable replay in CLI; a failed
        # batch is never committed. Perform validation before accepting event.
        self.scopes.setdefault(scope,Scope()).apply(e)
        self.events[key]=e
        return True
    def status(self):
        return {"schema":SCHEMA,"events":len(self.events),"scopes":{
            name:{"nodes":len(s.g.nodes),"edges":len(s.g.edges),"anchors":len(s.anchors),
                  "rules":len(s.rules),"eligible_rules":sum(s.rule_stats(k)["eligible"] for k in s.rules)}
            for name,s in self.scopes.items()}}
    def export(self):
        return {"schema":SCHEMA,"events":list(self.events.values())}

def load(path):
    p=Path(path)
    if not p.exists():return Engine()
    raw=json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw,dict) or raw.get("schema")!=SCHEMA or not isinstance(raw.get("events"),list):
        raise ValueError("wrong database schema; existing DB not touched")
    return Engine(raw["events"])
def atomic(path,txt):
    p=Path(path)
    with tempfile.NamedTemporaryFile(dir=p.parent,mode="w",encoding="utf-8",delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(txt);f.flush();os.fsync(f.fileno())
        except:
            tmp.unlink(missing_ok=True);raise
    try:os.replace(tmp,p)
    finally:tmp.unlink(missing_ok=True)
def learn(path,events_path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    # Reject accidental same-file use.
    if p.resolve()==Path(events_path).resolve():raise ValueError("events and db must differ")
    with open(str(p)+".lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        engine=load(p);n=0
        with open(events_path,encoding="utf-8-sig") as f:
            for i,line in enumerate(f,1):
                if not line.strip():continue
                try:n+=engine.add(json.loads(line))
                except (ValueError,TypeError,KeyError) as ex:raise ValueError(f"event line {i}: {ex}") from ex
        atomic(p,canonical(engine.export())+"\n")
        return {"admitted_new":n,**engine.status()}
def evaluate_cases(engine, cases):
    counts=collections.Counter(); seen=set(); results=[]
    for e in cases:
        if not isinstance(e,dict) or e.get("split")!="test" or type(e.get("expected")) is not bool:
            raise ValueError("evaluation needs explicit split=test and Boolean expected candidate")
        scope=need(e.get("scope"),"scope");a,b=terms([e.get("source"),e.get("target")],2)
        r=relation(e.get("relation")); key=(scope,a,r,b)
        if key in seen:raise ValueError("duplicate evaluation query")
        seen.add(key);s=engine.get(scope)
        existing=s.edge(a,r,b)
        if existing and existing.state!=State.N:raise ValueError("test conclusion already in observed evidence")
        if any(out==r and any(x==a and z==b for x,_,z in paths)
               for (_,_,out),paths in s.rules.items()):
            raise ValueError("test overlaps reviewed rule endpoints")
        report=s.infer(a)
        if report["truncated"]:raise ValueError("inference budget exceeded; evaluation inconclusive")
        predicted=any(c["relation"]==r and c["target"]==b for c in report["candidates"])
        expected=e["expected"]
        counts[("TP" if predicted else "FN") if expected else ("FP" if predicted else "TN")]+=1
        results.append({"scope":scope,"source":a,"relation":r,"target":b,"expected":expected,"candidate":predicted})
    if not results:raise ValueError("empty test")
    return {"examples":len(results),"confusion":{k:counts[k] for k in ("TP","FP","TN","FN")},
            "accuracy":(counts["TP"]+counts["TN"])/len(results),"results":results,
            "notice":"candidate retrieval only; not truth accuracy or language fluency"}
def stage_text(path, scope, known_path=None, window=2):
    """Build reviewable observation-only events, not assertions.
    Longest known surface + quoted spans + weak script-run fallback.
    """
    need(scope,"scope")
    if not 1<=window<=8:raise ValueError("window must be 1..8")
    source=Path(path)
    raw=source.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    known=[]
    if known_path:
        known=sorted(set(t.strip() for t in Path(known_path).read_text(encoding="utf-8").splitlines() if t.strip()),key=lambda x:(-len(x),x))
        for t in known:need(t,"known surface")
    def scan(line):
        out=[];i=0
        while i<len(line):
            quoted=re.match(r'[「『]([^」』]+)[」』]',line[i:])
            if quoted:
                out.append(quoted.group(1));i+=len(quoted.group(0));continue
            hit=next((t for t in known if line.startswith(t,i)),None)
            if hit:
                out.append(hit);i+=len(hit);continue
            # Opaque script spans, NOT a Japanese morphological analyzer.
            m=re.match(r'[A-Za-z0-9_]+|[一-龯々〆ヵヶ]+|[ぁ-ん]+|[ァ-ヿー]+',line[i:])
            if m:
                span=m.group(0)
                end=len(span)
                # Stop before a known surface beginning within this span.
                for j in range(1,len(span)):
                    if any(line.startswith(t,i+j) for t in known):
                        end=j;break
                out.append(span[:end]);i+=end
            else:i+=1
        return out
    for lineno,line in enumerate(raw.decode("utf-8-sig").splitlines(),1):
        for segno,seg in enumerate(re.split(r"[。！？!?;；]",line),1):
            ts=scan(seg)
            for ix in range(0,len(ts),MAX_TOKENS):
                part=ts[ix:ix+MAX_TOKENS]
                if not part:continue
                location=f"sha256:{sha}:line:{lineno}:segment:{segno}:chunk:{ix//MAX_TOKENS}"
                eid=hashlib.sha256(canonical([scope,location,part,window]).encode()).hexdigest()
                yield dict(id="obs:"+eid,scope=scope,op="observe",split="train",source=location,tokens=part,window=window)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("learn");p.add_argument("--db",required=True);p.add_argument("--events",required=True)
    p=sub.add_parser("status");p.add_argument("--db",required=True)
    p=sub.add_parser("evaluate");p.add_argument("--db",required=True);p.add_argument("--cases",required=True)
    for cmd in ("describe","walk","infer","rules"):
        p=sub.add_parser(cmd);p.add_argument("--db",required=True);p.add_argument("--scope",required=True)
        if cmd!="rules":p.add_argument("term")
        if cmd in ("walk","infer"):p.add_argument("--budget",type=int,default=512)
        if cmd=="walk":
            p.add_argument("--hops",type=int,default=3);p.add_argument("--direction",choices=["in","out","both"],default="both")
    p=sub.add_parser("preview");p.add_argument("kind",choices=["imi","r3","v02"]);p.add_argument("file")
    p=sub.add_parser("legacy-predict");p.add_argument("file");p.add_argument("text")
    p=sub.add_parser("legacy-generate");p.add_argument("file");p.add_argument("--topic",required=True)
    p.add_argument("--form",required=True);p.add_argument("--surface",required=True);p.add_argument("--content",required=True);p.add_argument("--seed",type=int,default=0)
    p=sub.add_parser("stage-text");p.add_argument("file");p.add_argument("--scope",required=True);p.add_argument("--known-terms")
    p.add_argument("--window",type=int,default=2)
    args=parser.parse_args()
    try:
        if args.cmd=="stage-text":
            for event in stage_text(args.file,args.scope,args.known_terms,args.window):print(canonical(event))
            return 0
        if args.cmd=="learn":out=learn(args.db,args.events)
        elif args.cmd in ("preview","legacy-predict","legacy-generate"):
            if args.cmd in ("legacy-predict","legacy-generate"):
                from trainer import imported_model
                m=imported_model(args.file)
                out=m.classify(args.text) if args.cmd=="legacy-predict" else m.generate(args.topic,args.form,args.surface,args.content,args.seed)
            else:
                if args.kind=="imi":g=read_imi(args.file)
                elif args.kind=="r3":g=read_r3_weights(args.file)
                else:
                    from trainer import imported_model
                    g=imported_model(args.file).graph
                out={"mode":"read-only preview; no automatic semantic equivalence",**g.dump()}
        else:
            if not Path(args.db).is_file():raise ValueError("database does not exist")
            engine=load(args.db)
            if args.cmd=="status":out=engine.status()
            elif args.cmd=="evaluate":
                with open(args.cases,encoding="utf-8-sig") as f:
                    out=evaluate_cases(engine,[json.loads(line) for line in f if line.strip()])
            else:
                s=engine.get(args.scope)
                if args.cmd=="describe":out=s.describe(args.term)
                elif args.cmd=="walk":out=s.walk(args.term,args.hops,args.direction,args.budget)
                elif args.cmd=="infer":out=s.infer(args.term,args.budget)
                else:out=[{"premise_relations":list(k[:2]),"output_relation":k[2],**s.rule_stats(k)} for k in sorted(s.rules)]
        print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,TypeError,KeyError,OSError) as ex:
        print("error:",ex,file=sys.stderr);return 2
    return 0
if __name__=="__main__":raise SystemExit(main())
