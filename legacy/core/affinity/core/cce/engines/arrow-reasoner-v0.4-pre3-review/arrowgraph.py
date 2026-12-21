"""A small typed, directed graph. Edges can refer to previous edges."""
from dataclasses import dataclass
from collections import Counter
from chaosgate import State, new_and, info_join, evaluate
import json, sqlite3
from pathlib import Path

@dataclass(frozen=True,order=True)
class Ref:
    kind:str
    key:str
    def __post_init__(self):
        if self.kind not in ("node","edge") or not isinstance(self.key,str) or not self.key:
            raise ValueError("invalid ref")

@dataclass(frozen=True)
class Edge:
    ref:Ref
    source:Ref
    target:Ref
    relation:str
    state:State
    count:int
    provenance:tuple

class Graph:
    def __init__(self):
        self.nodes={}
        self.edges={}
        self.index={}
    def node(self,key,label=None):
        r=Ref("node",key)
        if r in self.nodes:
            if label is not None and self.nodes[r]!=label:raise ValueError("conflicting label")
        else:self.nodes[r]=label if label is not None else key
        return r
    def has(self,r):
        return r in (self.nodes if r.kind=="node" else self.edges)
    def observe(self,source,target,relation,state=State.N,provenance="fixture",count=1):
        if not all(isinstance(r,Ref) and self.has(r) for r in (source,target)):
            raise ValueError("missing endpoint")
        if not isinstance(relation,str) or not relation or not isinstance(provenance,str) or not provenance:
            raise ValueError("relation and provenance required")
        if type(count) is not int or count<0:raise ValueError("count")
        state=State(state)
        key=(source,relation,target)
        if key in self.index:
            r=self.index[key]; prev=self.edges[r]
            # Only combine evidence for the identical typed, directed proposition.
            self.edges[r]=Edge(r,source,target,relation,info_join(prev.state,state),
                               prev.count+count,tuple(sorted(set(prev.provenance)|{provenance})))
        else:
            r=Ref("edge",str(len(self.edges)+1))
            self.index[key]=r
            self.edges[r]=Edge(r,source,target,relation,state,count,(provenance,))
        return r
    def outgoing(self,source,relation=None):
        return sorted((e for e in self.edges.values() if e.source==source and
                       (relation is None or relation==e.relation)),key=lambda e:(-e.count,e.ref.key))
    def direction(self,a,b,relation):
        # 10 forward, 01 backward; independent from truth evidence bits.
        return (2 if (a,relation,b) in self.index else 0)|(1 if (b,relation,a) in self.index else 0)
    def path_consensus(self,refs):
        """Intersection of supplied evidence states, not automatic entailment."""
        if not refs:raise ValueError("empty path")
        edges=[self.edges[r] for r in refs]
        if any(a.target!=b.source for a,b in zip(edges,edges[1:])):
            raise ValueError("disconnected path")
        state=State.B
        for e in edges:state=new_and(state,e.state)
        return state
    def execute_gate(self,name,operands,provenance):
        """Derive a separate result. Only explicitly selected gates are executed."""
        inputs=[self.edges[r] for r in operands]
        result=evaluate(name,[e.state for e in inputs])
        op=self.node("operation:"+str(len(self.nodes))+":"+name,name)
        out=self.node("result:"+op.key)
        for i,e in enumerate(inputs):
            self.observe(e.ref,op,"operand:"+str(i),State.N,provenance)
        return self.observe(op,out,"gate_result",result,provenance)
    def dump(self):
        def ref(r):return [r.kind,r.key]
        return {"nodes":[{"ref":ref(r),"label":v} for r,v in self.nodes.items()],
                "edges":[{"ref":ref(e.ref),"source":ref(e.source),"target":ref(e.target),
                    "relation":e.relation,"state":e.state.name,"count":e.count,
                    "provenance":list(e.provenance)} for e in self.edges.values()]}

def read_imi(path):
    """Read original IMI Core DB without writing or guessing semantics."""
    path=Path(path).resolve()
    g=Graph()
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as db:
        for mid,raw in db.execute("SELECT id,graph FROM meanings ORDER BY id"):
            for src,rel,dst in json.loads(raw):
                a=g.node("imi:"+str(src));b=g.node("imi:"+str(dst))
                g.observe(a,b,"imi:relation:"+str(rel),State.N,"imi:meaning:"+str(mid))
    return g

def read_r3_weights(path):
    """Read the R3 ledger schema as documented by learning.py, never modify it."""
    path=Path(path).resolve()
    counts=Counter()
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as db:
        rows=db.execute("""SELECT payload FROM traces t
        WHERE EXISTS (SELECT 1 FROM reviews r WHERE r.trace_id=t.id AND r.verdict='pass')
        AND NOT EXISTS (SELECT 1 FROM reviews r WHERE r.trace_id=t.id AND r.verdict!='pass')""")
        for (payload,) in rows:
            pts=[tuple(p) for p in json.loads(payload)["path"]]
            if any(len(p)!=2 or any(type(x) is not int or not 0<=x<9 for x in p) for p in pts):
                raise ValueError("invalid R3 coordinate")
            counts.update(zip(pts,pts[1:]))
    g=Graph()
    for (a,b),n in sorted(counts.items()):
        g.observe(g.node("board:%d:%d"%a),g.node("board:%d:%d"%b),
                  "r3:verified_transition",State.N,"r3:ledger",n)
    return g
