"""CCE v0.4 experiment: explicit perspective, ID, and reviewed evidence."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path
from reasoner import Engine, canonical, need, relation, load, learn

SCHEMA = "cce-v1"
def ident(x): return need(x, "id", 160)
def words(xs, name):
    if not isinstance(xs,list): raise ValueError(name+" must be list")
    return [need(x,name,160) for x in xs]
def scope(context, perspective):
    # Collision-free scope, not a concatenated ambiguous label.
    return "cce:"+canonical([ident(context),ident(perspective)])
def eid(*parts):
    return "cce:"+hashlib.sha256(canonical(parts).encode()).hexdigest()

class CCE:
    def __init__(self, doc):
        if not isinstance(doc,dict) or doc.get("schema")!=SCHEMA:
            raise ValueError("expected cce-v1")
        self.context=ident(doc.get("context"))
        self.nodes={}; self.edges={}; self.reviews=[]; self.rules=[]
        for n in doc["nodes"]:
            i=ident(n["id"])
            if i in self.nodes:raise ValueError("duplicate concept id")
            n=dict(n)
            need(n["name"],"name")
            need(n.get("type","concept"),"type")
            for k in ("perspectives","directions","particles"):
                n[k]=words(n.get(k,[]),k)
            bs=n.get("boundaries",[])
            if not isinstance(bs,list) or any(not isinstance(b,list) or len(b)!=2 for b in bs):
                raise ValueError("boundary must be pair")
            n["boundaries"]=[words(b,"boundary") for b in bs]
            self.nodes[i]=n
        for e in doc["edges"]:
            i=ident(e["id"])
            if i in self.edges:raise ValueError("duplicate edge id")
            a,b,p,r=(ident(e[k]) for k in ("source","target","perspective","relation"))
            relation(r)
            if a not in self.nodes or b not in self.nodes:raise ValueError("unknown endpoint")
            if p not in self.nodes[a]["perspectives"]:raise ValueError("undeclared perspective")
            w=e.get("weight")
            if type(w) not in (int,float) or not math.isfinite(w) or not 0<=w<=1:
                raise ValueError("weight must be finite within 0..1")
            need(e.get("source_ref"),"source_ref",8192)
            if any((x["source"],x["target"],x["perspective"],x["relation"])==(a,b,p,r) for x in self.edges.values()):
                raise ValueError("duplicate semantic edge; append evidence reviews instead")
            self.edges[i]=dict(e)
        ids=set()
        for v in doc.get("reviews",[]):
            i=ident(v["id"])
            if i in ids:raise ValueError("duplicate review id")
            ids.add(i)
            if v["edge"] not in self.edges or v["state"] not in ("T","F","B","N"):
                raise ValueError("invalid review")
            self._review(v)
            self.reviews.append(dict(v))
        for v in doc.get("rules",[]):
            i=ident(v["id"])
            if i in ids:raise ValueError("duplicate review id")
            ids.add(i);self._review(v)
            rs=v["edges"]
            if not isinstance(rs,list) or len(rs)!=2 or any(x not in self.edges for x in rs):
                raise ValueError("need two known edge IDs")
            a,b=(self.edges[x] for x in rs)
            if a["target"]!=b["source"] or a["perspective"]!=b["perspective"]:
                raise ValueError("disconnected or cross-perspective rule")
            relation(v["output"])
            if v["verdict"] not in ("pass","fail"):raise ValueError("invalid verdict")
            self.rules.append(dict(v))
        self.doc=doc
    @staticmethod
    def _review(v):
        if v.get("split")!="train":raise ValueError("only explicit train reviews admitted")
        need(v.get("reviewer"),"reviewer"); need(v.get("evidence"),"evidence",8192)
    def events(self):
        def event(key,p,op,**kw):
            return dict(id=eid(self.context,key),scope=scope(self.context,p),split="train",op=op,**kw)
        # Original weights remain metadata, not Boolean evidence and not learned means.
        for n in self.nodes.values():
            for p in n["perspectives"]:
                yield event(["node",n["id"],p],p,"declare",term=n["id"])
        # First apply reviewed premises in declared order; rules are evaluated
        # against final premise states, rejecting contradictory training paths.
        for v in self.reviews:
            e=self.edges[v["edge"]];p=e["perspective"]
            yield event(["review",v["id"]],p,"assert",source=e["source"],target=e["target"],
                        relation=e["relation"],state=v["state"],reviewer=v["reviewer"],
                        evidence=canonical([e["id"],e["source_ref"],v["evidence"]]))
        for v in self.rules:
            a,b=(self.edges[x] for x in v["edges"]);p=a["perspective"]
            yield event(["rule",v["id"]],p,"rule_review",path=[a["source"],a["target"],b["target"]],
                        relations=[a["relation"],b["relation"]],output=v["output"],
                        verdict=v["verdict"],reviewer=v["reviewer"],evidence=v["evidence"])
    def engine(self):
        return Engine(self.events())
    def view(self,i,p,engine=None):
        if i not in self.nodes:raise ValueError("unknown concept id")
        m=engine if engine is not None else self.engine()
        s=m.get(scope(self.context,p))
        result=[]
        for e in self.edges.values():
            if e["source"]!=i or e["perspective"]!=p:continue
            actual=s.edge(i,e["relation"],e["target"])
            result.append({**e,"state":actual.state.name if actual else "N",
                           "event_ids":list(actual.provenance) if actual else [],
                           "source_name":self.nodes[i]["name"],"target_name":self.nodes[e["target"]]["name"]})
        return {"context":self.context,"perspective":p,"concept":self.nodes[i],"edges":result}
    def say(self,i,p,engine=None):
        v=self.view(i,p,engine);out=[]
        for e in v["edges"]:
            a,b,r=e["source_name"],e["target_name"],e["relation"]
            # No invented preference/importance, no unreviewed claim.
            templates={
                "used_for":f"{a}は{b}のために使われる",
                "is_a":f"{a}は{b}の一種である",
                "part_of":f"{a}は{b}の一部である",
                "opposite":f"{a}と{b}は対立関係にある",
                "causes":f"{a}は{b}を引き起こす",
                "similar":f"{a}は{b}に似ている",
                "changes_to":f"{a}は{b}に変化する",
            }
            base=templates.get(r,f"{a}と{b}の関係：{r}")
            state=e["state"]
            prefix={"T":"教師レビューで支持","N":"未確認の候補","F":"否定の根拠あり","B":"支持と否定が併存"}[state]
            out.append({"edge_id":e["id"],"state":state,"text":f"{p}の視点（{prefix}）：{base}。",
                        "source_id":e["source"],"target_id":e["target"],"relation":r,
                        "particle_slots":v["concept"]["particles"],"direction_slots":v["concept"]["directions"]})
        return out
    def infer(self,i,p,engine=None):
        if i not in self.nodes:raise ValueError("unknown concept id")
        m=engine if engine is not None else self.engine()
        report=m.get(scope(self.context,p)).infer(i)
        for c in report["candidates"]:
            c["names"]={k:self.nodes.get(c[k],{}).get("name",c[k]) for k in ("source","target","via")}
        return {"context":self.context,"perspective":p,**report}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concepts",required=True)
    sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("check")
    sub.add_parser("events")
    p=sub.add_parser("learn");p.add_argument("--db",required=True)
    for cmd in ("view","say","infer"):
        p=sub.add_parser(cmd);p.add_argument("id");p.add_argument("--perspective",required=True);p.add_argument("--db")
    a=ap.parse_args()
    try:
        c=CCE(json.loads(Path(a.concepts).read_text(encoding="utf-8")))
        if a.command=="events":
            c.engine()
            for e in c.events():print(canonical(e))
            return 0
        if a.command=="check":out={"nodes":len(c.nodes),"edges":len(c.edges),"reviewed_events":c.engine().status(),"notice":"schema and replay validation only"}
        elif a.command=="learn":
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/"events.jsonl"
                path.write_text("".join(canonical(e)+"\n" for e in c.events()),encoding="utf-8")
                out=learn(a.db,path)
        else:
            if a.db and not Path(a.db).is_file():raise ValueError("database not found")
            m=load(a.db) if a.db else None
            out=getattr(c,a.command)(a.id,a.perspective,m)
        print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
        return 0
    except (ValueError,TypeError,KeyError,OSError) as e:
        print("error:",e,file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
