"""Independent reviewed-data learner with explicit relation graph and basic text tasks."""
import hashlib,json,math,random,re,sqlite3,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
from arrowgraph import Graph,Ref
from chaosgate import State

AXES={"form":("論文","ポエム","小説","会話","説明"),"surface":("支配","共感"),"content":("支配","共感")}
def profile(surface,content):
    return {("支配","支配"):"支配",("支配","共感"):"疑似支配",
            ("共感","共感"):"共感",("共感","支配"):"疑似共感"}.get((surface,content))
def render(op,end,topic,form):
    return op.replace("{topic}",topic)+("\n" if form=="ポエム" else "")+end
def validate(row):
    if not isinstance(row,dict):raise ValueError("record must be object")
    for k in ("id","source","topic","text"):
        if not isinstance(row.get(k),str) or not row[k].strip():raise ValueError("missing "+k)
    if row.get("split") not in ("train","validation","test"):raise ValueError("split")
    for k,v in AXES.items():
        if k not in row or (row[k] not in v and not (k!="form" and row[k] is None)):raise ValueError(k)
    op,end=row.get("opener"),row.get("outcome")
    if op is not None or end is not None:
        if row["surface"] is None or row["content"] is None:raise ValueError("generation requires both profile labels")
        if not isinstance(op,str) or not isinstance(end,str) or op.count("{topic}")!=1 or not end.strip():
            raise ValueError("invalid annotated fragments")
        if render(op,end,row["topic"],row["form"])!=row["text"]:
            raise ValueError("fragment text mismatch")
    w=row.get("sample_weight",1)
    if type(w) is not int or not 1<=w<=1000:
        raise ValueError("sample_weight must be an integer 1..1000")
    tc=row.get("teacher_confidence")
    if tc is not None and (type(tc) not in (float,int) or not 0<=tc<=1):
        raise ValueError("teacher_confidence must be in [0,1] or null")
    return dict(row)
def read_jsonl(path):
    with open(path,encoding="utf-8") as f:
        return [validate(json.loads(line)) for line in f if line.strip()]
def digest(s):return hashlib.sha256(s.encode("utf-8")).hexdigest()

class Ledger:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        existing={r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if existing-{"arrow_samples","arrow_reviews","arrow_gate_examples"}:
            self.db.close()
            raise ValueError("refuse non-ArrowLab database (IMI/R3 protected)")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""CREATE TABLE IF NOT EXISTS arrow_samples(
          key TEXT PRIMARY KEY, payload TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS arrow_reviews(
          key TEXT REFERENCES arrow_samples(key), reviewer TEXT, verdict TEXT, evidence TEXT,
          UNIQUE(key,reviewer,verdict,evidence));
          CREATE TABLE IF NOT EXISTS arrow_gate_examples(
          relation TEXT, inputs TEXT, output TEXT, reviewer TEXT, evidence TEXT,
          UNIQUE(relation,inputs,output,reviewer,evidence));""")
    def close(self):self.db.close()
    def record(self,row):
        row=validate(row)
        if row["split"]!="train":raise ValueError("test data may not enter training ledger")
        raw=json.dumps(row,ensure_ascii=False,sort_keys=True)
        key=digest(raw)
        with self.db:self.db.execute("INSERT OR IGNORE INTO arrow_samples VALUES (?,?)",(key,raw))
        return key
    def review(self,key,reviewer,verdict,evidence):
        if verdict not in ("pass","fail","unknown") or not all(isinstance(x,str) and x.strip() for x in (reviewer,evidence)):
            raise ValueError("reviewer/verdict/evidence")
        with self.db:self.db.execute("INSERT OR IGNORE INTO arrow_reviews VALUES (?,?,?,?)",(key,reviewer,verdict,evidence))
    def accepted(self):
        rows=self.db.execute("""SELECT key,payload FROM arrow_samples s WHERE
         EXISTS(SELECT 1 FROM arrow_reviews r WHERE r.key=s.key AND r.verdict='pass') AND
         NOT EXISTS(SELECT 1 FROM arrow_reviews r WHERE r.key=s.key AND r.verdict!='pass')
         ORDER BY key""")
        return [(k,json.loads(r)) for k,r in rows]
    def gate_example(self,relation,inputs,output,reviewer,evidence):
        from chaosgate import State
        if not all(isinstance(x,str) and x.strip() for x in (relation,reviewer,evidence)):
            raise ValueError("relation, reviewer, evidence required")
        inputs=tuple(State[x].name for x in inputs)
        output=State[output].name
        if len(inputs) not in (1,2):raise ValueError("arity")
        with self.db:self.db.execute("INSERT OR IGNORE INTO arrow_gate_examples VALUES (?,?,?,?,?)",
            (relation,json.dumps(inputs),output,reviewer,evidence))
    def gate_fit(self,relation,arity):
        from chaosgate import State,RAW,gate_candidates
        if arity not in (1,2):raise ValueError("arity")
        rows=self.db.execute("SELECT DISTINCT inputs,output FROM arrow_gate_examples WHERE relation=?",(relation,))
        examples=[(tuple(State[x] for x in json.loads(i)),State[o]) for i,o in rows]
        return gate_candidates([(i,o) for i,o in examples if len(i)==arity],
            RAW if arity==1 else ("New_And","Info_Join_EXPERIMENT"))
    def status(self):
        return {"registered":self.db.execute("SELECT count(*) FROM arrow_samples").fetchone()[0],
                "accepted":len(self.accepted())}

def features(text):
    s=unicodedata.normalize("NFKC",text).casefold()
    s=re.sub(r"\s+","",s)
    return Counter(s[i:i+k] for k in (2,3) for i in range(len(s)-k+1))

class Classifier:
    """Bag of character n-grams. Explicit count-learning baseline, not a deep LLM."""
    def __init__(self,labels):
        self.labels=labels;self.docs=Counter();self.freq=defaultdict(Counter);self.vocab=set()
    def add(self,text,label,weight=1):
        if label not in self.labels:raise ValueError("label")
        f=features(text)
        self.docs[label]+=weight;self.freq[label].update({k:v*weight for k,v in f.items()});self.vocab.update(f)
    def predict(self,text):
        f=features(text);f={k:v for k,v in f.items() if k in self.vocab}
        active=[l for l in self.labels if self.docs[l]]
        if not f or len(active)<2:return {"label":None,"scores":{},"matched_features":len(f)}
        scores={}
        for l in active:
            denom=sum(self.freq[l].values())+len(self.vocab)
            scores[l]=math.log(self.docs[l]/sum(self.docs.values()))+sum(v*math.log((1+self.freq[l][k])/denom) for k,v in f.items())
        ordered=sorted(scores,key=scores.get,reverse=True)
        label=None if abs(scores[ordered[0]]-scores[ordered[1]])<1e-9 else ordered[0]
        return {"label":label,"scores":{k:round(v,4) for k,v in scores.items()},"matched_features":len(f)}

class Model:
    def __init__(self,accepted):
        self.graph=Graph();self.classifiers={a:Classifier(v) for a,v in AXES.items()}
        self.rows=[];self.fragments=set();self.training_hashes=set();self.training_topics=set()
        self.slot_classifiers={a:Classifier(AXES[a]) for a in ("surface","content")}
        # Deduplicate identical text + annotation + templates independent of source ID.
        seen=set()
        for key,row in accepted:
            row=validate(row)
            if row["split"]!="train":raise ValueError("test leakage")
            uniq=tuple(row.get(k) for k in ("text","form","surface","content","opener","outcome"))
            if uniq in seen:continue
            seen.add(uniq);self.rows.append(row)
            w=row.get("sample_weight",1)
            self.training_hashes.add(digest(row["text"]));self.training_topics.add(row["topic"])
            for a,c in self.classifiers.items():
                if row[a] is not None:c.add(row["text"],row[a],w)
            if row.get("opener") is None:continue
            self.slot_classifiers["surface"].add(row["opener"].replace("{topic}",row["topic"]),row["surface"],w)
            self.slot_classifiers["content"].add(row["outcome"],row["content"],w)
            f,s,c=row["form"],row["surface"],row["content"]
            frame=self.graph.node("profile:"+f+":"+s+":"+c)
            start=self.graph.node("slot:opener:"+f+":"+s)
            stop=self.graph.node("slot:outcome:"+f+":"+c)
            self.graph.observe(frame,start,"select_opener",State.N,key,w)
            self.graph.observe(frame,stop,"select_outcome",State.N,key,w)
            for slot,name,frag in ((start,"opener",row["opener"]),(stop,"outcome",row["outcome"])):
                ref=self.graph.node("fragment:"+name+":"+digest(frag),frag)
                # Label T = reviewed positive evidence of this observed structural link.
                self.graph.observe(slot,ref,"observed_fragment",State.T,key,w)
            self.fragments.add((row["opener"],row["outcome"],f,s,c))
    def classify(self,text,mode="whole"):
        if mode not in ("whole","slots"):raise ValueError("classification mode")
        preds={a:c.predict(text) for a,c in self.classifiers.items()}
        if mode=="slots":
            # Prospective heuristic: first sentence/line vs remainder. Does not know intent.
            split=re.split(r"(?<=[。！？])\s*|\n+",text.strip(),maxsplit=1)
            if len(split)==2 and all(x.strip() for x in split):
                for a,part in zip(("surface","content"),split):
                    p=self.slot_classifiers[a].predict(part)
                    if p["matched_features"]:preds[a]=p
        s,c=preds["surface"]["label"],preds["content"]["label"]
        return {"profile":profile(s,c) if s and c else None,"axes":preds}
    def generate(self,topic,form,surface,content,seed=0):
        if not isinstance(topic,str) or not topic.strip():raise ValueError("topic required")
        frame=Ref("node","profile:"+form+":"+surface+":"+content)
        start=self.graph.outgoing(frame,"select_opener")
        stop=self.graph.outgoing(frame,"select_outcome")
        if not start or not stop:raise ValueError("unlearned profile/form")
        aa=self.graph.outgoing(start[0].target,"observed_fragment")
        bb=self.graph.outgoing(stop[0].target,"observed_fragment")
        combinations=[(a,b) for a in aa for b in bb]
        novel=[(a,b) for a,b in combinations if
               (self.graph.nodes[a.target],self.graph.nodes[b.target],form,surface,content) not in self.fragments]
        pool=novel or combinations
        a,b=random.Random(seed).choices(pool,weights=[a.count*b.count for a,b in pool],k=1)[0]
        op,end=self.graph.nodes[a.target],self.graph.nodes[b.target]
        return {"text":render(op,end,topic,form),"profile":profile(surface,content),"form":form,
                "novel_fragment_pair":bool(novel),"exact_training_text":digest(render(op,end,topic,form)) in self.training_hashes,
                "trace":{"opener_edges":[start[0].ref.key,a.ref.key],
                         "outcome_edges":[stop[0].ref.key,b.ref.key],
                         "counts":[a.count,b.count],"source_keys":[list(a.provenance),list(b.provenance)]}}
    def evaluate(self,rows,mode="whole",split="test"):
        if split not in ("validation","test"):raise ValueError("evaluation split")
        rows=list(rows);seen_text=self.training_hashes;seen_topics=self.training_topics
        if any(r["split"]!=split or digest(r["text"]) in seen_text or r["topic"] in seen_topics for r in rows):
            raise ValueError("test leakage: split, topic or exact text overlaps training")
        hits=Counter();denoms=Counter();conf=defaultdict(Counter);details=[]
        for r in rows:
            p=self.classify(r["text"],mode); actual=profile(r["surface"],r["content"])
            for a in AXES:
                if r[a] is not None:
                    denoms[a]+=1
                    hits[a]+=p["axes"][a]["label"]==r[a]
            if actual is not None:
                denoms["profile"]+=1
                hits["profile"]+=p["profile"]==actual
                conf[actual][p["profile"] or "不明"]+=1
            details.append({"id":r["id"],"topic":r["topic"],"actual":actual,"predicted":p["profile"],
                            "form":r["form"],"predicted_form":p["axes"]["form"]["label"]})
        return {"train":len(self.rows),"test":len(rows),"hits":dict(hits),"evaluated":dict(denoms),
                "confusion":{k:dict(v) for k,v in conf.items()},"details":details}
