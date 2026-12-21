"""Arrow Trainer v0.2. Reproducible, CPU-only reviewed-data experiments."""
from __future__ import annotations
import hashlib, json, os, random, re, tempfile, unicodedata, fcntl
from pathlib import Path
from collections import Counter
from learner import Ledger, Model, Classifier, AXES, validate, digest
from arrowgraph import Graph, Ref, Edge
from chaosgate import RAW, State

VERSION="0.2.0"
SCHEMA="arrow-dataset-v1"
SPLITS=("train","validation","test")
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
def atomic(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix=".tmp-",delete=False) as f:
        tmp=Path(f.name);f.write(data.encode("utf-8") if isinstance(data,str) else data)
        f.flush();os.fsync(f.fileno())
    try:os.replace(tmp,p)
    finally:
        if tmp.exists():tmp.unlink()
def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def jsonlines(p):
    rows=[]
    for n,l in enumerate(Path(p).read_text(encoding="utf-8-sig").splitlines(),1):
        if l.strip():
            try:rows.append(json.loads(l))
            except json.JSONDecodeError as e:raise ValueError(f"{p}:{n}: invalid JSON") from e
    return rows
def lines(rows):return "".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows)
def normalized_text(s):return re.sub(r"\s+","",unicodedata.normalize("NFKC",s)).casefold()
def dataset_rows(path):
    rows=[];ids=set();texts=set();docs={};topics={}
    for r in jsonlines(path):
        r=validate(r); i=r["id"]
        doc=r.get("document_id")
        if not isinstance(doc,str) or not doc.strip():raise ValueError(f"{i}: document_id required")
        if i in ids:raise ValueError(f"duplicate id: {i}")
        key=digest(normalized_text(r["text"]))
        if key in texts:raise ValueError(f"duplicate normalized text: {i}")
        ids.add(i);texts.add(key)
        for value,groups,name in ((doc,docs,"document"),(r["topic"],topics,"topic")):
            prev=groups.setdefault(value,r["split"])
            if prev!=r["split"]:raise ValueError(f"{name} split leakage: {value}")
        # No conversion of teacher confidence into training weight.
        r.setdefault("sample_weight",1)
        for k in ("teacher_id","teacher_type","annotation_evidence"):
            if k in r and not isinstance(r[k],str):raise ValueError(f"{i}: {k}")
        rows.append(r)
    if not rows:raise ValueError("empty dataset")
    return rows

def prepare(data,out):
    out=Path(out)
    if out.exists():raise ValueError("prepare destination already exists")
    rows=dataset_rows(data)
    counts=Counter(r["split"] for r in rows)
    if not counts["train"]:raise ValueError("no train rows")
    out.mkdir(parents=True)
    atomic(out/"dataset.jsonl",lines(rows))
    meta={"schema":SCHEMA,"source_sha256":filehash(data),"dataset_sha256":filehash(out/"dataset.jsonl"),
          "counts":{s:counts[s] for s in SPLITS},"annotation":"external inputs; no automatic labels or approval"}
    atomic(out/"manifest.json",dump(meta));return meta
def load_prepared(path):
    p=Path(path);meta=read_json(p/"manifest.json")
    if meta.get("schema")!=SCHEMA or filehash(p/"dataset.jsonl")!=meta.get("dataset_sha256"):
        raise ValueError("prepared dataset hash/schema mismatch")
    rows=dataset_rows(p/"dataset.jsonl")
    return rows,meta

def review_rows(path,valid_ids,dataset_sha):
    found=[]
    for r in jsonlines(path):
        if not isinstance(r,dict) or r.get("dataset_sha256")!=dataset_sha or r.get("id") not in valid_ids:
            raise ValueError("review refers to wrong dataset or non-training row")
        if r.get("verdict") not in ("pass","fail","unknown") or not all(isinstance(r.get(k),str) and r[k].strip() for k in ("reviewer","evidence")):
            raise ValueError("invalid review")
        found.append(r)
    return found

def review(dataset,reviewfile,ids,all_train,reviewer,verdict,evidence):
    rows,meta=load_prepared(dataset);valid={r["id"] for r in rows if r["split"]=="train"}
    if not all(isinstance(x,str) and x.strip() for x in (reviewer,evidence)):raise ValueError("review proof required")
    target=sorted(valid if all_train else set(ids))
    if not target or set(target)-valid:raise ValueError("unknown/no training ids")
    p=Path(reviewfile);old=review_rows(p,valid,meta["dataset_sha256"]) if p.exists() else []
    new=[{"dataset_sha256":meta["dataset_sha256"],"id":i,"reviewer":reviewer,"verdict":verdict,"evidence":evidence} for i in target]
    dedup={json.dumps(r,ensure_ascii=False,sort_keys=True):r for r in old+new}
    atomic(p,lines(dedup.values()))
    return {"review_events":len(dedup),"reviewed_now":len(target),"verdict":verdict}

def admitted(rows,reviews):
    rev={}
    for r in reviews:rev.setdefault(r["id"],[]).append(r)
    return [r for r in rows if r["split"]=="train" and rev.get(r["id"]) and all(x["verdict"]=="pass" for x in rev[r["id"]])],rev

def resolve_config(config_path):
    p=Path(config_path).resolve();cfg=read_json(p)
    for k in ("dataset","reviews","output_dir"):
        if not isinstance(cfg.get(k),str) or not cfg[k]:raise ValueError("missing config "+k)
        cfg[k]=str((p.parent/cfg[k]).resolve())
    for k,default,lo,hi in (("seed",42,0,2**32-1),("checkpoint_every",25,1,1000000)):
        v=cfg.setdefault(k,default)
        if type(v) is not int or not lo<=v<=hi:raise ValueError("invalid config "+k)
    cfg["trainer_version"]=VERSION;return cfg

def atomic_copy(src,dst):atomic(dst,Path(src).read_bytes())

def start_run(cfg):
    run=Path(cfg["output_dir"])
    rows,meta=load_prepared(cfg["dataset"])
    valid={r["id"] for r in rows if r["split"]=="train"}
    reviews=review_rows(cfg["reviews"],valid,meta["dataset_sha256"])
    good,_=admitted(rows,reviews)
    if not good:raise ValueError("no accepted training rows; review is required")
    if run.exists():raise ValueError("run already exists; use resume or new output_dir")
    run.mkdir(parents=True)
    (run/"input").mkdir();(run/"checkpoints").mkdir()
    atomic_copy(Path(cfg["dataset"])/"dataset.jsonl",run/"input/dataset.jsonl")
    atomic_copy(Path(cfg["dataset"])/"manifest.json",run/"input/manifest.json")
    atomic_copy(cfg["reviews"],run/"input/reviews.jsonl")
    random.Random(cfg["seed"]).shuffle(good)
    state={"schema":"arrow-run-v1","trainer_version":VERSION,"config":cfg,
           "dataset_sha256":meta["dataset_sha256"],"reviews_sha256":filehash(run/"input/reviews.jsonl"),
           "order":[r["id"] for r in good],"train_total":len(valid),"accepted_total":len(good)}
    atomic(run/"run.json",dump(state))
    return run

def load_run(run):
    run=Path(run).resolve();state=read_json(run/"run.json")
    if state.get("schema")!="arrow-run-v1" or state.get("trainer_version")!=VERSION:raise ValueError("run version mismatch")
    rows,meta=load_prepared(run/"input")
    if meta["dataset_sha256"]!=state["dataset_sha256"] or filehash(run/"input/reviews.jsonl")!=state["reviews_sha256"]:
        raise ValueError("run snapshot hash mismatch")
    valid={r["id"] for r in rows if r["split"]=="train"}
    reviews=review_rows(run/"input/reviews.jsonl",valid,state["dataset_sha256"])
    good,rev=admitted(rows,reviews);byid={r["id"]:r for r in good}
    expected=list(good);random.Random(state["config"]["seed"]).shuffle(expected)
    if [r["id"] for r in expected]!=state["order"]:raise ValueError("run order mismatch")
    ordered=[byid[i] for i in state["order"]]
    return run,state,rows,ordered,rev

def latest(run,state):
    p=run/"latest.json"
    if not p.exists():return 0,None
    meta=read_json(p);step=meta.get("step")
    if type(step) is not int or not 1<=step<=len(state["order"]):raise ValueError("invalid checkpoint step")
    expected=f"checkpoints/step-{step:08d}.sqlite3"
    if meta.get("database")!=expected:raise ValueError("invalid checkpoint path")
    db=run/expected
    if filehash(db)!=meta.get("database_sha256"):raise ValueError("checkpoint hash mismatch")
    if meta.get("dataset_sha256")!=state["dataset_sha256"] or meta.get("reviews_sha256")!=state["reviews_sha256"]:
        raise ValueError("checkpoint input mismatch")
    return step,db

def checkpoint(run,state,ordered,rev,step):
    path=run/f"checkpoints/step-{step:08d}.sqlite3"
    # Snapshot constructed from immutable prefix; no incremental frequency double counting.
    # Replace only an orphan at the same, not-yet-committed step.
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".building-",suffix=".sqlite3");os.close(fd)
    try:
        l=Ledger(tmp)
        try:
            for r in ordered[:step]:
                k=l.record(r)
                for v in rev[r["id"]]:l.review(k,v["reviewer"],v["verdict"],v["evidence"])
            m=Model(l.accepted())
            metrics={"learned_samples":len(m.rows),"weighted_units":sum(r["sample_weight"] for r in m.rows),
                     "nodes":len(m.graph.nodes),"edges":len(m.graph.edges)}
        finally:l.close()
        os.replace(tmp,path)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
    meta={"step":step,"total":len(ordered),"database":str(path.relative_to(run)),
          "database_sha256":filehash(path),"dataset_sha256":state["dataset_sha256"],
          "reviews_sha256":state["reviews_sha256"],"metrics":metrics}
    atomic(run/f"checkpoints/step-{step:08d}.json",dump(meta))
    atomic(run/"latest.json",dump(meta))
    # Logs are derived from immutable per-checkpoint metadata (no duplicate append).
    log=[read_json(p) for p in sorted((run/"checkpoints").glob("step-*.json")) if int(p.stem[5:])<=step]
    atomic(run/"metrics.jsonl",lines(log))
    return meta

def advance(run,max_samples=None):
    run=Path(run).resolve()
    if not (run/"run.json").is_file():raise ValueError("run.json missing")
    with (run/".training.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:raise ValueError("another training process active") from e
        return _advance_locked(run,max_samples)

def _advance_locked(run,max_samples=None):
    run,state,rows,ordered,rev=load_run(run)
    step,_=latest(run,state)
    if max_samples is not None and (type(max_samples) is not int or max_samples<1):
        raise ValueError("max_samples must be positive")
    end=min(len(ordered),step+max_samples) if max_samples is not None else len(ordered)
    interval=state["config"]["checkpoint_every"]
    while step<end:
        step=min(end,step+interval)
        meta=checkpoint(run,state,ordered,rev,step)
        print(f"checkpoint {step}/{len(ordered)}; edges={meta['metrics']['edges']}",flush=True)
    return {"run":str(run),"step":step,"total":len(ordered),"complete":step==len(ordered)}

def run_model(run):
    run,state,rows,ordered,rev=load_run(run)
    step,db=latest(run,state)
    if not db:raise ValueError("no checkpoint; train or resume")
    # Never open the hashed checkpoint with a writer. Model reads only.
    import sqlite3
    conn=sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)
    l=Ledger.__new__(Ledger);l.db=conn
    try:m=Model(l.accepted())
    finally:l.close()
    return m,rows,state,step,db

def evaluate(run,split,mode):
    m,rows,state,step,_=run_model(run)
    subset=[r for r in rows if r["split"]==split]
    if not subset:raise ValueError("empty evaluation split")
    res=m.evaluate(subset,mode,split)
    n=res["test"]
    conf=res["confusion"];labels=("支配","疑似支配","共感","疑似共感")
    f1=[]
    for label in labels:
        tp=conf.get(label,{}).get(label,0);fp=sum(conf.get(k,{}).get(label,0) for k in labels if k!=label)
        fn=sum(conf.get(label,{}).values())-tp
        if 2*tp+fp+fn:f1.append(2*tp/(2*tp+fp+fn))
    res.update({"examples":n,"split":split,"checkpoint_step":step,"mode":mode,
        "accuracy":{k:v/res["evaluated"][k] for k,v in res["hits"].items() if res["evaluated"].get(k)},"macro_f1_observed":sum(f1)/len(f1) if f1 else None,
        "abstained":sum(c.get("不明",0) for c in conf.values())})
    return res

def export_model(run,out):
    m,_,state,step,db=run_model(run)
    def pack(c):return {"labels":list(c.labels),"docs":dict(c.docs),
       "freq":{k:dict(v) for k,v in c.freq.items()}}
    model={"schema":"arrow-inference-v1","trainer_version":VERSION,"step":step,
           "dataset_sha256":state["dataset_sha256"],"classifiers":{k:pack(v) for k,v in m.classifiers.items()},
           "slot_classifiers":{k:pack(v) for k,v in m.slot_classifiers.items()},
           "graph":m.graph.dump(),"fragments":sorted(m.fragments),
           "training_hashes":sorted(m.training_hashes),
           "notice":"PRIVATE: learned ngrams/fragments can contain training content; not automatically distributable"}
    out=Path(out)
    if out.exists():raise ValueError("export destination exists")
    atomic(out,dump(model))
    return {"path":str(out),"sha256":filehash(out),"step":step}

def imported_model(path):
    raw=read_json(path)
    if raw.get("schema")!="arrow-inference-v1" or raw.get("trainer_version")!=VERSION:raise ValueError("model format/version mismatch")
    def unpack(d,expected):
        if tuple(d["labels"])!=tuple(expected):raise ValueError("label mismatch")
        c=Classifier(tuple(expected))
        c.docs.update(d["docs"])
        for label,counts in d["freq"].items():
            if label not in expected or any(type(n) is not int or n<0 for n in counts.values()):raise ValueError("invalid counts")
            c.freq[label].update(counts);c.vocab.update(counts)
        return c
    m=Model([])
    m.classifiers={k:unpack(raw["classifiers"][k],v) for k,v in AXES.items()}
    m.slot_classifiers={k:unpack(raw["slot_classifiers"][k],AXES[k]) for k in ("surface","content")}
    g=Graph()
    def ref(x):return Ref(*x)
    for n in raw["graph"]["nodes"]:
        r=ref(n["ref"])
        if r.kind!="node":raise ValueError("invalid graph node")
        g.node(r.key,n["label"])
    for e in raw["graph"]["edges"]:
        r,a,b=ref(e["ref"]),ref(e["source"]),ref(e["target"])
        if r.kind!="edge" or not g.has(a) or not g.has(b) or r in g.edges:raise ValueError("invalid graph edge")
        if type(e["count"]) is not int or e["count"]<0:raise ValueError("invalid graph count")
        key=(a,e["relation"],b)
        if key in g.index:raise ValueError("duplicate graph edge")
        g.edges[r]=Edge(r,a,b,e["relation"],State[e["state"]],e["count"],tuple(e["provenance"]))
        g.index[key]=r
    m.graph=g;m.fragments={tuple(x) for x in raw["fragments"]};m.training_hashes=set(raw["training_hashes"])
    return m
