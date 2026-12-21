"""Open-form lexical exploration for the native model, with append-only provenance.
No built-in dictionary, answer table, translation model, or automatic truth promotion.
"""
from __future__ import annotations
import contextlib
import json
import math
import secrets
import sqlite3
import time
import unicodedata
import uuid
from pathlib import Path
import numpy as np

AXES = ("form", "meaning", "grammar", "communication")
VERDICTS = ("support", "oppose", "unknown")

def uid():
    return uuid.uuid4().hex

def checked(text, label):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("empty "+label)
    if any(unicodedata.category(c) in ("Cc","Cs") and c not in "\n\t" for c in text):
        raise ValueError("invalid control character in "+label)
    return text.strip()

class Ledger:
    """Events are immutable. A concept has its own identity, not a key derived from words."""
    def __init__(self, state):
        self.path=Path(state)/"lexicon.sqlite3"
    @contextlib.contextmanager
    def db(self):
        self.path.parent.mkdir(exist_ok=True)
        con=sqlite3.connect(self.path,timeout=30)
        try:
            con.execute("""CREATE TABLE IF NOT EXISTS ledger(
              seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
              created REAL NOT NULL)""")
            with con:
                yield con
        finally:
            con.close()
    def append(self,kind,**data):
        with self.db() as con:
            con.execute("INSERT INTO ledger(kind,payload,created) VALUES(?,?,?)",
                (kind,json.dumps(data,ensure_ascii=False,allow_nan=False),time.time()))
    def read(self):
        if not self.path.exists():
            return {},{},[]
        concepts,candidates,attempts={},{},[]
        with self.db() as con:
            rows=con.execute("SELECT kind,payload,created FROM ledger ORDER BY seq").fetchall()
        for kind,payload,when in rows:
            row=json.loads(payload);row["time"]=when
            if kind=="concept":
                concepts[row["id"]]=row
            elif kind=="candidate":
                candidates[row["id"]]={**row,"status":"provisional","reviews":[],"scores":[],"decisions":[]}
            elif kind=="attempt":
                attempts.append(row)
            elif kind=="score":
                candidates[row["candidate"]]["scores"].append(row)
            elif kind=="evidence":
                candidates[row["candidate"]]["reviews"].append(row)
            elif kind=="decision":
                c=candidates[row["candidate"]]
                c["decisions"].append(row);c["status"]=row["status"]
        return concepts,candidates,attempts
    def concept(self,meaning,lang):
        k=uid()
        self.append("concept",id=k,meaning=checked(meaning,"meaning"),
                    requested_language=checked(lang,"requested language"))
        return k
    def resolve(self,key,table):
        matches=[k for k in table if k.startswith(key)] if key else []
        if len(matches)!=1:
            raise ValueError("ID not found or ambiguous: "+key)
        return matches[0]
    def candidate(self,concept,surface,origin,lang,parent=None,raw=None,round_no=None):
        k=uid()
        self.append("candidate",id=k,concept=concept,surface=valid_surface(surface),
                    origin=origin,requested_language=lang,parent=parent,
                    raw=raw,round=round_no)
        return k
    def adopted(self):
        concepts,candidates,_=self.read()
        return [(concepts[c["concept"]]["meaning"],c["surface"])
                for c in candidates.values() if c["status"]=="adopted"]
    def counts(self):
        co,ca,_=self.read()
        return len(co),len(ca),sum(c["status"]=="adopted" for c in ca.values())

def valid_surface(text):
    # No script/language whitelist, no predefined answer or tokenizer restriction.
    # Reject malformed text; preserve original Unicode spelling, do not normalize.
    text=checked(text,"surface")
    if "\ufffd" in text or "\n" in text or "\t" in text:
        raise ValueError("malformed or multiline surface")
    if not all(c.isprintable() or unicodedata.category(c)=="Cf" for c in text):
        raise ValueError("unprintable surface")
    if not any(unicodedata.category(c)[0] in "LNS" for c in text):
        raise ValueError("not a lexical expression")
    return text

def surfaces(raw):
    # Extract only actual generated substrings, without a script whitelist.
    # Keep the raw attempt. Punctuation/invalid bytes may delimit a lexical form.
    # No language-specific segmentation or normalization: CJK/other forms stay intact.
    found=[]
    for line in raw.splitlines():
        run=[]
        for i,c in enumerate(line+" "):
            cat=unicodedata.category(c)
            join=c in ("'","’","-","‐","‑") and bool(run) and i+1<len(line) and unicodedata.category(line[i+1])[0] in "LMNS"
            if c!="\ufffd" and (cat[0] in "LMNS" or cat=="Cf" or join):
                run.append(c)
            else:
                if run:
                    part="".join(run)
                    try: found.append(valid_surface(part))
                    except ValueError: pass
                    run=[]
        # Accept whole multiword expressions only when there are no formatting
        # or other punctuation boundaries, apart from common internal joiners.
        clean=line.strip()
        if " " in clean and all(c!="\ufffd" and (c.isspace() or unicodedata.category(c)[0] in "LMNS" or unicodedata.category(c)=="Cf" or c in "'’-‐‑") for c in clean):
            try: found.append(valid_surface(clean))
            except ValueError: pass
    return list(dict.fromkeys(found))

class CorpusEvidence:
    def __init__(self,path):
        self.docs=[(p.stem,p.read_text(encoding="utf-8")) for p in sorted(Path(path).glob("*.txt"))]
    def observe(self,surface,meaning):
        docs,occ,same=0,0,0
        refs=[]
        for ref,text in self.docs:
            cnt=text.count(surface)
            if cnt:
                docs+=1;occ+=cnt
                if meaning in text:
                    same+=1
                if len(refs)<8:
                    refs.append({"source_sha256":ref,"occurrences":cnt,
                                 "first_character_offset":text.find(surface)})
        return {"documents_searched":len(self.docs),"documents_containing_literal":docs,
                "literal_occurrences":occ,"same_document_literal_meaning":same,
                "source_refs_sample":refs,
                "qualification":"substring observation, not word boundary, synonym, grammar or translation verification"}

def assess(model, surface, meaning, evidence, frame):
    # Same candidate tokenization and frame in the conditional and baseline passes.
    # Score over all logits, not top-k, not sampled certainty.
    hit=model.score_continuation(meaning,surface,frame)
    base=model.score_continuation("",surface,frame)
    rev=model.score_continuation(surface,meaning,frame)
    rev_base=model.score_continuation("",meaning,frame)
    return {
        "form_geometric_mean_token_probability":math.exp(hit["mean_logp"]),
        "conditional_mean_logp":hit["mean_logp"],"baseline_mean_logp":base["mean_logp"],
        "context_lift_nats_per_token":hit["mean_logp"]-base["mean_logp"],
        "reverse_lift_nats_per_token":rev["mean_logp"]-rev_base["mean_logp"],
        "form_token_count":hit["tokens"],"meaning_token_count":rev["tokens"],
        "utf8_bytes":len(surface.encode("utf-8")),
        "known_exact_vocab_unit":surface in model.vocab.ids and model.vocab.ids[surface]>=261,
        "corpus":evidence.observe(surface,meaning),
        "model_steps":model.steps,
        "vocab_size":len(model.vocab.tokens),
        "board_enabled":model.board_enabled,
        "grammar_verified":None,"communication_verified":None,
        "language_verified":None,
        "qualification":"model preference and literal evidence only; not calibrated correctness"
    }

def axes_counts(c):
    scores={a:{v:0 for v in VERDICTS} for a in AXES}
    # Each source/axis contributes its latest judgement. History remains intact.
    latest={(e["source"],e["axis"]):e for e in c["reviews"]}
    for r in latest.values():
        scores[r["axis"]][r["verdict"]]+=1
    for a in AXES:
        n=scores[a]["support"]+scores[a]["oppose"]
        scores[a]["reported_support_fraction"]=scores[a]["support"]/n if n else None
    return scores

def distinct_frontier(rows):
    """Keep nondominated alternatives on independent *model* measures.
    Do not combine these into a claim of semantic truth; corpus evidence stays separate.
    """
    metrics=("form_geometric_mean_token_probability","context_lift_nats_per_token",
             "reverse_lift_nats_per_token")
    valid=[]
    for c in rows:
        if not c["scores"] or c["status"] in ("rejected","superseded"):
            continue
        s=c["scores"][-1]["metrics"]
        valid.append((c,tuple(s[m] for m in metrics)))
    return [c for c,a in valid if not any(
        all(y>=x for x,y in zip(a,b)) and any(y>x for x,y in zip(a,b))
        for other,b in valid if other["id"]!=c["id"])]

def show_candidate(c,verbose=False):
    print(f'{c["id"][:12]} [{c["status"]}] {c["surface"]!r}  origin={c["origin"]}')
    if c["parent"]:
        print("  parent:",c["parent"][:12])
    print("  requested language:",c["requested_language"],"| actual language: not inferred")
    if c["scores"]:
        m=c["scores"][-1]["metrics"]; ev=m["corpus"]
        print("  model token probability:",f'{m["form_geometric_mean_token_probability"]:.6f}',
              "| context lift:",f'{m["context_lift_nats_per_token"]:+.5f}',
              "| reverse lift:",f'{m["reverse_lift_nats_per_token"]:+.5f}')
        print("  tokens:",m["form_token_count"],"| exact learned unit:",m["known_exact_vocab_unit"],
              "| literal corpus matches:",ev["literal_occurrences"],"in",ev["documents_containing_literal"],"documents")
        print("  grammar/meaning/communication correctness: not established by these scores")
    print("  recorded evidence:",json.dumps(axes_counts(c),ensure_ascii=False))
    if verbose:
        print(json.dumps(c,ensure_ascii=False,indent=2))

def prompt_for(meaning,lang,parent=None,feedback=None):
    # A query only. No dictionary, synthetic answer or required semantic result.
    p=meaning
    if lang!="any":
        p+="\nRequested language: "+lang
    if parent is not None:
        p+="\nProvisional expression: "+parent["surface"]+"\nAlternative expression:"
    if feedback:
        p+="\nFeedback: "+feedback
    return p

def search(model,ledger,corpus_path,frame,meaning=None,lang="any",concept=None,
           parent=None,feedback=None,samples=3,rounds=2,tokens=12,temperature=.85,seed=None,
           generation_frame=None,links=()):
    if min(samples,rounds,tokens)<1 or not math.isfinite(temperature) or temperature<=0:
        raise ValueError("samples, rounds, tokens and temperature must be positive")
    concepts,candidates,_=ledger.read()
    if concept is None:
        concept=ledger.concept(meaning,lang)
    else:
        concept=ledger.resolve(concept,concepts)
        lang=concepts[concept]["requested_language"] if lang=="any" else lang
        meaning=concepts[concept]["meaning"]
    parent=candidates[ledger.resolve(parent,candidates)] if parent else None
    if parent and parent["concept"]!=concept:
        raise ValueError("parent belongs to a different concept")
    print("concept:",concept,"| meaning:",meaning,"| requested language:",lang,flush=True)
    existing={c["surface"] for c in candidates.values() if c["concept"]==concept}
    evidence=CorpusEvidence(corpus_path)
    seed=secrets.randbits(64) if seed is None else seed
    rng=model.rng
    model.rng=np.random.default_rng(seed)
    latest=[parent] if parent else []
    current_ids=[]
    run=uid()
    if generation_frame is None:
        generation_frame=frame
    ledger.append("attempt",concept=concept,run=run,round=0,raw=None,
                  seed=seed,steps=model.steps,requested_language=lang,
                  generation_frame=np.asarray(generation_frame).tolist(),
                  relation_hints=list(links),feedback=feedback)
    try:
        if parent:
            ledger.append("score",candidate=parent["id"],run=run,
                          metrics=assess(model,parent["surface"],meaning,evidence,frame))
            current_ids.append(parent["id"])
        for round_no in range(1,rounds+1):
            round_ids=[]
            for j in range(samples):
                prev=latest[j%len(latest)] if latest else None
                raw=model.generate(prompt_for(meaning,lang,prev,feedback),generation_frame,links,
                                   limit=tokens,temperature=temperature,dialogue=True)
                parts=surfaces(raw)
                ledger.append("attempt",concept=concept,run=run,parent=prev["id"] if prev else None,
                           round=round_no,raw=raw,parts=parts,seed=seed,steps=model.steps,
                           requested_language=lang,feedback=feedback)
                # Each attempt proposes its complete form and optionally shorter actual spans.
                # Keep one novel expression per sample to bound scoring by requested samples.
                available=[v for v in parts if v not in existing]
                surface=available[int(model.rng.integers(len(available)))] if available else None
                if surface is None:
                    print(f"round {round_no} sample {j+1}: no new valid form",flush=True)
                    continue
                k=ledger.candidate(concept,surface,"native-hypothesis",lang,
                                parent=prev["id"] if prev else None,raw=raw,round_no=round_no)
                existing.add(surface)
                ledger.append("score",candidate=k,run=run,metrics=assess(model,surface,meaning,evidence,frame))
                round_ids.append(k)
                current_ids.append(k)
                _,ca,_=ledger.read()
                show_candidate(ca[k])
            _,ca,_=ledger.read()
            pool=[c for c in ca.values() if c["concept"]==concept and c["id"] in current_ids]
            if pool:
                latest=distinct_frontier(pool) or pool
        _,ca,_=ledger.read()
        frontier=distinct_frontier([c for c in ca.values() if c["id"] in current_ids])
        ledger.append("attempt",concept=concept,run=run,round=rounds,raw=None,
                      frontier=[c["id"] for c in frontier],completed=True)
        print("provisional model frontier:",", ".join(c["id"][:12] for c in frontier) or "(none)")
        print("No automatically verified or adopted words. Re-evaluate or correct using the candidate ID.")
        return concept
    finally:
        model.rng=rng

def correct(ledger,key,surface,lang,source,note):
    concepts,ca,_=ledger.read();k=ledger.resolve(key,ca);old=ca[k]
    s=valid_surface(surface)
    if s==old["surface"]:
        raise ValueError("same surface: use evidence/re-evaluate instead")
    source=checked(source,"source");note=checked(note,"correction note")
    new=ledger.candidate(old["concept"],s,"reported-correction",
                     lang if lang!="any" else old["requested_language"],parent=k)
    ledger.append("evidence",candidate=new,axis="form",verdict="support",source=source,note=note)
    ledger.append("decision",candidate=k,status="superseded",source=source,note=note,replacement=new)
    print("correction recorded:",new,"| previous preserved:",k)
    return new

def evaluate(ledger,model,corpus_path,frame,key):
    concepts,ca,_=ledger.read();k=ledger.resolve(key,ca);c=ca[k]
    ledger.append("score",candidate=k,metrics=assess(model,c["surface"],
                   concepts[c["concept"]]["meaning"],CorpusEvidence(corpus_path),frame))
    _,ca,_=ledger.read();show_candidate(ca[k])

def add_evidence(ledger,key,axis,verdict,source,note):
    _,ca,_=ledger.read();k=ledger.resolve(key,ca)
    if axis not in AXES or verdict not in VERDICTS:
        raise ValueError("unknown axis or verdict")
    ledger.append("evidence",candidate=k,axis=axis,verdict=verdict,
                 source=checked(source,"source"),note=checked(note,"note"))
    _,ca,_=ledger.read();show_candidate(ca[k])

def decide(ledger,key,status,source,note):
    _,ca,_=ledger.read();k=ledger.resolve(key,ca)
    if status not in ("adopted","rejected","provisional"):
        raise ValueError("invalid decision")
    if ca[k]["status"]=="superseded":
        raise ValueError("candidate superseded; use the replacement")
    ledger.append("decision",candidate=k,status=status,source=checked(source,"source"),
                 note=checked(note,"note"))
    print(k,status,"— training permission only, not proof of meaning")

def list_entries(ledger,key=None):
    co,ca,_=ledger.read()
    if key:
        k=ledger.resolve(key,co)
        co={k:co[k]}
    for k,c in co.items():
        print(k[:12],"|",c["meaning"],"| requested language:",c["requested_language"])
        for v in ca.values():
            if v["concept"]==k:
                show_candidate(v)
    if not co: print("no lexical concepts yet")

def show(ledger,key):
    co,ca,attempts=ledger.read()
    all_ids={**co,**ca}
    k=ledger.resolve(key,all_ids)
    if k in co:
        print(json.dumps({"concept":co[k],"candidates":[c for c in ca.values() if c["concept"]==k],
                        "attempts":[a for a in attempts if a["concept"]==k]},ensure_ascii=False,indent=2))
    else:
        show_candidate(ca[k],True)
