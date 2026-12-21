"""Local trace ledger; no automatic extraction or model training."""
import json
import sqlite3
import hashlib
from collections import Counter
from semantic_board import validate

class Ledger:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    def close(self):
        self.db.close()
    def record(self,source,original,path):
        if not all(isinstance(s,str) and s.strip() for s in (source,original)):
            raise ValueError("source and original required")
        path=tuple(validate(p) for p in path)
        if len(path)<2:
            raise ValueError("at least two coordinates required")
        payload=json.dumps({"source":source,"original":original,"path":path},ensure_ascii=False,sort_keys=True)
        key=hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO traces VALUES (?,?)",(key,payload))
        return key
    def review(self,key,reviewer,verdict,evidence):
        if verdict not in ("pass","fail","unknown"):
            raise ValueError("invalid verdict")
        if not all(isinstance(s,str) and s.strip() for s in (reviewer,evidence)):
            raise ValueError("review provenance required")
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS reviews (trace_id TEXT, reviewer TEXT, verdict TEXT, evidence TEXT, UNIQUE(trace_id,reviewer,verdict,evidence))")
            if not self.db.execute("SELECT 1 FROM traces WHERE id=?",(key,)).fetchone():
                raise KeyError(key)
            self.db.execute("INSERT OR IGNORE INTO reviews VALUES (?,?,?,?)",(key,reviewer,verdict,evidence))
    def weights(self):
        counts=Counter()
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS reviews (trace_id TEXT, reviewer TEXT, verdict TEXT, evidence TEXT, UNIQUE(trace_id,reviewer,verdict,evidence))")
            rows=self.db.execute("SELECT payload FROM traces t WHERE EXISTS (SELECT 1 FROM reviews r WHERE r.trace_id=t.id AND r.verdict='pass') AND NOT EXISTS (SELECT 1 FROM reviews r WHERE r.trace_id=t.id AND r.verdict!='pass')")
            for (payload,) in rows:
                path=[validate(p) for p in json.loads(payload)["path"]]
                counts.update(zip(path,path[1:]))
        return counts
    def candidates(self,position):
        p=validate(position)
        return sorted(((b,n) for (a,b),n in self.weights().items() if a==p),key=lambda item:(-item[1],item[0]))

if __name__=="__main__":
    l=Ledger(":memory:")
    k=l.record("synthetic","fixture",[(0,0),(0,1),(0,2)])
    assert l.weights()=={}
    assert l.record("synthetic","fixture",[(0,0),(0,1),(0,2)])==k
    l.review(k,"fixture","pass","synthetic review")
    assert l.candidates((0,0))==[((0,1),1)]
    assert l.candidates((0,1))==[((0,2),1)]
    assert l.candidates((0,2))==[]
    l.review(k,"fixture2","fail","counterexample")
    assert l.weights()=={}
    l.close()
    print("learning self-test PASS")

