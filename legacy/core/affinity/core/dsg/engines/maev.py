"""Derived DSG state kernel, not a psychological classifier.
Readings are supplied by callers; gates never establish factual truth.
"""
AXES = ("M","A","E","V")
STATES = ("T+","T-","F+","F-")
GATES = (
    ("失望","T+","T-"),
    ("納得","T-","T+"),
    ("諦観","T-","T-"),
    ("美化","F-","F+"),
    ("希望","F-","T+"),
    ("絶望","T+","F-"),
)

def classify(truth=None, value=None):
    if truth not in ("T","F",None) or value not in ("+","-",None):
        raise ValueError("invalid reading")
    return tuple(s for s in STATES if
                 (truth is None or s[0]==truth) and
                 (value is None or s[1]==value))

def gates_between(before, after):
    return tuple(name for name,b,a in GATES if b==before and a==after)

class MAEV:
    def __init__(self, priority=("E","V","M","A")):
        priority=tuple(priority)
        if len(priority)!=4 or set(priority)!=set(AXES):
            raise ValueError("priority must be a permutation of MAEV")
        self.priority=priority
        self._states={}

    def update(self, actor, target, axis, truth=None, value=None,
               score=None, evidence=None):
        if not all(isinstance(s,str) and s.strip() for s in (actor,target)):
            raise ValueError("explicit actor and target required")
        if axis not in AXES:
            raise ValueError("unknown axis")
        if score is not None and type(score) is not int:
            raise TypeError("score must be integer or unknown")
        if truth is not None and not (isinstance(evidence,str) and evidence.strip()):
            raise ValueError("truth reading requires evidence reference")
        candidates=classify(truth,value)
        key=(actor,target,axis)
        previous=self._states.get(key)
        gates=()
        if previous is not None and len(previous["candidates"])==1 and len(candidates)==1:
            gates=gates_between(previous["candidates"][0],candidates[0])
        row={"actor":actor,"target":target,"axis":axis,
             "candidates":candidates,"score":score,"evidence":evidence,
             "gate_candidates":gates}
        self._states[key]=dict(row)
        return dict(row)

    def readings(self, actor, target):
        return tuple(dict(self._states[(actor,target,a)]) for a in self.priority
                     if (actor,target,a) in self._states)

if __name__=="__main__":
    assert len(classify())==4
    assert classify("T",None)==("T+","T-")
    m=MAEV()
    m.update("a","b","E","T","+",10,"fixture:1")
    r=m.update("a","b","E","T","-", -10,"fixture:2")
    assert r["gate_candidates"]==("失望",)
    assert m.readings("b","a")==()
    m.update("a","b","M",score=7)
    assert [r["axis"] for r in m.readings("a","b")]==["E","M"]
    assert m.readings("a","b")[1]["candidates"]==STATES
    print("MAEV self-test PASS")

