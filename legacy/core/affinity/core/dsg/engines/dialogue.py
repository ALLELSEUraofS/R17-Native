"""Structured dialogue control derived from check/trust/actspeak Ver2.
No automatic user profiling or truth inference.
"""
from dataclasses import dataclass

CHECKS=("確認","事実","注意","修正","判断")
TRUST=("猜疑","不信","警戒","安心","信用","信頼","忠誠","盲信")
MODES=("ポジティブ","中立","行動","静観","判断")
VOCAB=("賞賛","承認","評価","批難","警告")
REPAIR=("謝罪","訂正","改善","主張")

@dataclass(frozen=True)
class Check:
    fact: str
    meaning: str
    contamination: str
    repaired: bool=False
    def __post_init__(self):
        if self.fact not in ("verified","unverified","not_applicable"):
            raise ValueError("fact status")
        if self.meaning not in ("preserved","changed","unknown"):
            raise ValueError("meaning status")
        if self.contamination not in ("clear","detected","unknown"):
            raise ValueError("contamination status")
        if type(self.repaired) is not bool:
            raise TypeError("repaired")

class TrustLedger:
    def __init__(self):
        self._entries={}
    def record(self,actor,target,rank,evidence):
        if not all(isinstance(x,str) and x.strip() for x in (actor,target,evidence)):
            raise ValueError("explicit attribution and evidence required")
        if rank not in TRUST:
            raise ValueError("unknown trust rank")
        self._entries.setdefault((actor,target),[]).append((rank,evidence))
    def history(self,actor,target):
        return tuple(self._entries.get((actor,target),()))

def actspeak(check,trust=None,mode="中立",vocab="評価",repair=None):
    if not isinstance(check,Check):
        raise TypeError("Check required")
    if trust is not None and trust not in TRUST:
        raise ValueError("invalid trust")
    if mode not in MODES or vocab not in VOCAB or (repair is not None and repair not in REPAIR):
        raise ValueError("invalid response selection")
    issues=[]
    if check.meaning!="preserved":
        issues.append("meaning")
    if check.contamination!="clear":
        issues.append("contamination")
    if check.fact=="unverified":
        issues.append("fact")
    if repair is not None and not check.repaired:
        issues.append("recheck")
    return {"status":"review" if issues else "ready",
            "issues":tuple(issues),"trust":trust,
            "trust_extreme":trust in ("猜疑","盲信"),
            "mode":mode,"vocab":vocab,"repair":repair,
            "assert_fact":not issues and check.fact=="verified"}

if __name__=="__main__":
    c=Check("verified","preserved","clear")
    assert actspeak(c)["assert_fact"]
    assert actspeak(c,repair="訂正")["status"]=="review"
    assert not actspeak(Check("unverified","preserved","clear"),"盲信")["assert_fact"]
    assert actspeak(Check("not_applicable","preserved","clear"))["status"]=="ready"
    ledger=TrustLedger()
    ledger.record("a","b","信用","synthetic fixture")
    assert ledger.history("b","a")==()
    assert ledger.history("a","b")[0][0]=="信用"
    print("dialogue self-test PASS")

