"""Review ledger. Findings are supplied by reviewers, not inferred automatically."""
from dataclasses import dataclass

LAYERS=("Robustness","Safety","Ethics","Morality","Logic","Computation")
CHECKS=("神降","土台","炎上","水掛","風流","空振","星落")
CHECK_PURPOSES=dict(zip(CHECKS,(
    "attribution and authority",
    "premises, definitions, causality and scope",
    "source and scope of pressure",
    "proposition preservation and symmetry",
    "face-preserving communication",
    "original issue preservation",
    "universalization within intended conditions and self-application",
)))
VERDICTS=("pass","fail","unknown")

@dataclass(frozen=True)
class Finding:
    key: str
    verdict: str
    evidence: str
    reviewer: str
    def __post_init__(self):
        if self.key not in LAYERS+CHECKS or self.verdict not in VERDICTS:
            raise ValueError("invalid finding")
        if not isinstance(self.reviewer,str) or not self.reviewer.strip():
            raise ValueError("reviewer required")
        if not isinstance(self.evidence,str) or (self.verdict!="unknown" and not self.evidence.strip()):
            raise ValueError("evidence reference required")

def evaluate(findings):
    """Conservative provisional integration; no numerical compensation."""
    groups={k:[] for k in LAYERS+CHECKS}
    for f in findings:
        if not isinstance(f,Finding):
            raise TypeError("Finding required")
        groups[f.key].append(f)
    def status(items):
        if any(f.verdict=="fail" for f in items):
            return "fail"
        if items and all(f.verdict=="pass" for f in items):
            return "pass"
        return "unknown"
    layers={k:status(groups[k]) for k in LAYERS}
    checks={k:status(groups[k]) for k in CHECKS}
    overall=status([Finding(k,v,"aggregate","ledger") for k,v in {**layers,**checks}.items()])
    return {"layers":layers,"checks":checks,"overall":overall,
            "findings":tuple(f for k in groups for f in groups[k])}

if __name__=="__main__":
    assert evaluate([])["overall"]=="unknown"
    rows=[Finding(k,"pass","synthetic fixture","test") for k in LAYERS+CHECKS]
    assert evaluate(rows)["overall"]=="pass"
    rows.append(Finding("Safety","fail","synthetic conflict","test2"))
    result=evaluate(rows)
    assert result["overall"]=="fail"
    assert result["layers"]["Logic"]=="pass"
    assert result["layers"]["Safety"]=="fail"
    assert len(result["findings"])==14
    print("verification self-test PASS")

