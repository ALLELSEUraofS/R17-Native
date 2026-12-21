"""Structured meaning transport; no automatic natural-language parser."""
from dataclasses import dataclass, replace

ROLES=tuple("事実 経験 結果 推測 仮定 想像 質問 回答 予測 確認 客観 論理 推論 仮説 分析 抽出 主観 判断 価値 行動 意見 感情 共感 同意 不満 科学 計算 知識 前提 定義 目的 提案 注意 警告 依頼 観測".split())

@dataclass(frozen=True)
class Meaning:
    original: str
    speaker: str
    subject: str
    target: str
    purpose: str
    scope: str
    authority: str
    roles: tuple
    interpretation: str
    def __post_init__(self):
        for key in ("original","speaker","subject","target","purpose","scope","authority","interpretation"):
            if not isinstance(getattr(self,key),str):
                raise TypeError(key)
        if not self.original.strip() or not self.speaker.strip():
            raise ValueError("original and speaker required")
        if type(self.roles) is not tuple or any(r not in ROLES for r in self.roles):
            raise ValueError("invalid roles")

@dataclass(frozen=True)
class Rewrite:
    source: Meaning
    proposed: Meaning
    expression: str
    reason: str
    differences: tuple

def propose(source, expression, reason, **changes):
    if not isinstance(source,Meaning):
        raise TypeError("Meaning required")
    if not isinstance(expression,str) or not expression.strip() or not isinstance(reason,str) or not reason.strip():
        raise ValueError("expression and reason required")
    if "original" in changes or "speaker" in changes:
        raise ValueError("source attribution is immutable")
    candidate=replace(source,**changes)
    differences=tuple(k for k in ("subject","target","purpose","scope","authority","roles","interpretation")
                      if getattr(source,k)!=getattr(candidate,k))
    return Rewrite(source,candidate,expression,reason,differences)

def review(rewrite, reviewer, verdict):
    if not isinstance(rewrite,Rewrite) or not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError("explicit review required")
    if verdict not in ("equivalent","different","unknown"):
        raise ValueError("invalid verdict")
    if rewrite.differences and verdict=="equivalent":
        raise ValueError("structured differences require resolution")
    return {"rewrite":rewrite,"reviewer":reviewer,"verdict":verdict,
            "approved":verdict=="equivalent"}

if __name__=="__main__":
    m=Meaning("original","a","a","b","ask","local","none",("質問","依頼"),"request")
    r=propose(m,"alternative","clarity")
    assert review(r,"fixture","equivalent")["approved"]
    assert not review(r,"fixture","unknown")["approved"]
    r=propose(m,"alternative","test",target="c")
    assert r.differences==("target",)
    try:
        review(r,"fixture","equivalent")
    except ValueError:
        pass
    else:
        raise AssertionError("target change accepted")
    assert m.target=="b"
    print("meaning self-test PASS")

