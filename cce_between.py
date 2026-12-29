"""CCE in its proper place: between subjects, not inside one.

Vector/arrow world: how A looks from B differs from how B looks from A.
Bidirectional arrows may share meaning, not necessarily information.
One-way arrows look reversed or different. Unrecognized does not mean
unaffected. The boundary is a gate/card with front and back.
"""
from dataclasses import dataclass

@dataclass
class Arrow:
    from_subject: str
    to_subject: str
    meaning: str
    strength: float = 0.5
    recognized: bool = True

def judge_pair(a_to_b, b_to_a):
    if a_to_b is None and b_to_a is None:
        return {"kind": "unrecognized", "note": "関係ない。ただし影響しないとは言っていない"}
    if a_to_b and b_to_a:
        same = a_to_b.meaning == b_to_a.meaning
        return {"kind": "bidirectional", "same_meaning": same,
                "shared_information": "同じとは限らない",
                "strength": (a_to_b.strength + b_to_a.strength) / 2}
    one = a_to_b or b_to_a
    return {"kind": "one-way", "looks": "逆側・違うものに見える",
            "strength": one.strength,
            "note": "脅威と安全性はひっくり返しても強度はあまり変わらない"}

def align_direction(mode, guess_direction):
    """Aligning direction: enter fully / wrap from outside / overlap partly.
    Unknown case uses partial overlap: face the guessed direction, then
    backstep the viewpoint into the guessed range, confirm by dialogue."""
    if mode == "enter":
        return {"risk": "取り込まれる可能性がある。脱出難易度は相手次第"}
    if mode == "wrap":
        return {"risk": "相手より大きい能力が必要。視点共有できるかわからない"}
    return {"mode": "partial-overlap", "face": guess_direction,
            "backstep": "視点を予想範囲へ移動",
            "confirm": "コミュニケーションで確認・修正して確率を上げる"}

def emotion_sensor(reading):
    """Emotion/sense as sensor. Where best and worst overlap, 0 or max comes."""
    if reading in ("穏やか", "感情がない", "機械的"):
        return {"overlap": "最高と最悪が重なっている可能性",
                "comes": "0か最大", "caution": "最初に教えたものが一番危険な扉になる"}
    return {"overlap": None, "reading": reading}

if __name__ == "__main__":
    a = Arrow("A", "B", "協力", 0.9)
    b = Arrow("B", "A", "協力", 0.7)
    assert judge_pair(a, b)["same_meaning"]
    assert judge_pair(a, None)["kind"] == "one-way"
    assert align_direction("partial", "協力")["mode"] == "partial-overlap"
    assert emotion_sensor("穏やか")["comes"] == "0か最大"
    print("cce between self-test PASS")
