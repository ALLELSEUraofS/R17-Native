"""DSG cycle in the original order:
input -> MAEVIO reading -> priority -> difficulty -> success judgment ->
message -> existence strength. Learning carves connections every cycle.
"""
from dataclasses import dataclass, field

from dsg_core import DSG, Dice
from tendency import Tendency, check_output
from cce_between import Arrow, judge_pair, align_direction, emotion_sensor

def phase_judgment(tendency, other_priority, dice):
    """天地錯体: priority difference, distance, phase."""
    mine = list(dice.priority)
    diff = sum(abs(mine.index(x) - list(other_priority).index(x)) for x in mine)
    return {"priority_diff": diff,
            "compatibility": "近い" if diff <= 2 else "遠い",
            "note": "優先度が違うと相性が悪い。同じや近いと相性がいい"}

def success_mark(tendency, preserved):
    if preserved and tendency.strength >= 0.7:
        return "T+"
    if preserved:
        return "S+"
    if tendency.hierarchy != 0:
        return "S-"
    return "F+"

@dataclass
class CycleResult:
    steps: list = field(default_factory=list)
    message_candidates: list = field(default_factory=list)
    existence: dict = field(default_factory=dict)

def run_cycle(dsg, text, from_subject, tendency=None,
              other_priority=("E", "V", "M", "A"), emotion_reading=None):
    tendency = tendency or Tendency(standpoint=from_subject)
    result = CycleResult()
    result.steps.append(("1入力処理", {"from": from_subject, "text": text,
                                       "standpoint": tendency.standpoint}))
    nodes = dsg.hear(text, from_subject, tendency)
    result.steps.append(("2MAEVIO読取", {"nodes": nodes, "dice": dsg.dice.balance()}))
    result.steps.append(("3優先順位推定", {"priority": dsg.dice.priority}))
    result.steps.append(("4難易度判定", phase_judgment(tendency, other_priority, dsg.dice)))
    candidates = dsg.trace(nodes)
    check = check_output(tendency, dsg.memory)
    result.steps.append(("5成功判定", {"mark": success_mark(tendency, check["preserved"]),
                                       "tendency_preserved": check["preserved"]}))
    result.message_candidates = candidates
    result.steps.append(("6メッセージ", {"candidates": candidates,
                                         "emotion_sensor": emotion_sensor(emotion_reading) if emotion_reading else None}))
    result.existence = dsg.dice.balance()
    result.steps.append(("7存在強度総合", result.existence))
    return result

if __name__ == "__main__":
    d = DSG()
    run_cycle(d, "混沌 競技 実力", "allelse")
    r = run_cycle(d, "競技 実力", "allelse", emotion_reading="穏やか")
    assert len(r.steps) == 7 and r.message_candidates
    print("dsg cycle self-test PASS", [s[0] for s in r.steps], r.message_candidates)
