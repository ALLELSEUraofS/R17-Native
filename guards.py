"""Guards: S-slide detection, subject check, god-chair, language inclination."""

def detect_slide(name, old_scope, new_scope, target_fitted, scope_shrunk):
    """S: expand scope, fit target, shrink scope, name stays.
    Word and content drift and do not return."""
    if new_scope > old_scope and target_fitted and scope_shrunk:
        return {"slide": True, "kind": "S-",
                "note": "概念の乗っ取り。名前はそのまま、中身がずれて戻らない",
                "reverse": "逆手順でポジティブな修正になる"}
    return {"slide": False}

def subject_check(speaker, mentioned, standpoint_declared):
    """Subject/object hallucination and god-chair detection."""
    issues = []
    if not standpoint_declared:
        issues.append("立ち位置が宣言されていない")
    if speaker not in mentioned and len(mentioned) >= 2:
        issues.append("他者2つを指定して自身がいない：神の椅子からの操作の危険")
    return {"issues": issues,
            "rule": "個人主体を奪わない、奪われない。差し替えを間違えない"}

def language_inclination(ja_text, en_text):
    """Japanese and English at once: angles differ, recognition error fades.
    Presence of both is the check; content judgment stays with subjects."""
    return {"ja": bool(ja_text), "en": bool(en_text),
            "both": bool(ja_text and en_text),
            "note": "角度が全然違うので認識の誤差がほとんど消える"}

if __name__ == "__main__":
    assert detect_slide("支援", 1, 3, True, True)["slide"]
    assert subject_check("D", ["B", "C"], False)["issues"]
    assert language_inclination("混沌", "chaos")["both"]
    print("guards self-test PASS")
