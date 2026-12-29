"""Tokenization that keeps symbols. English first."""
import re
SYMBOLS = set("!?！？。、,.…ー〜~・:：;；「」『』()（）[]")
def tokenize_en(text):
    return re.findall(r"[A-Za-z0-9']+|[!?.,;:…~()\[\]]", text)
def tokenize_ja(text, board_words=()):
    tokens, i = [], 0
    words = sorted(board_words, key=len, reverse=True)
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        matched = next((w for w in words if text.startswith(w, i)), None)
        if matched:
            tokens.append(matched)
            i += len(matched)
        elif text[i] in SYMBOLS:
            tokens.append(text[i])
            i += 1
        else:
            j = i
            while j < len(text) and not text[j].isspace() and text[j] not in SYMBOLS:
                if any(text.startswith(w, j) for w in words):
                    break
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens
if __name__ == "__main__":
    assert tokenize_en("Hello! Really?") == ["Hello", "!", "Really", "?"]
    ja = tokenize_ja("混沌！競技？", ["混沌", "競技"])
    assert ja == ["混沌", "！", "競技", "？"], ja
    print("tokenize keep symbols PASS", ja)
