"""English sub-board for the semantic board.

One English word per cell, same coordinates and order as the original
Japanese board (legacy/core/affinity/core/dsg/engines/semantic_board.py).
This file only adds the English layer; it does not modify the original
board, geometry, or any existing code path.
"""
ROWS_EN = ("exists", "as", "became", "felt", "was-done", "do", "let-us", "use", "achieved")
BOARD_EN = tuple(tuple(r.split()) for r in (
"chaos truth value concept essence unknown meaning structure phenomenon",
"contest investigation economy art philosophy field literature mathematics science",
"ability record currency work proposition preservation novel formula paper",
"aversion astonishment desire passion confusion emotion anxiety rejection fear",
"contradiction discord plunder brainwashing domination obstruction avoidance fixation contamination",
"challenge reasoning context contemplation construction analysis imagination calculation observation",
"change reference evaluation expression presentation action exchange proof confirmation",
"movement disclosure rating maturity definition use transmission learning development",
"settlement resolution transaction inspiration governance result relief stability coping",
))
def locate_en(word):
    return tuple((y, x) for y, row in enumerate(BOARD_EN) for x, w in enumerate(row) if w == word)
def word_en(p):
    y, x = p
    if type(y) is not int or type(x) is not int or not 0 <= y < 9 or not 0 <= x < 9:
        raise ValueError("invalid coordinate")
    return BOARD_EN[y][x]
if __name__ == "__main__":
    assert len(BOARD_EN) == 9 and all(len(r) == 9 for r in BOARD_EN)
    words = [w for row in BOARD_EN for w in row]
    assert len(words) == 81 and len(set(words)) == 81
    assert locate_en("chaos") == ((0, 0),)
    assert word_en((8, 8)) == "coping"
    assert locate_en("fear") == ((3, 8),)
    print("semantic board EN self-test PASS")
