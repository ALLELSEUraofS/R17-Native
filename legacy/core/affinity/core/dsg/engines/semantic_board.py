"""Immutable semantic board; geometry is not semantic entailment."""
ROWS = ("がある","として","となった","した","された","する","しよう","つかう","できた")
BOARD = tuple(tuple(r.split()) for r in (
"混沌 真実 価値 概念 本質 未知 意味 構造 現象",
"競技 捜査 経済 芸術 哲学 分野 文学 数学 科学",
"実力 記録 貨幣 作品 命題 保存 小説 公式 論文",
"嫌悪 驚愕 欲望 激情 混乱 感情 不安 拒絶 恐怖",
"矛盾 不和 掠奪 洗脳 支配 妨害 回避 固定 汚染",
"挑戦 推理 文脈 思索 構築 分析 想像 計算 観測",
"変化 参照 評価 表現 提示 行動 交流 証明 確認",
"運動 披露 格付 成熟 定義 利用 伝達 学習 開発",
"決着 解決 取引 感動 統治 結果 安心 安定 対処",
))
def validate(p):
    if len(p)!=2 or any(type(v) is not int or not 0<=v<9 for v in p):
        raise ValueError("invalid coordinate")
    return tuple(p)
def locate(word):
    return tuple((y,x) for y,row in enumerate(BOARD) for x,w in enumerate(row) if w==word)
def step(p,dy,dx):
    y,x=validate(p)
    if type(dy) is not int or type(dx) is not int:
        raise TypeError("integer displacement required")
    return ((y+dy)%9,(x+dx)%9)
def word(p):
    y,x=validate(p)
    return BOARD[y][x]
def classify_tail(trace, repeats=3):
    """Finite observation only; not proof of a dynamical attractor."""
    if type(repeats) is not int or repeats<2:
        raise ValueError("repeats must be >=2")
    t=tuple(validate(p) for p in trace)
    if len(t)<repeats:
        return ("INSUFFICIENT",None)
    if len(set(t[-repeats:]))==1:
        return ("FIXED_POINT_CANDIDATE",1)
    for period in range(2,len(t)//repeats+1):
        if t[-period*repeats:]==t[-period:]*repeats:
            return ("PERIODIC_CANDIDATE",period)
    d=tuple(((b[0]-a[0])%9,(b[1]-a[1])%9) for a,b in zip(t,t[1:]))
    if len(d)>=repeats and len(set(d[-repeats:]))==1 and d[-1]!=(0,0):
        return ("TRAVELING_CANDIDATE",d[-1])
    return ("UNCLASSIFIED",None)
if __name__=="__main__":
    assert len(BOARD)==9 and all(len(r)==9 for r in BOARD)
    assert locate("混沌")==((0,0),)
    assert step((0,0),-1,-1)==(8,8)
    assert word((8,8))=="対処"
    assert classify_tail([(1,1)]*3)==("FIXED_POINT_CANDIDATE",1)
    assert classify_tail([(0,0),(0,1),(0,2)]*3)==("PERIODIC_CANDIDATE",3)
    assert classify_tail([(0,7),(0,8),(0,0),(0,1)])==("TRAVELING_CANDIDATE",(0,1))
    print("semantic board self-test PASS")

