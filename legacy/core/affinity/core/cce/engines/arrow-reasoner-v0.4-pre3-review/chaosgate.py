"""ChaosGate original tables, kept separate from new experimental operators."""
from enum import IntEnum
from itertools import product

class State(IntEnum):
    N=0
    F=1
    T=2
    B=3

ORDER="TFBN"
# Original PDF pp. 1,3,4; case and duplicate functions preserved.
RAW = dict(line.split() for line in """T_const TTTT
F_const FFFF
B_const BBBB
N_const NNNN
N_map BNTF
P_map NBTF
X_map BNFT
L_map NBFT
N_rev FTNB
P_rev FTBN
X_rev TFNB
L_rev TFBN
N_conv TBFN
P_conv BFNT
X_conv NTBF
L_conv FNTB
N_jack NFBT
P_Jack TNFB
X_Jack FBTN
L_Jack BTNF
N_id TFTF
P_id TFTT
X_id FTTT
L_id TFFF
N_mean BNBN
P_mean BBBN
X_mean NBBN
L_mean BBNB
N_not FTFT
P_not FTFF
X_not TFFF
L_not FTTT
N_scam NBNB
P_scam NNNB
X_scam BNNB
L_scam NNBN""".splitlines())
NEW_AND=("TNTN","NFFN","TFBN","NNNN")
def unary(name, x):
    return State[RAW[name][ORDER.index(State(x).name)]]
def new_and(a,b):
    return State(State(a)&State(b))
def info_join(a,b):
    """EXPERIMENTAL information union, NOT an original ChaosGate Or."""
    return State(State(a)|State(b))
def evaluate(name, inputs):
    if name in RAW and len(inputs)==1: return unary(name,inputs[0])
    if name=="New_And" and len(inputs)==2: return new_and(*inputs)
    if name=="Info_Join_EXPERIMENT" and len(inputs)==2: return info_join(*inputs)
    raise ValueError("unknown gate or invalid arity")
def composition_closure(maps):
    maps=set(maps)
    while True:
        nxt=maps|{''.join(a[ORDER.index(x)] for x in b) for a,b in product(maps,repeat=2)}
        if nxt==maps:return maps
        maps=nxt
def audit():
    for i,j in product(range(4),repeat=2):
        assert new_and(State[ORDER[i]],State[ORDER[j]]).name==NEW_AND[i][j]
    c=composition_closure(RAW.values())
    branch=''.join(new_and(State[x],unary("X_rev",State[x])).name for x in ORDER)
    d=composition_closure(c|{branch})
    return {"named_unary":len(RAW),"unique_unary":len(set(RAW.values())),
            "unary_chain":len(c),"with_branch_and":len(d),"and_cases":16}
def gate_candidates(examples, names):
    """Supervised elimination; no guessing if several gates remain."""
    examples=list(examples)
    scores={}
    for name in names:
        try:
            scores[name]=sum(evaluate(name, xs)==y for xs,y in examples)
        except ValueError:
            continue
    return {"examples":len(examples),"scores":scores,
            "consistent":sorted(k for k,v in scores.items() if v==len(examples))}
