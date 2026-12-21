#!/usr/bin/env python3
"""e-NOXAN ladder / A2.4 reference revision. Python 3, standard library only."""
from fractions import Fraction
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_UP
from math import gcd

SCALES = (1, 70, 566, 3754)
RECIP = {70: (59919, 22), 566: (14821, 23), 3754: (71507, 28)}
# REV: deliberate bias in OUTPUT ticks, not an accidental reciprocal error.
# 1/64 is a provisional tuning parameter, not a recovered historical value.
BIAS = Fraction(1, 64)


def mul_scale(x, s):
    if s == 1: return x
    if s == 70: return (x << 6) + (x << 2) + (x << 1)
    if s == 566: return (x << 9) + (x << 5) + (x << 4) + (x << 2) + (x << 1)
    if s == 3754: return (x << 12) - (x << 8) - (x << 6) - (x << 4) - (x << 2) - (x << 1)
    raise ValueError('unknown scale')


def divmod_scale(x, d):
    # REV: reciprocal ceil alone is NOT exact for unrestricted inputs.
    # Work on magnitude, then restore Python floor-division semantics.
    if d == 1: return x, 0
    m, k = RECIP[d]
    a = abs(x)
    q = (a * m) >> k
    r = a - mul_scale(q, d)
    if r < 0:
        q -= 1
        r += d
    # REV: bounded correction; huge integers use exact fallback, never a long loop.
    if not 0 <= r < d:
        q, r = divmod(a, d)
    if x < 0:
        return (-q-1, d-r) if r else (-q, 0)
    return q, r


def convert(x, src, dst, mode='upbias', bias=BIAS):
    if src not in SCALES or dst not in SCALES: raise ValueError('unknown scale')
    if not isinstance(x, int): raise TypeError('integer input required')
    q, r = divmod_scale(mul_scale(x, dst), src)
    if mode == 'floor': return q
    if mode == 'ceil': return q + int(r != 0)
    if mode == 'neutral': return q + int(2*r >= src)  # ties toward +infinity
    if mode == 'upbias':
        b = Fraction(bias)
        if not 0 <= b < Fraction(1, 2): raise ValueError('bias outside [0, 1/2)')
        # REV: move rounding threshold down by b ticks; only q or q+1.
        return q + int(2*r*b.denominator >= src*(b.denominator-2*b.numerator))
    raise ValueError('unknown rounding mode')


def ladder_70_to_566(x): return convert(x, 70, 566)
def ladder_566_to_3754(x): return convert(x, 566, 3754)
def ladder_3754_to_70(x): return convert(x, 3754, 70)

# REV: regenerate table; sqrt2_div_pi historical name actually meant sqrt(2/pi).
# Decimal literals are reference approximations, not certified interval proofs.
with localcontext() as ctx:
    ctx.prec = 60
    D = Decimal
    pi = D('3.14159265358979323846264338327950288419716939937510')
    e = D(1).exp()
    TRUE_VALUES = dict(pi=pi, e=e, sqrt2=D(2).sqrt(), sqrt3=D(3).sqrt(), sqrt5=D(5).sqrt(),
        ln2=D(2).ln(), log2e=1/D(2).ln(), log10e=1/D(10).ln(), inv_e=1/e,
        sqrt2_div_pi=(2/pi).sqrt(), feigenbaum_delta=D('4.66920160910299'),
        feigenbaum_alpha=D('2.502907875095892'), catalan_G=D('0.915965594177219'),
        apery_zeta3=D('1.202056903159594'), fine_structure=1/D('137.035999084'),
        koch_dim=D(4).ln()/D(3).ln())
    FIXED_CONST = {name: {s: {mode: int((v*s).to_integral_value(rounding=rounding))
        for mode, rounding in [('floor', ROUND_FLOOR), ('neutral', ROUND_HALF_UP), ('ceil', ROUND_CEILING)]}
        for s in SCALES} for name,v in TRUE_VALUES.items()}


def verify():
    for d,(m,k) in RECIP.items():
        assert m == ((1<<k)+d-1)//d
        for x in list(range(-200000,200001)) + [-(1<<128), 1<<128, -(1<<63), (1<<63)-1]:
            assert divmod_scale(x,d) == divmod(x,d)
            assert mul_scale(x,d) == x*d
    print('division and multiplication: PASS')
    print('src -> dst | neutral mean | biased mean | biased max abs (output ticks)')
    for src in SCALES:
        for dst in SCALES:
            if src == dst: continue
            period = src//gcd(src,dst)
            en, eb = [], []
            for x in range(period):
                v = Fraction(x*dst,src)
                n = convert(x,src,dst,'neutral')
                b = convert(x,src,dst)
                lo, hi = convert(x,src,dst,'floor'), convert(x,src,dst,'ceil')
                assert lo <= v <= hi and lo <= n <= b <= hi
                assert convert(x-period,src,dst) == b-dst//gcd(src,dst)
                en.append(n-v); eb.append(b-v)
            assert sum(eb) >= sum(en) >= 0
            print(f'{src:4} -> {dst:4} | {float(sum(en)/period):+.8f} | {float(sum(eb)/period):+.8f} | {float(max(map(abs,eb))):.8f}')
    for x in range(-10000,10001):
        assert ladder_3754_to_70(ladder_566_to_3754(ladder_70_to_566(x))) == x
    print('round trip -10000..10000: PASS')
    for name, table in FIXED_CONST.items():
        print(name, table)

if __name__ == '__main__':
    verify()
