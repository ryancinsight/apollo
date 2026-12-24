"""Generate legendre.tsv with Python 3 and mpmath 1.3, or use --full for all rows.

Direct differentiated Rodrigues polynomial, not the Bonnet recurrence.
Use the exact binary64 input and round only at output. Parity and poles
are exact. Run from this directory and redirect stdout to legendre.tsv.
"""
import math
import sys
import mpmath as mp

mp.mp.dps = 120
fac = math.factorial
grid = [0.0, 0.03125, 0.125, 0.3, 0.5, 0.731, 0.875, 0.97,
        0.999, 0.999999, 1 - 1e-8, 1 - 1e-10, 1 - 1e-12,
        math.nextafter(1.0, 0.0), 1.0]


def reference(l, m, x):
    if x == 1:
        return mp.mpf(int(m == 0))
    # Coefficient of x^(l - 2k - m) after taking m derivatives of P_l.
    p = mp.mpf(0)
    for k in range((l - m) // 2 + 1):
        a = fac(2*l-2*k) // (fac(k)*fac(l-k)*fac(l-2*k-m))
        p = p * (x*x) + (-1)**k * a
    if (l-m) % 2:
        p *= x
    return (-1)**m * mp.ldexp(p, -l) * mp.power(1-x*x, mp.mpf(m)/2)


for l in range(86):
    for m in range(l+1):
        for i, x in enumerate(grid):
            if '--full' not in sys.argv:
                if not ((l,m,i) in [(84,5,5),(60,2,6),(85,1,8),(85,54,13)]
                        or (m == l//2 and i == 1+l%9)
                        or (l in [1, 32, 64, 85] and m in [0, 1, 49, 50, 51, l-1, l]
                            and i in [0, 6, 9, 10, 11, 12, 13, 14])):
                    continue
            y = reference(l, m, mp.mpf(x))
            for sign in ([1, -1] if x else [1]):
                z = y * (sign ** (l+m))
                print(l, m, repr(sign*x), repr(float(z)), mp.nstr(z, 42), sep='\t')
