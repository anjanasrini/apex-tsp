#!/usr/bin/env python3
"""Independent check: verify.py inst.tsp tour... -> permutation validity + EUC_2D length (integer arithmetic, no solver code)."""
import sys
from math import sqrt
pts = {}; sec = False
for line in open(sys.argv[1]):
    if line.startswith('NODE_COORD_SECTION'): sec = True; continue
    if sec:
        p = line.split()
        if len(p) < 3: break
        pts[int(p[0])] = (float(p[1]), float(p[2]))
for f in sys.argv[2:]:
    t = [int(x) for x in open(f).read().split() if x.lstrip('-').isdigit()]
    if t and t[-1] == -1: t.pop()
    ok = len(t) == len(pts) and set(t) == set(pts)
    L = sum(int(sqrt((pts[a][0]-pts[b][0])**2 + (pts[a][1]-pts[b][1])**2) + 0.5) for a, b in zip(t, t[1:] + t[:1])) if ok else None
    print(f, 'VALID' if ok else 'INVALID', L)
