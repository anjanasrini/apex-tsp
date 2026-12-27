#!/usr/bin/env python3
"""Independent exact TSPLIB verifier supporting both EUC_2D and CEIL_2D."""
import sys
from math import sqrt, ceil

pts = {}
ceil2d = False
sec = False
for line in open(sys.argv[1]):
    if not sec:
        if 'CEIL_2D' in line:
            ceil2d = True
        if line.startswith('NODE_COORD_SECTION'):
            sec = True
        continue
    p = line.split()
    if len(p) < 3 or p[0] == 'EOF':
        break
    pts[int(p[0])] = (float(p[1]), float(p[2]))

def d(a, b):
    s = sqrt((pts[a][0] - pts[b][0]) ** 2 + (pts[a][1] - pts[b][1]) ** 2)
    return int(ceil(s)) if ceil2d else int(s + 0.5)

for f in sys.argv[2:]:
    t = [int(x) for x in open(f).read().split() if x.lstrip('-').isdigit()]
    if t and t[-1] == -1:
        t.pop()
    ok = len(t) == len(pts) and set(t) == set(pts)
    L = sum(d(a, b) for a, b in zip(t, t[1:] + t[:1])) if ok else None
    print(f, 'VALID' if ok else 'INVALID', L, '(CEIL_2D)' if ceil2d else '(EUC_2D)')
