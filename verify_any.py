#!/usr/bin/env python3
"""Independent exact TSPLIB verifier supporting symmetric EUC_2D and CEIL_2D."""
import sys
from math import sqrt, ceil

if len(sys.argv) < 3:
    print("Usage: python3 verify_any.py <instance.tsp> <tour1.tour> [tour2.tour ...]", file=sys.stderr)
    sys.exit(2)

pts = {}
ceil2d = False
ewt = None
sec = False
with open(sys.argv[1]) as h:
    for line in h:
        if not sec:
            if 'EDGE_WEIGHT_TYPE' in line:
                ewt = (line.split(':', 1)[1] if ':' in line else line.split()[-1]).strip()
                if ewt == 'CEIL_2D':
                    ceil2d = True
                elif ewt != 'EUC_2D':
                    print(f'ERROR: unsupported EDGE_WEIGHT_TYPE "{ewt}" in {sys.argv[1]} (supports EUC_2D and CEIL_2D only)', file=sys.stderr)
                    sys.exit(2)
            if line.startswith('NODE_COORD_SECTION'):
                sec = True
            continue
        p = line.split()
        if len(p) < 3 or p[0] == 'EOF':
            break
        pts[int(p[0])] = (float(p[1]), float(p[2]))

if ewt is None:
    print(f'ERROR: missing EDGE_WEIGHT_TYPE header in {sys.argv[1]}', file=sys.stderr)
    sys.exit(2)

def d(a, b):
    s = sqrt((pts[a][0] - pts[b][0]) ** 2 + (pts[a][1] - pts[b][1]) ** 2)
    return int(ceil(s)) if ceil2d else int(s + 0.5)

all_ok = True
for f in sys.argv[2:]:
    t = [int(x) for x in open(f).read().split() if x.lstrip('-').isdigit()]
    if t and t[-1] == -1:
        t.pop()
    ok = len(t) == len(pts) and set(t) == set(pts)
    L = sum(d(a, b) for a, b in zip(t, t[1:] + t[:1])) if ok else None
    print(f, 'VALID' if ok else 'INVALID', L, '(CEIL_2D)' if ceil2d else '(EUC_2D)')
    if not ok:
        all_ok = False
sys.exit(0 if all_ok else 1)
