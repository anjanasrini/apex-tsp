#!/usr/bin/env python3
"""Universal (EUC_2D + CEIL_2D, dynamic bounding-box) 2-pass overlapping 4.5k-window grid polish."""
import sys, os, math, time, shutil, tempfile, subprocess

def read_tsp(f):
    xs, ys = [], []
    ceil2d = False
    sec = False
    for line in open(f):
        if not sec:
            if 'CEIL_2D' in line:
                ceil2d = True
            if line.startswith('NODE_COORD_SECTION'):
                sec = True
            continue
        p = line.split()
        if len(p) < 3 or p[0] == 'EOF':
            break
        xs.append(float(p[1]))
        ys.append(float(p[2]))
    return xs, ys, ceil2d

def read_tour(f):
    return [int(l) - 1 for l in open(f).read().split() if l.lstrip('-').isdigit() and int(l) >= 1]

def dist(xs, ys, a, b, ceil2d):
    s = math.sqrt((xs[a] - xs[b]) ** 2 + (ys[a] - ys[b]) ** 2)
    return int(math.ceil(s)) if ceil2d else int(s + 0.5)

def tour_len(xs, ys, t, ceil2d):
    n = len(t)
    return sum(dist(xs, ys, t[i], t[(i + 1) % n], ceil2d) for i in range(n))

def write_tour(f, t):
    with open(f, 'w') as h:
        for c in t:
            h.write(f'{c + 1}\n')

def polish_window(geaxm2, xs, ys, ceil2d, t, M, secs, seed, cx, cy):
    n = len(t)
    inside = [False] * n
    order = sorted(range(n), key=lambda i: max(abs(xs[i] - cx), abs(ys[i] - cy)))
    for i in order[:M]:
        inside[i] = True
    k0 = next(i for i in range(n) if inside[t[i]] and not inside[t[i - 1]])
    tr = t[k0:] + t[:k0]
    runs, stretches = [], []
    i = 0
    while i < n:
        r = []
        while i < n and inside[tr[i]]:
            r.append(tr[i]); i += 1
        s = []
        while i < n and not inside[tr[i]]:
            s.append(tr[i]); i += 1
        runs.append(r); stretches.append(s)
    sub = [c for r in runs for c in r]
    idx = {c: j for j, c in enumerate(sub)}
    fixed = []
    for j, r in enumerate(runs):
        nxt = runs[(j + 1) % len(runs)]
        fixed.append((r[-1], nxt[0], stretches[j]))
    pairs = set()
    for a, b, _ in fixed:
        pk = (min(a, b), max(a, b))
        if a == b or pk in pairs:
            return t, None
        pairs.add(pk)
    for r in runs:
        for a, b in zip(r, r[1:]):
            if (min(a, b), max(a, b)) in pairs:
                return t, None

    d = tempfile.mkdtemp(prefix='fp_', dir='.')
    try:
        etype = 'CEIL_2D' if ceil2d else 'EUC_2D'
        with open(f'{d}/sub.tsp', 'w') as h:
            h.write(f'NAME: fp\nTYPE: TSP\nDIMENSION: {len(sub)}\nEDGE_WEIGHT_TYPE: {etype}\nNODE_COORD_SECTION\n')
            for j, c in enumerate(sub):
                h.write(f'{j + 1} {xs[c]:.6f} {ys[c]:.6f}\n')
        with open(f'{d}/fix.txt', 'w') as h:
            for a, b, _ in fixed:
                h.write(f'{idx[a] + 1} {idx[b] + 1}\n')
        with open(f'{d}/seed.tour', 'w') as h:
            for c in sub:
                h.write(f'{idx[c] + 1}\n')

        env = dict(os.environ, FIX=f'{d}/fix.txt')
        env.setdefault('OMP_NUM_THREADS', '6')
        env.setdefault('MULTI', '1000')
        env.setdefault('MULTI2', '1')
        env.setdefault('SWITCH', '0')
        env.setdefault('STALL1', '6')
        env.setdefault('POOLK', '12')
        env.setdefault('TABUIT', '8')
        env.setdefault('NBK', '5')
        env.setdefault('KNM', '10')
        env.setdefault('MSCAN', '0')
        env.setdefault('REFRESH', '4')
        env.setdefault('RMUT', '10')

        subprocess.run([geaxm2, f'{d}/sub.tsp', str(secs), str(seed), f'{d}/out.tour', '100', '30', f'{d}/seed.tour'],
                       env=env, stdout=open(f'{d}/log', 'w'), stderr=subprocess.STDOUT)
        if not os.path.exists(f'{d}/out.tour'):
            return t, None
        so = [sub[j] for j in read_tour(f'{d}/out.tour')]
        if len(so) != len(sub):
            return t, None
        fx = {}
        for a, b, s in fixed:
            fx[(a, b)] = s
            fx[(b, a)] = s[::-1]
        res = []
        for j in range(len(so)):
            a, b = so[j], so[(j + 1) % len(so)]
            res.append(a)
            if (a, b) in fx:
                res.extend(fx[(a, b)])
        if len(res) != n or len(set(res)) != n:
            return t, None
        return res, tour_len(xs, ys, res, ceil2d)
    finally:
        shutil.rmtree(d, ignore_errors=True)

def main():
    inst, tin, tout = sys.argv[1:4]
    secs = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
    M = int(sys.argv[5]) if len(sys.argv) > 5 else 4500
    _here = os.path.dirname(os.path.abspath(__file__)); geaxm2 = os.path.join(_here, 'geaxm2') if os.path.exists(os.path.join(_here, 'geaxm2')) else os.path.join(_here, '..', 'geaxm2')

    t0 = time.time()
    xs, ys, ceil2d = read_tsp(inst)
    t = read_tour(tin)
    cur_len = tour_len(xs, ys, t, ceil2d)
    write_tour(tout, t)
    print(f'[fast_polish_any] start {tin} -> {tout} len={cur_len} ({("CEIL_2D" if ceil2d else "EUC_2D")}) secs={secs} M={M}', flush=True)

    mnx, mxx = min(xs), max(xs)
    mny, mxy = min(ys), max(ys)
    dx, dy = mxx - mnx, mxy - mny
    passes = [
        (1, [(mnx + dx * (k + 0.5) / 5.0, mny + dy * (j + 0.5) / 5.0, k, j) for k in range(5) for j in range(5)]),
        (2, [(mnx + dx * (k + 1.0) / 5.0, mny + dy * (j + 1.0) / 5.0, k, j) for k in range(4) for j in range(4)]),
    ]
    w_idx = 0
    for pnum, centers in passes:
        p_start = cur_len
        for cx, cy, gx, gy in centers:
            w_idx += 1
            res, new_len = polish_window(geaxm2, xs, ys, ceil2d, t, M, secs, pnum * 1000 + w_idx, cx, cy)
            if new_len is not None and new_len < cur_len:
                delta = new_len - cur_len
                cur_len = new_len
                t = res
                write_tour(tout, t)
                print(f'  pass {pnum} cell {gx},{gy} ({cx:.0f},{cy:.0f}): -> {cur_len} ({delta}) [{time.time()-t0:.0f}s]', flush=True)
        print(f'[fast_polish_any] pass {pnum} done: {p_start} -> {cur_len} (gain {p_start - cur_len}) in {time.time()-t0:.1f}s', flush=True)

    print(f'[fast_polish_any] FINAL {tout}: {cur_len} in {time.time()-t0:.1f}s', flush=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
