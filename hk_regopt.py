#!/usr/bin/env python3
"""HK-guided region re-optimisation using geaxm2 + FRESHK + exact tourmerge_ilp + tunnel.
usage: python3 hk_regopt.py inst.tsp tour_in tour_out M secs pop seed cx cy
env: SHAPE=cheb|euc|man|ell|ell9  ANG=radians  FRESHK=2  FRESHT=secs
"""
import sys, math, os, subprocess, tempfile, shutil

def read_tsp(f):
    xs, ys = [], []
    sec = False
    for line in open(f):
        if not sec:
            if line.startswith('NODE_COORD_SECTION'):
                sec = True
            continue
        p = line.split()
        if len(p) < 3:
            break
        xs.append(float(p[1]))
        ys.append(float(p[2]))
    return xs, ys

def read_tour(f):
    return [int(l) - 1 for l in open(f) if l.strip() and int(l) >= 1]

def dist(xs, ys, a, b):
    return int(math.sqrt((xs[a] - xs[b]) ** 2 + (ys[a] - ys[b]) ** 2) + 0.5)

def tour_len(xs, ys, t):
    n = len(t)
    return sum(dist(xs, ys, t[i], t[(i + 1) % n]) for i in range(n))

def main():
    inst, tin, tout, M, secs, pop, seed, cx, cy = sys.argv[1:10]
    D_dir = os.path.dirname(os.path.abspath(__file__))
    geaxm2 = os.path.join(D_dir, 'geaxm2')
    tunnel_bin = os.path.join(D_dir, 'tunnel')
    ilp_py = os.path.join(D_dir, 'tourmerge_ilp.py')

    M, pop, seed = int(M), int(pop), int(seed)
    cx, cy = float(cx), float(cy)
    xs, ys = read_tsp(inst)
    t = read_tour(tin)
    n = len(t)
    inside = [False] * n
    sh = os.environ.get('SHAPE', 'cheb')
    ang = float(os.environ.get('ANG', '0'))
    ca, sa = math.cos(ang), math.sin(ang)

    if sh == 'twin':
        cx2 = float(os.environ['CX2'])
        cy2 = float(os.environ['CY2'])
        o1 = sorted(range(n), key=lambda i: (xs[i] - cx) ** 2 + (ys[i] - cy) ** 2)
        o2 = sorted(range(n), key=lambda i: (xs[i] - cx2) ** 2 + (ys[i] - cy2) ** 2)
        half = M // 2
        for i in o1[:half]:
            inside[i] = True
        cnt = sum(inside)
        for i in o2:
            if cnt >= M:
                break
            if not inside[i]:
                inside[i] = True
                cnt += 1
    elif sh == 'triple':
        cx2, cy2 = float(os.environ['CX2']), float(os.environ['CY2'])
        cx3, cy3 = float(os.environ['CX3']), float(os.environ['CY3'])
        o1 = sorted(range(n), key=lambda i: (xs[i] - cx) ** 2 + (ys[i] - cy) ** 2)
        o2 = sorted(range(n), key=lambda i: (xs[i] - cx2) ** 2 + (ys[i] - cy2) ** 2)
        o3 = sorted(range(n), key=lambda i: (xs[i] - cx3) ** 2 + (ys[i] - cy3) ** 2)
        third = M // 3
        for i in o1[:third]:
            inside[i] = True
        cnt = sum(inside)
        for i in o2:
            if cnt >= 2 * third:
                break
            if not inside[i]:
                inside[i] = True
                cnt += 1
        for i in o3:
            if cnt >= M:
                break
            if not inside[i]:
                inside[i] = True
                cnt += 1
    elif sh == 'seg':
        s0 = int(cx) % n
        for k in range(M):
            inside[t[(s0 + k) % n]] = True
    elif sh == 'seg2':
        s0 = int(cx) % n
        s1 = int(cy) % n
        half = M // 2
        for k in range(half):
            inside[t[(s0 + k) % n]] = True
        cnt = sum(inside)
        k = 0
        while cnt < M and k < n:
            c = t[(s1 + k) % n]
            if not inside[c]:
                inside[c] = True
                cnt += 1
            k += 1
    elif sh == 'corridor':
        import numpy as np
        from scipy.spatial import cKDTree
        s0 = int(cx) % n
        L = int(os.environ.get('CORR_L', '4000'))
        seg = [t[(s0 + k) % n] for k in range(L)]
        tree = cKDTree(np.c_[[xs[c] for c in seg], [ys[c] for c in seg]])
        dd, _ = tree.query(np.c_[xs, ys])
        for i in np.argsort(dd)[:M]:
            inside[int(i)] = True
    elif sh == 'band':
        cx2, cy2 = float(os.environ['CX2']), float(os.environ['CY2'])
        dx, dy = cx2 - cx, cy2 - cy
        l2 = max(1e-9, dx * dx + dy * dy)
        def seg_d2(i):
            tproj = ((xs[i] - cx) * dx + (ys[i] - cy) * dy) / l2
            if tproj < 0.0: tproj = 0.0
            elif tproj > 1.0: tproj = 1.0
            px, py = cx + tproj * dx, cy + tproj * dy
            return (xs[i] - px) ** 2 + (ys[i] - py) ** 2
        order = sorted(range(n), key=seg_d2)
        for i in order[:M]:
            inside[i] = True
    else:
        def key(i):
            dx, dy = xs[i] - cx, ys[i] - cy
            u, v = ca * dx - sa * dy, sa * dx + ca * dy
            if sh == 'euc': return u * u + v * v
            if sh == 'man': return abs(u) + abs(v)
            if sh == 'ell': return u * u + 4 * v * v
            if sh == 'ell9': return u * u + 9 * v * v
            return max(abs(u), abs(v))

        order = sorted(range(n), key=key)
        for i in order[:M]:
            inside[i] = True

    k0 = next(i for i in range(n) if inside[t[i]] and not inside[t[i - 1]])
    t = t[k0:] + t[:k0]
    runs, stretches = [], []
    i = 0
    while i < n:
        r = []
        while i < n and inside[t[i]]:
            r.append(t[i]); i += 1
        s = []
        while i < n and not inside[t[i]]:
            s.append(t[i]); i += 1
        runs.append(r); stretches.append(s)
    sub = [c for r in runs for c in r]
    idx = {c: j for j, c in enumerate(sub)}
    fixed = []
    for j, r in enumerate(runs):
        nxt = runs[(j + 1) % len(runs)]
        fixed.append((r[-1], nxt[0], stretches[j]))
    pairs = set()
    for a, b, _ in fixed:
        kpair = (min(a, b), max(a, b))
        if a == b or kpair in pairs:
            print('SKIP degenerate window')
            return 2
        pairs.add(kpair)
    for r in runs:
        for a, b in zip(r, r[1:]):
            if (min(a, b), max(a, b)) in pairs:
                print('SKIP degenerate window')
                return 2

    old = tour_len(xs, ys, t)
    d = tempfile.mkdtemp(prefix='hkreg', dir='.')
    try:
        with open(f'{d}/sub.tsp', 'w') as h:
            h.write(f'NAME: sub\nTYPE: TSP\nDIMENSION: {len(sub)}\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n')
            for j, c in enumerate(sub):
                h.write(f'{j + 1} {xs[c]:.0f} {ys[c]:.0f}\n')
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
        env.setdefault('STALL1', '8')
        env.setdefault('SMART', '4')
        env.setdefault('POOLK', '18')
        env.setdefault('TABUIT', '8')
        env.setdefault('NBK', '5')
        env.setdefault('KNM', '10')
        env.setdefault('MSCAN', '0')
        env.setdefault('DESLACK', '15')
        env.setdefault('ABORTMARGIN', '40')
        env.setdefault('REFRESH', '10')

        fx_map = {}
        for a, b, s in fixed:
            fx_map[(a, b)] = s
            fx_map[(b, a)] = s[::-1]

        def splice(sub_f):
            so = [sub[j] for j in read_tour(sub_f)]
            if len(so) != len(sub):
                return None, None
            res = []
            for j in range(len(so)):
                a, b = so[j], so[(j + 1) % len(so)]
                res.append(a)
                if (a, b) in fx_map:
                    res.extend(fx_map[(a, b)])
            if len(res) != n or len(set(res)) != n:
                return None, None
            return res, tour_len(xs, ys, res)

        # Optional sparse Held-Karp suspect edge list inside this window for basin escape
        hk_pen_f = None
        hk_edges_path = os.path.join(D_dir, 'runs', 'hk_edges.txt')
        if os.path.exists(hk_edges_path):
            pen_pairs = []
            max_pen = int(os.environ.get('HK_PEN_MAX', '400'))
            min_alpha = float(os.environ.get('HK_PEN_MIN_ALPHA', '0.8'))
            for ln in open(hk_edges_path):
                p = ln.split()
                if len(p) < 3:
                    continue
                u, v, al = int(p[0]) - 1, int(p[1]) - 1, float(p[2])
                if al < min_alpha:
                    break
                if u in idx and v in idx and (u, v) not in fx_map:
                    pen_pairs.append((idx[u] + 1, idx[v] + 1))
                    if len(pen_pairs) >= max_pen:
                        break
            if pen_pairs:
                hk_pen_f = f'{d}/hk_pen.txt'
                with open(hk_pen_f, 'w') as h:
                    for a, b in pen_pairs:
                        h.write(f'{a} {b}\n')

        fk = int(os.environ.get('FRESHK', '2'))
        ft = float(os.environ.get('FRESHT', str(int(secs) // (fk + 1))))
        pen_str = os.environ.get('PEN_LIST', '')
        pen_list = [int(x) for x in pen_str.split(',') if x.strip()] if pen_str else []
        alts_sub = []
        alts_full = []
        best_res, best_len = None, old

        for q in range(fk):
            pen = pen_list[q] if q < len(pen_list) else 0
            env_q = dict(env)
            env_q.pop('PEN_TOUR', None)
            env_q.pop('PEN_EDGES', None)
            env_q.pop('PENALTY', None)
            if pen != 0 and hk_pen_f is not None:
                env_q['PEN_EDGES'] = hk_pen_f
                env_q['PENALTY'] = str(pen)
            subprocess.run([geaxm2, f'{d}/sub.tsp', str(ft), str(seed * 31 + q), f'{d}/alt{q}.tour', str(pop), '30'],
                           env=env_q, stdout=open(f'{d}/alog{q}', 'w'), stderr=subprocess.STDOUT)
            alog = open(f'{d}/alog{q}').read().strip().splitlines()
            s2_line = next((ln for ln in alog if 'stage 2' in ln), 'no stage 2')
            tail_line = alog[-2] if len(alog) >= 2 else (alog[-1] if alog else '')
            if os.path.exists(f'{d}/alt{q}.tour'):
                alts_sub.append(f'{d}/alt{q}.tour')
                r_full, l_full = splice(f'{d}/alt{q}.tour')
                if r_full is not None:
                    af = f'{d}/full_alt{q}.tour'
                    with open(af, 'w') as h:
                        for c in r_full:
                            h.write(f'{c + 1}\n')
                    alts_full.append(af)
                    if l_full <= old + 150:
                        os.makedirs(os.path.join(D_dir, 'runs', 'alts'), exist_ok=True)
                        keep_af = os.path.join(D_dir, 'runs', 'alts', f'w{seed}_alt{q}.tour')
                        with open(keep_af, 'w') as h:
                            for c in r_full:
                                h.write(f'{c + 1}\n')
                    ptag = f' pen={pen}' if pen != 0 else ''
                    print(f'  [fresh {q}{ptag}] M={len(sub)} len={l_full} (delta {l_full - old}) | {s2_line} | {tail_line}')
                    sys.stdout.flush()
                    if l_full < best_len:
                        best_len = l_full
                        best_res = r_full

        rem = max(80.0, float(secs) - fk * ft)
        env_rec = dict(env)
        env_rec.pop('PEN_TOUR', None)
        env_rec.pop('PENALTY', None)
        env_rec.setdefault('SEEDMUT', '15')
        env_rec['DESLACK'] = os.environ.get('REC_DESLACK', '25')
        env_rec['ABORTMARGIN'] = os.environ.get('REC_ABORTMARGIN', '50')
        env_rec['KNM'] = os.environ.get('REC_KNM', '16')
        env_rec['POOLK'] = os.environ.get('REC_POOLK', '16')
        subprocess.run([geaxm2, f'{d}/sub.tsp', str(rem), str(seed), f'{d}/out.tour', str(pop), '30', f'{d}/seed.tour'] + alts_sub,
                       env=env_rec, stdout=open(f'{d}/log', 'w'), stderr=subprocess.STDOUT)
        if os.path.exists(f'{d}/out.tour'):
            r_full, l_full = splice(f'{d}/out.tour')
            if r_full is not None:
                rf = f'{d}/full_recomb.tour'
                with open(rf, 'w') as h:
                    for c in r_full:
                        h.write(f'{c + 1}\n')
                alts_full.append(rf)
                print(f'  [recomb] M={len(sub)} len={l_full} (delta {l_full - old})')
                if l_full < best_len:
                    best_len = l_full
                    best_res = r_full

        if alts_full:
            # Exact HiGHS ILP recombination over tin + alts_full
            ilp_out = f'{d}/ilp.tour'
            subprocess.run(['/usr/local/bin/python3.11', ilp_py, inst, tin, ilp_out, '0', '30', '30'] + alts_full,
                           stdout=open(f'{d}/ilp.log', 'w'), stderr=subprocess.STDOUT)
            if os.path.exists(ilp_out):
                ir = read_tour(ilp_out)
                if len(ir) == n:
                    il = tour_len(xs, ys, ir)
                    print(f'  [ilp] len={il} (delta {il - old})')
                    if il < best_len:
                        best_len = il
                        best_res = ir

            # Tunnel recombination
            tun_out = f'{d}/tun.tour'
            subprocess.run([tunnel_bin, inst, tin, tun_out] + alts_full,
                           env=dict(os.environ, OMP_NUM_THREADS='6'),
                           stdout=open(f'{d}/tun.log', 'w'), stderr=subprocess.STDOUT)
            if os.path.exists(tun_out):
                tr = read_tour(tun_out)
                if len(tr) == n:
                    tl = tour_len(xs, ys, tr)
                    if tl < best_len:
                        best_len = tl
                        best_res = tr

        print(f'window M={len(sub)} runs={len(runs)} sh={sh} cx={cx:.0f} cy={cy:.0f} old={old} best={best_len}')
        if best_res is not None and best_len < old:
            with open(tout, 'w') as h:
                for c in best_res:
                    h.write(f'{c + 1}\n')
            return 0
        return 1
    finally:
        shutil.rmtree(d, ignore_errors=True)

if __name__ == '__main__':
    sys.exit(main())
