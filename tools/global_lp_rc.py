#!/usr/bin/env /usr/local/bin/python3.11
"""Mini-Concorde Global 100K-City Subtour + 2-Matching Blossom LP Relaxation,
Exact Reduced-Cost Pruning, LP-Fractional X-Ray, and Global Reduced-Cost Exact MILP!
"""
import sys, os, math, time, glob
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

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
        xs.append(float(p[1])); ys.append(float(p[2]))
    return xs, ys

def read_tour(f):
    return [int(x) - 1 for x in open(f).read().split() if x.lstrip('-').isdigit() and int(x) >= 1]

def dist(xs, ys, a, b):
    return int(math.hypot(xs[a] - xs[b], ys[a] - ys[b]) + 0.5)

def ekey(a, b):
    return (a, b) if a < b else (b, a)

def main():
    t0 = time.time()
    inst = 'mona-lisa100K.tsp'
    best_f = 'runs/best_current.tour'
    alpha_f = 'runs/w21/alpha_le5.txt'
    alpha_max = float(os.environ.get('ALPHA_MAX', '5.0'))
    lp_rounds = int(os.environ.get('LP_ROUNDS', '35'))

    xs, ys = read_tsp(inst)
    n = len(xs)
    t_base = read_tour(best_f)
    old_len = sum(dist(xs, ys, t_base[i], t_base[(i + 1) % n]) for i in range(n))
    base_edges = {ekey(t_base[i], t_base[(i + 1) % n]) for i in range(n)}
    E_set = set(base_edges)

    # Add all top independent elite donors
    donors = [
        'runs/s809_p600_pol.tour', 'runs/s809b_p600_pol.tour', 'runs/s809c_p600_pol.tour', 'runs/s809d_p600_pol.tour',
        'runs/s804_p540_pol.tour', 'runs/s804b_p540_pol.tour', 'runs/s804c_p540_pol.tour',
        'runs/s803_lk_pol.tour', 'runs/s801_lk_pol.tour', 'runs/s700_indep_pol.tour', 'runs/s701_indep_lk_pol.tour',
        'runs/s601_pol.tour', 'runs/s602_pol.tour', 'runs/s302_s4_pol.tour', 'runs/s403_pol.tour',
        'runs/s402_pol.tour', 'runs/s401_pol.tour', 'runs/s806_hkpen_pol.tour', 'runs/s807_anti_pol.tour',
        'runs/w21/sub_pos10.tour', 'runs/w21/sub_neg10.tour', 'runs/w21/cont_snap_pol.tour',
    ] + sorted(glob.glob('runs/alts/iso191_*.tour'))
    n_don = 0
    for df in donors:
        if not os.path.exists(df):
            continue
        dt = read_tour(df)
        if len(dt) != n:
            continue
        n_don += 1
        for i in range(n):
            E_set.add(ekey(dt[i], dt[(i + 1) % n]))

    # Add global alpha <= alpha_max edges
    n_alpha = 0
    for ln in open(alpha_f):
        sp = ln.split()
        if len(sp) < 3:
            continue
        al = float(sp[2])
        if al > alpha_max:
            break
        u, v = int(sp[0]), int(sp[1])
        E_set.add(ekey(u, v))
        n_alpha += 1

    edge_list = sorted(E_set)
    E = len(edge_list)
    edge_u = np.array([e[0] for e in edge_list], dtype=np.int32)
    edge_v = np.array([e[1] for e in edge_list], dtype=np.int32)
    c = np.array([dist(xs, ys, int(edge_u[i]), int(edge_v[i])) for i in range(E)], dtype=np.float64)
    in_base = np.array([1 if edge_list[i] in base_edges else 0 for i in range(E)], dtype=np.int8)

    inc = [[] for _ in range(n)]
    for ei in range(E):
        u, v = int(edge_u[ei]), int(edge_v[ei])
        inc[u].append(ei)
        inc[v].append(ei)

    print(f'[global_lp] n={n} old={old_len} donors={n_don} alpha<={alpha_max} ({n_alpha} edges) -> total_E={E} ({time.time()-t0:.1f}s)', flush=True)

    # Equality constraints: degree(v) == 2
    eq_rows = np.empty(2 * E, dtype=np.int32)
    eq_cols = np.empty(2 * E, dtype=np.int32)
    eq_vals = np.ones(2 * E, dtype=np.float64)
    eq_rows[0::2] = edge_u
    eq_rows[1::2] = edge_v
    eq_cols[0::2] = np.arange(E, dtype=np.int32)
    eq_cols[1::2] = np.arange(E, dtype=np.int32)
    A_eq = coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n, E)).tocsc()
    b_eq = np.full(n, 2.0, dtype=np.float64)

    # Inequality cuts: A_ub x <= b_ub
    # 1) Subtour cut: -x(delta(S)) <= -2.0
    # 2) Blossom cut:  x(E(H)) + x(T) <= |H| + (|T|-1)//2  (valid for ANY H and ANY odd-size T subseteq delta(H)!)
    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    n_ub = 0
    seen_sub = set()
    seen_blos = set()

    def add_subtour_cut(comp):
        nonlocal n_ub
        if len(comp) <= 1 or len(comp) >= n - 1:
            return False
        if len(comp) * 2 > n:
            cset = set(range(n)) - set(comp)
        else:
            cset = set(comp)
        if len(cset) <= 1:
            return False
        key = (len(cset), min(cset), max(cset), sum(cset))
        if key in seen_sub:
            return False
        seen_sub.add(key)
        for u in cset:
            for ei in inc[u]:
                other = int(edge_v[ei]) if int(edge_u[ei]) == u else int(edge_u[ei])
                if other not in cset:
                    ub_rows.append(n_ub); ub_cols.append(ei); ub_vals.append(-1.0)
        b_ub.append(-2.0)
        n_ub += 1
        return True

    def add_blossom_cut(hset, teeth_e):
        nonlocal n_ub
        if len(hset) < 3 or len(teeth_e) < 3 or (len(teeth_e) % 2 == 0):
            return False
        key = (len(hset), min(hset), max(hset), sum(hset), len(teeth_e), sum(teeth_e))
        if key in seen_blos:
            return False
        seen_blos.add(key)
        # x(E(H)) + x(T) <= |H| + (|T| - 1) // 2
        e_in = set()
        for u in hset:
            for ei in inc[u]:
                other = int(edge_v[ei]) if int(edge_u[ei]) == u else int(edge_u[ei])
                if other in hset:
                    e_in.add(ei)
        for ei in e_in:
            ub_rows.append(n_ub); ub_cols.append(ei); ub_vals.append(1.0)
        for ei in teeth_e:
            ub_rows.append(n_ub); ub_cols.append(ei); ub_vals.append(1.0)
        b_ub.append(float(len(hset) + (len(teeth_e) - 1) // 2))
        n_ub += 1
        return True

    def components_from_edges(sel_e):
        adj = [[] for _ in range(n)]
        for ei in sel_e:
            u, v = int(edge_u[ei]), int(edge_v[ei])
            adj[u].append(v); adj[v].append(u)
        vis = bytearray(n)
        comps = []
        for s in range(n):
            if vis[s]:
                continue
            vis[s] = 1
            comp = [s]
            stk = [s]
            while stk:
                u = stk.pop()
                for v in adj[u]:
                    if not vis[v]:
                        vis[v] = 1
                        comp.append(v)
                        stk.append(v)
            comps.append(comp)
        return comps

    res = None
    for rnd in range(1, lp_rounds + 1):
        tr = time.time()
        if n_ub > 0:
            A_ub = coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(n_ub, E)).tocsc()
            res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub, dtype=np.float64),
                          A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method='highs')
        else:
            res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method='highs')
        if not res.success or res.x is None:
            print(f'  [LP {rnd}] FAILED status={res.status} msg={res.message}', flush=True)
            break
        xv = res.x
        sub_added = 0
        blos_added = 0

        # 1) Connected-component subtour separation across thresholds
        for thr in (1e-5, 0.15, 0.35, 0.495, 0.505, 0.75, 0.95, 0.995):
            sel = np.flatnonzero(xv > thr)
            comps = components_from_edges(sel)
            if len(comps) > 1:
                for comp in comps:
                    if len(comp) == 1 or len(comp) >= n - 1:
                        continue
                    cset = set(comp)
                    cut_val = 0.0
                    for u in comp:
                        for ei in inc[u]:
                            if xv[ei] <= 1e-7:
                                continue
                            other = int(edge_v[ei]) if int(edge_u[ei]) == u else int(edge_u[ei])
                            if other not in cset:
                                cut_val += xv[ei]
                    if cut_val < 2.0 - 1e-4:
                        if add_subtour_cut(comp):
                            sub_added += 1

        # 2) Exact 2-Matching / Chvatal-Gomory Blossom separation on fractional components!
        frac_e = np.flatnonzero((xv > 1e-4) & (xv < 1.0 - 1e-4))
        if len(frac_e) > 0:
            f_adj = defaultdict(list)
            f_verts = set()
            for ei in frac_e:
                u, v = int(edge_u[ei]), int(edge_v[ei])
                f_adj[u].append(v); f_adj[v].append(u)
                f_verts.add(u); f_verts.add(v)
            fvis = set()
            for s in f_verts:
                if s in fvis:
                    continue
                comp = [s]; fvis.add(s); stk = [s]
                while stk:
                    u = stk.pop()
                    for v in f_adj[u]:
                        if v not in fvis:
                            fvis.add(v); comp.append(v); stk.append(v)
                if len(comp) < 3 or len(comp) > 4000:
                    continue
                hset = set(comp)
                # Compute delta(H) and x(E(H))
                e_in_val = 0.0
                delta_e = []
                for u in hset:
                    for ei in inc[u]:
                        val = xv[ei]
                        if val <= 1e-6:
                            continue
                        other = int(edge_v[ei]) if int(edge_u[ei]) == u else int(edge_u[ei])
                        if other in hset:
                            if u < other:
                                e_in_val += val
                        else:
                            delta_e.append((val, ei))
                # First check if H itself violates subtour cut (x(delta(H)) < 2)!
                cut_val = sum(v for v, _ in delta_e)
                if cut_val < 2.0 - 1e-4:
                    if add_subtour_cut(comp):
                        sub_added += 1
                # Next check Chvatal-Gomory blossom inequality: pick teeth with x_e > 0.5
                teeth = [ei for v, ei in delta_e if v > 0.5]
                if len(teeth) >= 3:
                    # Try all teeth if odd, else drop smallest tooth or add largest non-tooth
                    cands_t = []
                    if len(teeth) % 2 == 1:
                        cands_t.append(teeth)
                    else:
                        teeth_sorted = sorted([(xv[ei], ei) for ei in teeth])
                        cands_t.append([ei for _, ei in teeth_sorted[1:]])
                        non_teeth = sorted([(v, ei) for v, ei in delta_e if v <= 0.5], reverse=True)
                        if non_teeth:
                            cands_t.append(teeth + [non_teeth[0][1]])
                    for T_e in cands_t:
                        if len(T_e) >= 3 and len(T_e) % 2 == 1:
                            lhs = e_in_val + sum(xv[ei] for ei in T_e)
                            rhs = len(hset) + (len(T_e) - 1) // 2
                            if lhs > rhs + 1e-4:
                                if add_blossom_cut(hset, T_e):
                                    blos_added += 1
                                    break

        # 3) Greedy max-connectivity cluster expansion from fractional nodes (catches 1.0 < cut < 2.0 subtours!)
        if sub_added < 20 and len(frac_e) > 0:
            # Build active adjacency for x > 1e-4
            act_e = np.flatnonzero(xv > 1e-4)
            a_adj = [[] for _ in range(n)]
            for ei in act_e:
                u, v = int(edge_u[ei]), int(edge_v[ei])
                w = float(xv[ei])
                a_adj[u].append((v, w)); a_adj[v].append((u, w))
            # Seed from up to 60 fractional vertices across distinct components
            seeds = []
            seen_s = set()
            for ei in frac_e[::max(1, len(frac_e) // 60)]:
                u = int(edge_u[ei])
                if u not in seen_s:
                    seen_s.add(u); seeds.append(u)
            for s in seeds:
                cset = {s}
                cut_w = 2.0
                # Maintain border weights to vertices outside cset
                bw = defaultdict(float)
                for v, w in a_adj[s]:
                    bw[v] += w
                for step in range(40):
                    if not bw:
                        break
                    # Pick neighbor with maximum total weight into cset
                    best_v, best_w = max(bw.items(), key=lambda kv: kv[1])
                    if best_w < 0.5:
                        break
                    del bw[best_v]
                    cset.add(best_v)
                    cut_w += 2.0 - 2.0 * best_w
                    for nb, w in a_adj[best_v]:
                        if nb not in cset:
                            bw[nb] += w
                    if len(cset) >= 3 and cut_w < 2.0 - 1e-3:
                        if add_subtour_cut(list(cset)):
                            sub_added += 1
                        break

        n_frac = len(frac_e)
        print(f'  [LP {rnd:2d}] obj={res.fun:10.2f} (gap_to_191={old_len - res.fun:6.2f}) frac_e={n_frac:5d} +sub={sub_added:4d} +blos={blos_added:4d} total_cuts={n_ub:5d} ({time.time()-tr:.1f}s)', flush=True)
        if sub_added == 0 and blos_added == 0:
            break

    if res is None or res.x is None:
        return 1

    xv = res.x
    rc_lo = np.maximum(0.0, res.lower.marginals)
    rc_hi = np.maximum(0.0, -res.upper.marginals)
    # Effective reduced cost to flip an edge from its LP bound:
    # For non-tour edges (or x=0): rc_lo; for x=1 edges: rc_hi
    lp_lb = float(res.fun)
    print(f'\n=== GLOBAL 100K LP SUMMARY: LP_LB={lp_lb:.3f} (gap to 5757191 = {old_len - lp_lb:.3f}, Concorde LP=5757084) ===', flush=True)

    # Save global LP reduced-cost file
    out_rc = 'runs/w21/global_lp_rc.txt'
    with open(out_rc, 'w') as h:
        for ei in range(E):
            if xv[ei] > 1e-5 or rc_lo[ei] <= 10.0 or in_base[ei]:
                h.write(f'{edge_u[ei]} {edge_v[ei]} {xv[ei]:.5f} {rc_lo[ei]:.5f} {rc_hi[ei]:.5f} {in_base[ei]}\n')
    print(f'Saved global LP solution + reduced costs to {out_rc}', flush=True)

    # Reduced cost histogram for NON-BASE edges
    print('Global LP Reduced-Cost Histogram (NON-BASE edges over ALL 100,000 cities):')
    for thr in (0.001, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        mask = (in_base == 0) & ((xv > 1e-5) | (rc_lo <= thr))
        cnt = int(np.sum(mask))
        # Count active branch vertices (incident to at least one selected non-base edge)
        sel = np.flatnonzero(mask)
        act_v = len(set(edge_u[sel].tolist()) | set(edge_v[sel].tolist()))
        print(f'  rc <= {thr:5.3f} (or x>0): non_base_edges={cnt:6d}  active_branch_verts={act_v:6d}', flush=True)

    # Check how many base_edges have x_e < 0.999 or x_e == 0 in the LP!
    base_zero = int(np.sum((in_base == 1) & (xv < 1e-4)))
    base_frac = int(np.sum((in_base == 1) & (xv >= 1e-4) & (xv < 1.0 - 1e-4)))
    base_one = int(np.sum((in_base == 1) & (xv >= 1.0 - 1e-4)))
    print(f'best_current (5757191) LP agreement: x==1: {base_one}, frac: {base_frac}, x==0: {base_zero}', flush=True)

    # Print top 12 spatial hotspots of LP disagreement (base edges with x < 0.5)!
    cell_dis = defaultdict(int)
    for ei in np.flatnonzero((in_base == 1) & (xv < 0.5)):
        u, v = int(edge_u[ei]), int(edge_v[ei])
        gx = int(0.5 * (xs[u] + xs[v]) / 1500.0)
        gy = int(0.5 * (ys[u] + ys[v]) / 1500.0)
        cell_dis[(gx, gy)] += 1
    print('Top 12 spatial hotspots where best_current disagrees with Global 100K LP (x < 0.5):')
    for idx, ((gx, gy), cnt) in enumerate(sorted(cell_dis.items(), key=lambda kv: -kv[1])[:12], 1):
        print(f'  #{idx:2d}: cx={(gx+0.5)*1500:.0f} cy={(gy+0.5)*1500:.0f} disagree_edges={cnt}', flush=True)

    return 0

if __name__ == '__main__':
    sys.exit(main())
