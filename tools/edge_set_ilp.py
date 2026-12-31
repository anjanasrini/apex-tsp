#!/usr/bin/env python3
"""Exact DFJ Branch-and-Cut MILP over base.tour union ANY extra edge list (u v 0-based).
Supports symmetric EUC_2D instances (used for Mona Lisa 100K restricted-subgraph optimality proofs).
Usage: python3 tools/edge_set_ilp.py inst.tsp base.tour out.tour edge_file.txt time_per_round max_rounds [lp_rounds]
"""
import sys, os, math, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import milp, LinearConstraint, Bounds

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
    inst, base_f, out_f, edge_f = sys.argv[1:5]
    time_per_round = float(sys.argv[5])
    max_rounds = int(sys.argv[6])
    lp_rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 25

    t0 = time.time()
    xs, ys = read_tsp(inst)
    t_base = read_tour(base_f)
    n = len(t_base)
    old_len = sum(dist(xs, ys, t_base[i], t_base[(i + 1) % n]) for i in range(n))

    E_raw = {ekey(t_base[i], t_base[(i + 1) % n]) for i in range(n)}
    for ln in open(edge_f):
        sp = ln.split()
        if len(sp) >= 2:
            u, v = int(sp[0]), int(sp[1])
            if 0 <= u < n and 0 <= v < n and u != v:
                E_raw.add(ekey(u, v))

    # Build adjacency & contract degree-2 chains into multigraph over branch vertices (deg >= 3)
    adj = [[] for _ in range(n)]
    for u, v in E_raw:
        adj[u].append(v); adj[v].append(u)

    branch = [i for i in range(n) if len(adj[i]) >= 3]
    M = len(branch)
    if M == 0:
        print(f'[edge_ilp] M=0 (trivial) old={old_len}')
        return 0
    b_id = [-1] * n
    for idx, v in enumerate(branch):
        b_id[v] = idx

    edges_u, edges_v, weights, paths, required = [], [], [], [], []
    seen_e = set()
    for u in branch:
        for nb in adj[u]:
            if (u, nb) in seen_e or (nb, u) in seen_e:
                continue
            path = [u, nb]
            prev, cur = u, nb
            while b_id[cur] < 0:
                nxt = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
                path.append(nxt)
                prev, cur = cur, nxt
            v = cur
            seen_e.add((path[0], path[1]))
            seen_e.add((path[-1], path[-2]))
            w = sum(dist(xs, ys, path[k], path[k + 1]) for k in range(len(path) - 1))
            req = len(path) > 2
            edges_u.append(b_id[u]); edges_v.append(b_id[v])
            weights.append(w); paths.append(path); required.append(req)

    E = len(edges_u)
    n_req = sum(required)
    print(f'[edge_ilp] old={old_len} raw_E={len(E_raw)} branch_M={M} multi_E={E} (req={n_req}, free={E - n_req})', flush=True)

    c = np.array(weights, dtype=np.float64)
    lb = np.array([1.0 if r else 0.0 for r in required], dtype=np.float64)
    ub = np.ones(E, dtype=np.float64)
    bounds = Bounds(lb, ub)
    integrality = np.ones(E, dtype=np.float64)

    rows, cols, vals = [], [], []
    b_l = [2.0] * M
    b_u = [2.0] * M
    inc = [[] for _ in range(M)]
    for ei in range(E):
        u, v = edges_u[ei], edges_v[ei]
        rows.append(u); cols.append(ei); vals.append(1.0)
        rows.append(v); cols.append(ei); vals.append(1.0)
        inc[u].append(ei); inc[v].append(ei)
    n_rows = M

    seen_cuts = set()
    seen_blos = set()
    def add_subtour_cut(comp_verts):
        nonlocal n_rows
        if len(comp_verts) == 0 or len(comp_verts) == M:
            return False
        cset = set(range(M)) - set(comp_verts) if len(comp_verts) * 2 > M else set(comp_verts)
        key = (len(cset), min(cset), max(cset), sum(cset))
        if key in seen_cuts:
            return False
        seen_cuts.add(key)
        for u in cset:
            for ei in inc[u]:
                other = edges_v[ei] if edges_u[ei] == u else edges_u[ei]
                if other not in cset:
                    rows.append(n_rows); cols.append(ei); vals.append(1.0)
        b_l.append(2.0); b_u.append(np.inf)
        n_rows += 1
        return True

    def add_blossom_cut(hset, teeth_e):
        nonlocal n_rows
        if len(hset) < 3 or len(teeth_e) < 3 or (len(teeth_e) % 2 == 0):
            return False
        key = (len(hset), min(hset), max(hset), sum(hset), len(teeth_e), sum(teeth_e))
        if key in seen_blos:
            return False
        seen_blos.add(key)
        e_in = set()
        for u in hset:
            for ei in inc[u]:
                other = edges_v[ei] if edges_u[ei] == u else edges_u[ei]
                if other != u and other in hset:
                    e_in.add(ei)
        for ei in e_in:
            rows.append(n_rows); cols.append(ei); vals.append(1.0)
        for ei in teeth_e:
            rows.append(n_rows); cols.append(ei); vals.append(1.0)
        b_l.append(-np.inf)
        b_u.append(float(len(hset) + (len(teeth_e) - 1) // 2))
        n_rows += 1
        return True

    def components_from_mask(sel_e):
        g_adj = [[] for _ in range(M)]
        for ei in sel_e:
            u, v = edges_u[ei], edges_v[ei]
            g_adj[u].append(v); g_adj[v].append(u)
        vis = bytearray(M)
        comps = []
        for s in range(M):
            if vis[s]:
                continue
            vis[s] = 1; comp = [s]; stk = [s]
            while stk:
                u = stk.pop()
                for v in g_adj[u]:
                    if not vis[v]:
                        vis[v] = 1; comp.append(v); stk.append(v)
            comps.append(comp)
        return comps

    from collections import defaultdict
    for lpr in range(1, lp_rounds + 1):
        A = coo_matrix((vals, (rows, cols)), shape=(n_rows, E)).tocsc()
        res = milp(c=c, integrality=np.zeros(E), bounds=bounds,
                   constraints=LinearConstraint(A, b_l, b_u),
                   options={'time_limit': 25.0})
        if res.status == 2 or res.x is None:
            res = milp(c=c, integrality=np.zeros(E), bounds=bounds,
                       constraints=LinearConstraint(A, b_l, b_u),
                       options={'time_limit': 25.0, 'presolve': False})
        if res.x is None:
            break
        xv = res.x
        added = 0
        blos_added = 0
        for thr in (1e-5, 0.25, 0.499, 0.501, 0.75, 0.99):
            sel = [ei for ei in range(E) if xv[ei] > thr]
            comps = components_from_mask(sel)
            if len(comps) > 1:
                for comp in comps:
                    cset = set(comp)
                    cut_val = 0.0
                    for u in comp:
                        for ei in inc[u]:
                            other = edges_v[ei] if edges_u[ei] == u else edges_u[ei]
                            if other not in cset:
                                cut_val += xv[ei]
                    if cut_val < 2.0 - 1e-4:
                        if add_subtour_cut(comp):
                            added += 1
        # Exact Chvatal-Gomory 2-Matching Blossom cuts on fractional components (optional; disable with NO_BLOSSOM=1 for fast sparse MIP!)
        frac_e = [] if os.environ.get('NO_BLOSSOM', '0') == '1' else [ei for ei in range(E) if 1e-4 < xv[ei] < 1.0 - 1e-4]
        if frac_e:
            f_adj = defaultdict(list)
            f_verts = set()
            for ei in frac_e:
                u, v = edges_u[ei], edges_v[ei]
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
                e_in_seen = set()
                e_in_val = 0.0
                delta_e = []
                for u in hset:
                    for ei in inc[u]:
                        val = xv[ei]
                        if val <= 1e-6:
                            continue
                        other = edges_v[ei] if edges_u[ei] == u else edges_u[ei]
                        if other in hset:
                            if ei not in e_in_seen and other != u:
                                e_in_seen.add(ei)
                                e_in_val += val
                        else:
                            delta_e.append((val, ei))
                if sum(v for v, _ in delta_e) < 2.0 - 1e-4:
                    if add_subtour_cut(comp):
                        added += 1
                teeth = [ei for v, ei in delta_e if v > 0.5]
                if len(teeth) >= 3:
                    cands_t = []
                    if len(teeth) % 2 == 1:
                        cands_t.append(teeth)
                    else:
                        ts = sorted([(xv[ei], ei) for ei in teeth])
                        cands_t.append([ei for _, ei in ts[1:]])
                        nt = sorted([(v, ei) for v, ei in delta_e if v <= 0.5], reverse=True)
                        if nt:
                            cands_t.append(teeth + [nt[0][1]])
                    for T_e in cands_t:
                        if len(T_e) >= 3 and len(T_e) % 2 == 1:
                            if e_in_val + sum(xv[ei] for ei in T_e) > len(hset) + (len(T_e) - 1) // 2 + 1e-4:
                                if add_blossom_cut(hset, T_e):
                                    blos_added += 1
                                    break
        if lpr <= 5 or (added + blos_added) == 0 or lpr % 5 == 0:
            print(f'  [LP {lpr}] obj={res.fun:.1f} +sub={added} +blos={blos_added} total={n_rows - M}', flush=True)
        if added == 0 and blos_added == 0:
            break

    for r in range(1, max_rounds + 1):
        tr = time.time()
        A = coo_matrix((vals, (rows, cols)), shape=(n_rows, E)).tocsc()
        res = milp(c=c, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A, b_l, b_u),
                   options={'time_limit': time_per_round, 'mip_rel_gap': 0.0})
        if res.status == 2 or (res.status == 0 and res.fun is not None and int(round(res.fun)) > old_len):
            res = milp(c=c, integrality=integrality, bounds=bounds,
                       constraints=LinearConstraint(A, b_l, b_u),
                       options={'time_limit': time_per_round, 'mip_rel_gap': 0.0, 'presolve': False})
        if res.x is None or not np.all(np.abs(res.x - np.round(res.x)) < 1e-4):
            print(f'  [IP {r}] status={res.status} NO solution in {time.time()-tr:.1f}s ({res.message})', flush=True)
            return 0
        xv = res.x
        sel = [ei for ei in range(E) if xv[ei] > 0.5]
        obj = int(round(res.fun))
        comps = components_from_mask(sel)
        print(f'  [IP {r}] status={res.status} obj={obj} subtours={len(comps)} cuts={n_rows - M} time={time.time()-tr:.1f}s', flush=True)
        if res.status == 0 and obj >= old_len:
            print(f'[edge_ilp] PROVEN OPTIMAL: LB={obj} >= old={old_len} in {time.time()-t0:.1f}s', flush=True)
            return 0
        if len(comps) == 1:
            # Reconstruct full N-city tour
            full_adj = [[] for _ in range(n)]
            for ei in sel:
                p = paths[ei]
                for k in range(len(p) - 1):
                    full_adj[p[k]].append(p[k + 1])
                    full_adj[p[k + 1]].append(p[k])
            tour = []
            prev, cur = -1, 0
            for _ in range(n):
                tour.append(cur)
                nx = full_adj[cur][0] if full_adj[cur][1] == prev else full_adj[cur][1]
                prev, cur = cur, nx
            tl = sum(dist(xs, ys, tour[i], tour[(i + 1) % n]) for i in range(n))
            print(f'[edge_ilp] SINGLE TOUR len={tl} (old={old_len}, delta={tl - old_len}) in {time.time()-t0:.1f}s!', flush=True)
            if tl < old_len:
                with open(out_f, 'w') as h:
                    for v in tour:
                        h.write(f'{v + 1}\n')
                print(f'!!! IMPROVED TOUR SAVED TO {out_f}: {tl} !!!', flush=True)
            return 0
        added = 0
        for comp in comps:
            if add_subtour_cut(comp):
                added += 1
        if added == 0:
            break
    return 0

if __name__ == '__main__':
    sys.exit(main())
