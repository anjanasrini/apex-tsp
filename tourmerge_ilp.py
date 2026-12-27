#!/usr/bin/env /usr/local/bin/python3.11
"""Exact DFJ Branch-and-Cut Tour-Merging & Sparse-Graph ILP using SciPy HiGHS.

Usage:
  /usr/local/bin/python3.11 tourmerge_ilp.py <inst.tsp> <base.tour> <out.tour> <add_knn> <time_per_round> <max_rounds> <donor1.tour> [donor2.tour ...]

Optional env:
  FREEZE_MAJ=K   Freeze edges of base.tour present in >= K of ({base} U donors), restricting union+KNN edges to non-frozen vertices.
  LP_ROUNDS=R    Number of LP relaxation subtour cutting-plane rounds before IP when add_knn > 0 (default 15 when add_knn > 0 else 0).
"""
import sys, os, math, time
from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import milp, LinearConstraint, Bounds

def read_tsp(f):
    xs, ys = [], []
    ceil2d = False
    sec = False
    with open(f) as h:
        for line in h:
            if not sec:
                if 'CEIL_2D' in line:
                    ceil2d = True
                if line.startswith('NODE_COORD_SECTION'):
                    sec = True
                continue
            p = line.split()
            if len(p) < 3:
                break
            xs.append(float(p[1]))
            ys.append(float(p[2]))
    return xs, ys, ceil2d

def read_tour(f):
    return [int(x) - 1 for x in open(f).read().split() if x.lstrip('-').isdigit() and int(x) >= 1]

def dist(xs, ys, a, b, ceil2d=False):
    s = math.sqrt((xs[a] - xs[b]) ** 2 + (ys[a] - ys[b]) ** 2)
    return int(math.ceil(s)) if ceil2d else int(s + 0.5)

def tour_len(xs, ys, t, ceil2d=False):
    n = len(t)
    return sum(dist(xs, ys, t[i], t[(i + 1) % n], ceil2d) for i in range(n))

def ekey(a, b):
    return (a, b) if a < b else (b, a)

def main():
    if len(sys.argv) < 7:
        sys.stderr.write(__doc__)
        return 2
    inst, base_f, out_f = sys.argv[1:4]
    add_knn = int(sys.argv[4])
    time_per_round = float(sys.argv[5])
    max_rounds = int(sys.argv[6])
    donors_f = sys.argv[7:]

    t0 = time.time()
    xs, ys, ceil2d = read_tsp(inst)
    t_base = read_tour(base_f)
    n = len(t_base)
    assert len(xs) == n
    old_len = tour_len(xs, ys, t_base, ceil2d)
    donor_tours = [read_tour(df) for df in donors_f]

    freeze_maj = int(os.environ.get('FREEZE_MAJ', '0'))
    hk_free = os.environ.get('HK_FREE', '')
    patch_spec = os.environ.get('PATCH', '')
    cand_spec = os.environ.get('CAND_FILE', '')
    lp_rounds = int(os.environ.get('LP_ROUNDS', '30'))

    # Build raw undirected edge set E_raw
    E_raw = set()
    base_edges = {ekey(t_base[i], t_base[(i + 1) % n]) for i in range(n)}
    E_raw |= base_edges

    v_hot_set = None
    if hk_free:
        from scipy.spatial import cKDTree
        hk_file, target_m = hk_free.split(':')[0], int(hk_free.split(':')[1])
        pos_b = [0] * n
        for idx_p, city in enumerate(t_base):
            pos_b[city] = idx_p
        tree = cKDTree(np.c_[xs, ys])
        v_hot_set = set()
        with open(hk_file) as hf:
            for line in hf:
                if len(v_hot_set) >= target_m:
                    break
                sp = line.split()
                if len(sp) < 5:
                    continue
                u0, v0 = int(sp[0]) - 1, int(sp[1]) - 1
                xm, ym = float(sp[3]), float(sp[4])
                pu, pv = pos_b[u0], pos_b[v0]
                ep = pu if (pu + 1) % n == pv else pv
                for d_pos in range(-3, 5):
                    v_hot_set.add(t_base[(ep + d_pos) % n])
                _, nbrs = tree.query([xm, ym], k=8)
                for nb in nbrs:
                    v_hot_set.add(int(nb))
        for dt in donor_tours:
            if len(dt) != n:
                continue
            for i in range(n):
                u, v = dt[i], dt[(i + 1) % n]
                if u in v_hot_set and v in v_hot_set:
                    E_raw.add(ekey(u, v))
    elif patch_spec:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.c_[xs, ys])
        v_hot_set = set()
        for part in patch_spec.split(';'):
            part = part.strip()
            if not part:
                continue
            cx_p, cy_p, m_p = part.split(',')
            _, nbrs = tree.query([float(cx_p), float(cy_p)], k=min(int(m_p), n))
            for nb in nbrs:
                v_hot_set.add(int(nb))
        for dt in donor_tours:
            if len(dt) != n:
                continue
            for i in range(n):
                u, v = dt[i], dt[(i + 1) % n]
                if u in v_hot_set and v in v_hot_set:
                    E_raw.add(ekey(u, v))
    elif freeze_maj > 0:
        cnt = Counter(base_edges)
        for dt in donor_tours:
            if len(dt) != n:
                continue
            es = {ekey(dt[i], dt[(i + 1) % n]) for i in range(n)}
            for e in es:
                if e in base_edges:
                    cnt[e] += 1
        F = {e for e, c in cnt.items() if c >= freeze_maj}
        hk_unf = os.environ.get('HK_UNFREEZE', '')
        if hk_unf:
            parts = hk_unf.split(':')
            hk_p, a_thr = parts[0], float(parts[1])
            pad = int(parts[2]) if len(parts) > 2 else 0
            pos_b = [0] * n
            for idx_p, vv in enumerate(t_base):
                pos_b[vv] = idx_p
            with open(hk_p) as hf:
                for line in hf:
                    sp = line.split()
                    if len(sp) < 3:
                        continue
                    if float(sp[2]) < a_thr:
                        break
                    u0, v0 = int(sp[0]) - 1, int(sp[1]) - 1
                    F.discard(ekey(u0, v0))
                    if pad > 0:
                        pu, pv = pos_b[u0], pos_b[v0]
                        ep = pu if (pu + 1) % n == pv else pv
                        for dp in range(-pad, pad + 1):
                            a1, b1 = t_base[(ep + dp) % n], t_base[(ep + dp + 1) % n]
                            F.discard(ekey(a1, b1))
        degF = [0] * n
        for u, v in F:
            degF[u] += 1
            degF[v] += 1
        v_hot_set = {u for u in range(n) if degF[u] < 2}
        for dt in donor_tours:
            if len(dt) != n:
                continue
            for i in range(n):
                u, v = dt[i], dt[(i + 1) % n]
                if u in v_hot_set and v in v_hot_set:
                    E_raw.add(ekey(u, v))
    else:
        for dt in donor_tours:
            if len(dt) != n:
                continue
            for i in range(n):
                E_raw.add(ekey(dt[i], dt[(i + 1) % n]))

    adj = [[] for _ in range(n)]
    for u, v in E_raw:
        adj[u].append(v)
        adj[v].append(u)

    if add_knn > 0:
        from scipy.spatial import cKDTree
        if v_hot_set is not None:
            v_hot = sorted(v_hot_set)
        else:
            v_hot = [u for u in range(n) if len(adj[u]) >= 3]
        if len(v_hot) > 1:
            pts = np.array([[xs[u], ys[u]] for u in v_hot])
            tree = cKDTree(pts)
            k_q = min(add_knn + 1, len(v_hot))
            _, nbrs = tree.query(pts, k=k_q)
            for idx_u, u in enumerate(v_hot):
                for idx_v in nbrs[idx_u][1:]:
                    v = v_hot[int(idx_v)]
                    e = ekey(u, v)
                    if e not in E_raw:
                        E_raw.add(e)
                        adj[u].append(v)
                        adj[v].append(u)

    if cand_spec:
        c_path, c_k = cand_spec.split(':')[0], int(cand_spec.split(':')[1])
        v_cand_set = v_hot_set if v_hot_set is not None else {u for u in range(n) if len(adj[u]) >= 3}
        with open(c_path) as cf:
            for u, line in enumerate(cf):
                if u >= n:
                    break
                if u not in v_cand_set:
                    continue
                cnt_c = 0
                for tok in line.split():
                    if cnt_c >= c_k:
                        break
                    v = int(tok)
                    cnt_c += 1
                    if v in v_cand_set and v != u:
                        e = ekey(u, v)
                        if e not in E_raw:
                            E_raw.add(e)
                            adj[u].append(v)
                            adj[v].append(u)

    for u in range(n):
        adj[u].sort()
        assert len(adj[u]) >= 2, f'vertex {u} has deg {len(adj[u])}'

    # Exact degree-2 path contraction
    branch_verts = [u for u in range(n) if len(adj[u]) >= 3]
    M = len(branch_verts)
    if M == 0:
        print(f'[ilp] 0 branch vertices (all tours agree); nothing to do')
        return 1
    bidx = [-1] * n
    for i, u in enumerate(branch_verts):
        bidx[u] = i

    edges_u = []
    edges_v = []
    weights = []
    paths = []
    required = []
    req_pairs = set()
    raw_edges = []

    for u in branch_verts:
        bu = bidx[u]
        for v in adj[u]:
            if bidx[v] >= 0:
                if u < v:
                    bv = bidx[v]
                    raw_edges.append((bu, bv, dist(xs, ys, u, v, ceil2d), [], False))
            else:
                path = []
                w = dist(xs, ys, u, v, ceil2d)
                prev, cur = u, v
                while bidx[cur] < 0:
                    path.append(cur)
                    n0, n1 = adj[cur][0], adj[cur][1]
                    nxt = n1 if n0 == prev else n0
                    w += dist(xs, ys, cur, nxt, ceil2d)
                    prev, cur = cur, nxt
                end_u = cur
                if (u, path[0]) < (end_u, path[-1]):
                    bv = bidx[end_u]
                    assert bu != bv, 'Self-loop on required path!'
                    raw_edges.append((bu, bv, w, path, True))
                    req_pairs.add((min(bu, bv), max(bu, bv)))

    # Prune non-required parallel edges if a required edge already connects (bu, bv) (when M > 2),
    # and deduplicate any identical non-required edges.
    seen_nonreq = set()
    for bu, bv, w, path, req in raw_edges:
        pk = (min(bu, bv), max(bu, bv))
        if not req:
            if M > 2 and pk in req_pairs:
                continue
            if pk in seen_nonreq:
                continue
            seen_nonreq.add(pk)
        edges_u.append(bu)
        edges_v.append(bv)
        weights.append(w)
        paths.append(path)
        required.append(req)

    E = len(edges_u)
    n_req = sum(required)
    print(f'[ilp] old={old_len} raw_edges={len(E_raw)} branch_M={M} multigraph_E={E} (req={n_req}, free={E - n_req}) add_knn={add_knn} freeze_maj={freeze_maj}')
    sys.stdout.flush()

    c = np.array(weights, dtype=np.float64)
    lb = np.array([1.0 if r else 0.0 for r in required], dtype=np.float64)
    ub = np.ones(E, dtype=np.float64)
    bounds = Bounds(lb, ub)
    integrality = np.ones(E, dtype=np.float64)

    # Sparse constraint builder (COO lists -> CSC)
    rows = []
    cols = []
    vals = []
    b_l = [2.0] * M
    b_u = [2.0] * M
    for ei in range(E):
        u, v = edges_u[ei], edges_v[ei]
        rows.append(u); cols.append(ei); vals.append(1.0)
        rows.append(v); cols.append(ei); vals.append(1.0)
    n_rows = M

    # Incident edge list per branch vertex for fast cut construction
    inc = [[] for _ in range(M)]
    for ei in range(E):
        inc[edges_u[ei]].append(ei)
        inc[edges_v[ei]].append(ei)

    seen_cuts = set()
    def add_subtour_cut(comp_verts):
        nonlocal n_rows
        if len(comp_verts) == 0 or len(comp_verts) == M:
            return False
        if len(comp_verts) * 2 > M:
            comp_set = set(range(M)) - set(comp_verts)
        else:
            comp_set = set(comp_verts)
        key = tuple(sorted(comp_set))
        if key in seen_cuts:
            return False
        seen_cuts.add(key)
        cut_edges = []
        for u in comp_set:
            for ei in inc[u]:
                other = edges_v[ei] if edges_u[ei] == u else edges_u[ei]
                if other not in comp_set:
                    cut_edges.append(ei)
        for ei in cut_edges:
            rows.append(n_rows)
            cols.append(ei)
            vals.append(1.0)
        b_l.append(2.0)
        b_u.append(np.inf)
        n_rows += 1
        return True

    def components_from_mask(selected_e):
        g_adj = [[] for _ in range(M)]
        for ei in selected_e:
            u, v = edges_u[ei], edges_v[ei]
            g_adj[u].append(v)
            g_adj[v].append(u)
        vis = [False] * M
        comps = []
        for s in range(M):
            if vis[s]:
                continue
            comp = [s]
            vis[s] = True
            stk = [s]
            while stk:
                u = stk.pop()
                for v in g_adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        comp.append(v)
                        stk.append(v)
            comps.append(comp)
        return comps

    # Optional LP relaxation cutting-plane pre-pass
    if lp_rounds > 0:
        for lpr in range(1, lp_rounds + 1):
            A = coo_matrix((vals, (rows, cols)), shape=(n_rows, E)).tocsc()
            res = milp(c=c, integrality=np.zeros(E), bounds=bounds,
                       constraints=LinearConstraint(A, b_l, b_u),
                       options={'time_limit': 10.0})
            if res.status == 2 or res.x is None:
                res = milp(c=c, integrality=np.zeros(E), bounds=bounds,
                           constraints=LinearConstraint(A, b_l, b_u),
                           options={'time_limit': 10.0, 'presolve': False})
            if res.x is None:
                break
            xv = res.x
            added = 0
            # Check connected components at support > 1e-5 and >= 0.5
            for thr in (1e-5, 0.25, 0.5 - 1e-5, 0.75, 0.99):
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
            print(f'  [LP {lpr}] obj={res.fun:.1f} cuts_added={added} total_cuts={n_rows - M}')
            sys.stdout.flush()
            if added == 0:
                break

    # Integer DFJ Branch-and-Cut rounds
    for r in range(1, max_rounds + 1):
        tr0 = time.time()
        A = coo_matrix((vals, (rows, cols)), shape=(n_rows, E)).tocsc()
        res = milp(c=c, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A, b_l, b_u),
                   options={'time_limit': time_per_round, 'mip_rel_gap': 0.0})
        if res.status == 2 or (res.status == 0 and res.fun is not None and int(round(res.fun)) > old_len):
            res = milp(c=c, integrality=integrality, bounds=bounds,
                       constraints=LinearConstraint(A, b_l, b_u),
                       options={'time_limit': time_per_round, 'mip_rel_gap': 0.0, 'presolve': False})
        dt = time.time() - tr0
        if res.x is None or not np.all(np.abs(res.x - np.round(res.x)) < 1e-4):
            print(f'  [IP {r}] status={res.status} NO integer solution in {dt:.1f}s ({res.message})')
            sys.stdout.flush()
            break

        xv = np.round(res.x).astype(int)
        sel = [ei for ei in range(E) if xv[ei] == 1]
        comps = components_from_mask(sel)
        obj_int = int(round(res.fun))
        print(f'  [IP {r}] status={res.status} obj={obj_int} subtours={len(comps)} cuts={n_rows - M} time={dt:.1f}s')
        sys.stdout.flush()

        if res.status == 0 and obj_int >= old_len and len(comps) > 1:
            print(f'[ilp] Proven optimal: IP relaxation LB={obj_int} >= old={old_len} (no improving tour exists) in {time.time() - t0:.1f}s')
            return 1

        if len(comps) == 1:
            # Re-expand to 100k tour and verify
            g_adj = [[] for _ in range(M)]
            edge_map = {}
            for ei in sel:
                u, v = edges_u[ei], edges_v[ei]
                g_adj[u].append((v, ei))
                g_adj[v].append((u, ei))
            # Walk cycle starting at branch vertex 0
            tour = []
            prev_ei = -1
            cur_b = 0
            for _ in range(M):
                tour.append(branch_verts[cur_b])
                nxt_b, ei = g_adj[cur_b][0]
                if ei == prev_ei and len(g_adj[cur_b]) > 1:
                    nxt_b, ei = g_adj[cur_b][1]
                p = paths[ei]
                if p:
                    if edges_u[ei] == cur_b:
                        tour.extend(p)
                    else:
                        tour.extend(p[::-1])
                prev_ei = ei
                cur_b = nxt_b
            ok = (cur_b == 0) and (len(tour) == n) and (len(set(tour)) == n)
            if not ok:
                print(f'  [IP {r}] ERROR reconstructing tour! len={len(tour)} uniq={len(set(tour))} cur_b={cur_b}')
                return 1
            new_len = tour_len(xs, ys, tour, ceil2d)
            print(f'[ilp] SINGLE TOUR FOUND: {old_len} -> {new_len} (delta {new_len - old_len}) in {time.time() - t0:.1f}s')
            sys.stdout.flush()
            if new_len < old_len:
                with open(out_f, 'w') as h:
                    for c_id in tour:
                        h.write(f'{c_id + 1}\n')
                return 0
            if res.status == 0:
                print(f'[ilp] Proven optimal for this subgraph (no improvement over {old_len}).')
                return 1
            # If status != 0 (hit time limit) and found tour >= old_len, stop
            return 1

        # Add DFJ cuts for all subtours
        added = 0
        for comp in comps:
            if add_subtour_cut(comp):
                added += 1
        if added == 0:
            print(f'  [IP {r}] No new cuts added; stopping.')
            break

    return 1

if __name__ == '__main__':
    sys.exit(main())
