#!/usr/bin/env python3
"""APEX-TSP: Adaptive Phase-gated EAX + Exact HiGHS MILP Solver for Symmetric 2D TSP.

Unified, scale-invariant, regime-adaptive CLI solver supporting EUC_2D and CEIL_2D TSPLIB
instances from N = 500 to N = 500,000+ cities under any wall-clock budget:

  - Small/Medium Regime (N <= 10,000):
      Skips Held-Karp / internal LK (tsp7) startup overhead; runs multi-seed 2-opt+Or-opt initialized
      entropy-preserving EAX with SMART=7 (fast SMART=2 -> deep SMART=6 + REPAIR_POL gate)
      followed by exact multi-tour HiGHS DFJ MILP recombination.

  - Large-Scale Regime (N > 10,000):
      Stage 0: Self-calibrating Held-Karp dual ascent (KQ=2 quadrant neighbors) + top-8 alpha graph.
      Stage 1: Parallel rotated Hilbert/SFC + full-N 5-opt internal LK (tsp7) seeding + auto scale calibration.
      Stage 2: Entropy-preserving MULTI=1 Nagata EAX with SMART=7 two-phase adaptive Stage-2 gate.
      Stage 3: Degeneracy-aware exact HiGHS DFJ MILP (auto FREEZE_MAJ for rectilinear VLSI grids),
               ./tunnel, optional SUBINT rounding-arbitrage plateau funnels (EUC_2D), and deep
               6-opt internal LK (tsp7) finish, gated by an independent exact TSPLIB verifier.

Usage:
  python3 apex_tsp.py <inst.tsp> <out.tour> <seconds> [options]
"""
import argparse, glob, json, math, os, random, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def read_tsp(path):
    xs, ys = [], []
    ceil2d = False
    ewt = None
    sec = False
    name = os.path.basename(path)
    with open(path) as h:
        for ln in h:
            if not sec:
                if ln.startswith('NAME'):
                    parts = ln.split(':', 1)
                    if len(parts) == 2:
                        name = parts[1].strip()
                if 'EDGE_WEIGHT_TYPE' in ln:
                    ewt = (ln.split(':', 1)[1] if ':' in ln else ln.split()[-1]).strip()
                    if ewt == 'CEIL_2D':
                        ceil2d = True
                    elif ewt != 'EUC_2D':
                        raise ValueError(f'Unsupported EDGE_WEIGHT_TYPE "{ewt}" in {path} (APEX-TSP supports EUC_2D and CEIL_2D only)')
                if ln.startswith('NODE_COORD_SECTION'):
                    sec = True
                continue
            p = ln.split()
            if len(p) < 3 or p[0] == 'EOF':
                break
            xs.append(float(p[1]))
            ys.append(float(p[2]))
    return name, xs, ys, ceil2d


def dist(xs, ys, a, b, ceil2d):
    s = math.hypot(xs[a] - xs[b], ys[a] - ys[b])
    return int(math.ceil(s)) if ceil2d else int(s + 0.5)


def verify_tour(xs, ys, ceil2d, path):
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    t = [int(x) - 1 for x in open(path).read().split() if x.lstrip('-').isdigit()]
    if t and t[-1] == -2:
        t.pop()
    n = len(xs)
    if len(t) != n or len(set(t)) != n:
        return None
    if min(t) != 0 or max(t) != n - 1:
        return None
    return sum(dist(xs, ys, t[i], t[(i + 1) % n], ceil2d) for i in range(n))


def read_tour_edges(path):
    t = [int(x) - 1 for x in open(path).read().split() if x.lstrip('-').isdigit() and int(x) >= 1]
    n = len(t)
    return {(t[i], t[(i + 1) % n]) if t[i] < t[(i + 1) % n] else (t[(i + 1) % n], t[i]) for i in range(n)}


def hilbert_d(order, x, y):
    d = 0
    s = 1 << (order - 1)
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = (1 << order) - 1 - x
                y = (1 << order) - 1 - y
            x, y = y, x
        s >>= 1
    return d


def generate_sfc_order(xs, ys, seed):
    n = len(xs)
    rng = random.Random(seed)
    ang = rng.uniform(0, 2 * math.pi)
    ca, sa = math.cos(ang), math.sin(ang)
    u = [ca * xs[i] - sa * ys[i] for i in range(n)]
    v = [sa * xs[i] + ca * ys[i] for i in range(n)]
    mnu, mxu = min(u), max(u)
    mnv, mxv = min(v), max(v)
    du = max(1e-9, mxu - mnu)
    dv = max(1e-9, mxv - mnv)
    if seed % 3 == 0:
        sx, sy = rng.uniform(0, 0.25), rng.uniform(0, 0.25)
        scale = 65535.0 / 1.26
        keys = [hilbert_d(16, int(((u[i] - mnu) / du + sx) * scale),
                          int(((v[i] - mnv) / dv + sy) * scale)) for i in range(n)]
        return sorted(range(n), key=lambda i: keys[i])
    S = max(8, int(math.sqrt(n / 2.0) * rng.uniform(0.45, 1.95)))
    sh = rng.uniform(0, 1)
    def key(i):
        r = int((v[i] - mnv) / dv * S + sh)
        t = (u[i] - mnu) / du
        return (r, -t if (r & 1) else t)
    return sorted(range(n), key=key)


def estimate_avg_edge(xs, ys, ceil2d):
    order = generate_sfc_order(xs, ys, 42)
    n = len(order)
    sfc_len = sum(dist(xs, ys, order[i], order[(i + 1) % n], ceil2d) for i in range(n))
    return (sfc_len / n) * 0.72  # SFC is typically ~1.35-1.45x optimal


def auto_scale_params(avg_e):
    return {
        'deslack': max(8, int(round(0.80 * avg_e))),
        'abort': max(16, int(round(1.40 * avg_e))),
        'rpol': max(4, int(round(0.35 * avg_e))),
        'slack': max(1, int(round(0.015 * avg_e))),
    }


def build_hk_candidates(inst, workdir, hk_secs):
    pi_f = os.path.join(workdir, 'hk.pi')
    cand_f = os.path.join(workdir, 'hk.cand')
    if os.path.exists(pi_f) and os.path.exists(cand_f) and os.path.getsize(cand_f) > 0:
        return pi_f, cand_f, 0.0
    t0 = time.time()
    env_hk = dict(os.environ, NODENSE='1', KQ='2', HKTIME=f'{hk_secs:.1f}')
    subprocess.run([os.path.join(HERE, 'hk'), inst, '0', '2000', pi_f],
                   env=env_hk, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    subprocess.run([os.path.join(HERE, 'alpha'), inst, pi_f, cand_f, '20', '8'],
                   env=dict(os.environ, KQ='2'), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return pi_f, cand_f, time.time() - t0


def generate_lkh_pool(inst, cand_f, xs, ys, ceil2d, out_dir, pop, per_tour, seed_base, threads, slack):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    sfs = []
    for k in range(pop):
        out = os.path.join(out_dir, f'lk_{k:03d}.tour')
        sf = os.path.join(out_dir, f'sfc_{k:03d}.tour')
        sfs.append((k, out, sf))
        if not os.path.exists(out):
            ord_k = generate_sfc_order(xs, ys, seed_base * 10000 + k * 257)
            with open(sf, 'w') as h:
                h.write('\n'.join(str(i + 1) for i in ord_k) + '\n')

    def run_one(item):
        k, out, sf = item
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return out
        env = dict(os.environ, CAND=cand_f, THREADS='1', PARTS='1',
                   KOPT='5', KOPTFIX='1', KCHAIN='4', KPATCH='1', KPATCHMAX='3',
                   SLACK=str(slack), EPSECS=f'{max(0.5, per_tour - 0.5):.2f}')
        try:
            subprocess.run([os.path.join(HERE, 'tsp7'), inst, f'{per_tour:.2f}',
                            str(seed_base * 10000 + k), out, sf],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=max(15.0, per_tour * 3.0 + 10.0))
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(sf):
            os.remove(sf)
        return out

    with ThreadPoolExecutor(max_workers=threads) as ex:
        tours = list(ex.map(run_one, sfs))
    valid = [f for f in tours if os.path.exists(f) and os.path.getsize(f) > 0]
    sample_lens = [verify_tour(xs, ys, ceil2d, f) for f in valid[:min(20, len(valid))]]
    sample_lens = [L for L in sample_lens if L is not None]
    best_sample = min(sample_lens) if sample_lens else None
    return valid, best_sample, time.time() - t0


def run_geaxm2(inst, out_f, pop, secs, seed, threads, env_extra, init_tours=None, log_f=None):
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), ALLOW_TIE='1',
               MULTI='1', MULTI2='1', KIDS2='35', MSCAN2='0',
               SWITCH='0.000008', STALL1='25', STALL='160', REFRESH='0',
               POOLK='24', TABUIT='14', KNM='16', KN='30')
    env.update(env_extra)
    cmd = [os.path.join(HERE, 'geaxm2'), inst, f'{max(0.5, secs):.2f}', str(seed), out_f, str(pop), '30']
    if init_tours:
        cmd.extend(init_tours)
    if log_f:
        with open(log_f, 'w') as lf:
            subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return time.time() - t0


def count_branch_vertices(tour_files, n):
    deg = [0] * n
    es = set()
    for f in tour_files:
        es |= read_tour_edges(f)
    for u, v in es:
        deg[u] += 1
        deg[v] += 1
    return sum(1 for d in deg if d >= 3), len(es)


def run_adaptive_milp(inst, base_f, out_f, donors, xs, ys, ceil2d,
                      time_per_round=15.0, max_total_secs=25.0, cand_f=None):
    if not donors or max_total_secs < 1.5:
        return verify_tour(xs, ys, ceil2d, base_f)
    n = len(xs)
    branch_m, raw_e = count_branch_vertices([base_f] + donors, n)
    env = dict(os.environ, LP_ROUNDS='25')
    if branch_m > 14000 and len(donors) >= 2:
        # High-degeneracy rectilinear / multi-donor guard: automatically engage FREEZE_MAJ
        k_maj = max(2, len(donors) - 1)
        env['FREEZE_MAJ'] = str(k_maj)
    if cand_f and branch_m <= 8000:
        env['CAND_FILE'] = f'{cand_f}:6'
    if os.path.exists(out_f):
        os.remove(out_f)
    tpr = min(time_per_round, max(2.0, max_total_secs * 0.45))
    max_rounds = min(20, max(2, int(max_total_secs / max(1.5, tpr * 0.6))))
    try:
        subprocess.run([sys.executable, os.path.join(HERE, 'tourmerge_ilp.py'),
                        inst, base_f, out_f, '0', f'{tpr:.0f}', str(max_rounds)] + donors,
                       env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=max_total_secs + 1.5)
    except subprocess.TimeoutExpired:
        pass
    if os.path.exists(out_f):
        L = verify_tour(xs, ys, ceil2d, out_f)
        if L is not None:
            return L
    return verify_tour(xs, ys, ceil2d, base_f)


def main():
    ap = argparse.ArgumentParser(description='APEX-TSP: Adaptive Phase-gated EAX + Exact HiGHS MILP Solver')
    ap.add_argument('instance', help='Path to TSPLIB .tsp instance (EUC_2D or CEIL_2D)')
    ap.add_argument('out_tour', help='Output path for best verified tour')
    ap.add_argument('seconds', type=float, help='Total wall-clock budget in seconds')
    ap.add_argument('--runs', type=int, default=0, help='Number of independent populations (0 = auto)')
    ap.add_argument('--threads', type=int, default=6, help='CPU threads (default 6)')
    ap.add_argument('--seed', type=int, default=101, help='Base random seed')
    ap.add_argument('--workdir', default='', help='Working directory for intermediate artifacts')
    ap.add_argument('--subint', action='store_true', help='Enable SUBINT rounding-arbitrage plateau funnels (EUC_2D)')
    ap.add_argument('--polish', action='store_true', help='Enable overlapping window grid polish in Stage 3')
    ap.add_argument('--json', default='', help='Optional path to write JSON benchmark summary')
    args = ap.parse_args()

    t_start = time.time()
    name, xs, ys, ceil2d = read_tsp(args.instance)
    n = len(xs)
    metric = 'CEIL_2D' if ceil2d else 'EUC_2D'
    deadline = t_start + args.seconds

    tmp_work = False
    if args.workdir:
        workdir = args.workdir
        os.makedirs(workdir, exist_ok=True)
    else:
        workdir = tempfile.mkdtemp(prefix=f'apex_{name}_', dir=HERE)
        tmp_work = True

    regime = 'SMALL_FAST_PATH' if n <= 10000 else 'LARGE_FRONTIER_PATH'
    if args.runs > 0:
        n_runs = args.runs
    else:
        if n <= 10000:
            # Ensure each small-path run has enough clock to converge Stage 1+2 before splitting
            min_small_run = max(2.2, n / 420.0)
            milp_est = min(4.0, 0.15 * args.seconds)
            n_runs = min(3, max(1, int((args.seconds - milp_est) / min_small_run)))
        else:
            # Scale-aware minimum single-run budget so tsp7 Epoch 0 + EAX convergence always fit
            min_lkh_pt_est = max(2.0, n / 7500.0)
            min_one_run = max(120.0, (80.0 * min_lkh_pt_est / max(1, args.threads)) / 0.35)
            n_runs = min(3, max(1, int((args.seconds * 0.82) / min_one_run)))

    print(f'[APEX-TSP] instance={name} N={n:,} metric={metric} budget={args.seconds:.1f}s regime={regime} runs={n_runs} threads={args.threads}', flush=True)
    best_len = None
    best_file = None
    stage_log = {}

    def consider(path, tag):
        nonlocal best_len, best_file
        L = verify_tour(xs, ys, ceil2d, path)
        if L is not None and (best_len is None or L < best_len):
            best_len = L
            best_file = path
            shutil.copyfile(path, args.out_tour)
            print(f'  [NEW BEST] {L:,} ({metric}) via {tag} [{time.time()-t_start:.1f}s]', flush=True)
        return L

    try:
        if regime == 'SMALL_FAST_PATH':
            # Empirically proven optimal regime for N <= 10,000:
            # Skip HK / tsp7 overhead, run 2-opt+Or-opt + SMART=7 adaptive EAX + bounded exact HiGHS MILP!
            avg_e = estimate_avg_edge(xs, ys, ceil2d)
            sc = auto_scale_params(avg_e)
            pop = 80 if n <= 1500 else 100
            milp_reserve = min(0.35 * args.seconds, min(max(2.5, 0.15 * args.seconds), 8.0))
            per_run = max(0.5, (args.seconds - milp_reserve) / n_runs)
            max_runs = args.runs if args.runs > 0 else max(n_runs, 4)
            print(f'[Stage 1-2] 2-opt+Or-opt + SMART=7 EAX (POP={pop}, up to {max_runs}x {per_run:.1f}s | DESLACK={sc["deslack"]} ABORT={sc["abort"]} RPOL={sc["rpol"]})', flush=True)
            run_tours = []
            small_popdumps = []
            last_dt = per_run
            for r in range(max_runs):
                rem = deadline - time.time() - milp_reserve
                if r >= n_runs and rem < min(per_run * 0.45, max(1.2, last_dt * 0.85)):
                    break
                if r > 0 and rem < 0.8:
                    break
                run_budget = max(0.4, min(per_run, rem))
                if deadline - time.time() <= 0.3:
                    break
                tf = os.path.join(workdir, f'run_{r}.tour')
                pd_pref = os.path.join(workdir, f'spop_r{r}_')
                dt = run_geaxm2(args.instance, tf, pop, run_budget, args.seed + r * 101, args.threads, {
                    'SMART': '7', 'REPAIR_POL': str(sc['rpol']),
                    'DESLACK': str(sc['deslack']), 'ABORTMARGIN': str(sc['abort']),
                    'MSCAN': '0', 'SWITCH': '0.00001', 'STALL1': '20', 'STALL': '120',
                    'S2GATE_STALL': '15', 'KN': '24', 'KNM': '14',
                    'POPDUMP': pd_pref, 'POPDUMPN': '6',
                }, log_f=os.path.join(workdir, f'run_{r}.log'))
                last_dt = dt
                L = consider(tf, f'EAX_SMART7_run{r}')
                if L is not None:
                    run_tours.append((L, tf))
                small_popdumps.extend(sorted(glob.glob(f'{pd_pref}*.tour')))
            stage_log['eax_runs'] = [x[0] for x in run_tours]

            # Bounded exact multi-tour HiGHS MILP (uses multi-run tours or distinct POPDUMP basins)
            ilp_rem = max(2.0, deadline - time.time())
            if run_tours and ilp_rem >= 1.8:
                run_tours.sort()
                base_f = run_tours[0][1]
                donors = [x[1] for x in run_tours[1:]]
                if not donors and len(small_popdumps) >= 2:
                    base_e = read_tour_edges(base_f)
                    scored = sorted([(len(read_tour_edges(f) - base_e), f) for f in small_popdumps], reverse=True)
                    donors = [f for d, f in scored[:2] if d >= 20]
                if donors:
                    ilp_f = os.path.join(workdir, 'milp_out.tour')
                    t_m = time.time()
                    run_adaptive_milp(args.instance, base_f, ilp_f, donors, xs, ys, ceil2d,
                                      time_per_round=min(6.0, ilp_rem * 0.5), max_total_secs=ilp_rem)
                    consider(ilp_f, f'EXACT_{len(donors)+1}TOUR_MILP ({time.time()-t_m:.2f}s)')
        else:
            # Large-Scale Frontier Regime (N > 10,000):
            # Stage 0: Blind self-calibrating Held-Karp + alpha-nearness graph
            hk_cap = min(90.0, max(12.0, 0.08 * args.seconds))
            pi_f, cand_f, t_hk = build_hk_candidates(args.instance, workdir, hk_cap)
            print(f'[Stage 0] Held-Karp (KQ=2) + top-8 alpha graph ready in {t_hk:.1f}s', flush=True)
            stage_log['t_hk'] = round(t_hk, 2)

            # Scale-aware Stage-1 tsp7 per-tour time (ALWAYS >= Epoch-0 minimum!) & adaptive POP
            rem_total = max(30.0, deadline - time.time())
            milp_reserve = min(max(15.0, 0.12 * rem_total), 600.0)
            per_run_budget = max(25.0, (rem_total - milp_reserve) / n_runs)
            min_lkh_pt = max(2.0, n / 7500.0)
            lkh_pt = min(16.0, max(min_lkh_pt, min_lkh_pt * 1.15))
            pop_cap = 200 if n <= 25000 else (240 if n <= 50000 else 600)
            # Size POP so tsp7 seeding uses ~36% of per_run_budget while EVERY tour completes Epoch 0!
            pop_target = int(0.36 * per_run_budget * args.threads / lkh_pt)
            pop = max(48, min(pop_cap, pop_target))
            # If POP hit floor=48 on a tight budget, allow tsp7 up to 42% of per_run_budget (never starve Epoch 0!)
            if pop * lkh_pt / max(1, args.threads) > 0.45 * per_run_budget:
                pop = max(36, int(0.42 * per_run_budget * args.threads / lkh_pt))

            avg_e_est = estimate_avg_edge(xs, ys, ceil2d)
            init_slack = auto_scale_params(avg_e_est)['slack']
            run_tours = []
            all_popdumps = []

            for r in range(n_runs):
                rem_now = deadline - time.time() - milp_reserve
                if rem_now < 20.0:
                    break
                r_budget = min(per_run_budget, rem_now)
                lk_dir = os.path.join(workdir, f'lk_r{r}')
                lk_tours, best_lk, t_lkh = generate_lkh_pool(
                    args.instance, cand_f, xs, ys, ceil2d, lk_dir, pop, lkh_pt,
                    args.seed + r * 101, args.threads, init_slack
                )
                avg_e = (best_lk / n) if best_lk else avg_e_est
                sc = auto_scale_params(avg_e)
                eax_secs = max(15.0, r_budget - t_lkh)
                print(f'[Run {r}] Stage 1 tsp7: {len(lk_tours)} tours in {t_lkh:.1f}s (sample best={best_lk:,}) -> Stage 2 EAX {eax_secs:.1f}s | DESLACK={sc["deslack"]} ABORT={sc["abort"]} RPOL={sc["rpol"]}', flush=True)

                tf = os.path.join(workdir, f'eax_r{r}.tour')
                pd_pref = os.path.join(workdir, f'pop_r{r}_')
                dt = run_geaxm2(args.instance, tf, len(lk_tours), eax_secs, args.seed + r * 101, args.threads, {
                    'CAND': cand_f, 'SMART': '7', 'REPAIR_POL': str(sc['rpol']),
                    'DESLACK': str(sc['deslack']), 'ABORTMARGIN': str(sc['abort']),
                    'MSCAN': '25' if n > 50000 else '0', 'S2GATE_STALL': '20',
                    'POPDUMP': pd_pref, 'POPDUMPN': '15',
                }, init_tours=lk_tours, log_f=os.path.join(workdir, f'eax_r{r}.log'))
                L = consider(tf, f'EAX_SMART7_run{r} ({dt:.1f}s)')
                if L is not None:
                    run_tours.append((L, tf))
                all_popdumps.extend(sorted(glob.glob(f'{pd_pref}*.tour')))
            stage_log['eax_runs'] = [x[0] for x in run_tours]

            # Stage 3: Polish (optional), Tunnel, Degeneracy-Aware Exact HiGHS MILP, optional SUBINT, 6-opt tsp7
            if best_file:
                # 3a. Optional overlapping window polish (strictly time-bounded)
                if args.polish and (deadline - time.time()) > 120.0:
                    pol_f = os.path.join(workdir, 'polished.tour')
                    pol_script = os.path.join(HERE, 'fast_polish_any.py')
                    if not os.path.exists(pol_script):
                        pol_script = os.path.join(HERE, 'pla85900_test', 'fast_polish_any.py')
                    if os.path.exists(pol_script):
                        pol_cap = max(30.0, (deadline - time.time()) * 0.45)
                        try:
                            subprocess.run([sys.executable, pol_script, args.instance, best_file, pol_f, '10', '4500'],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=pol_cap)
                        except subprocess.TimeoutExpired:
                            pass
                        consider(pol_f, 'FAST_POLISH_ANY')

                # 3b. Fast ./tunnel across all runs + POPDUMP basins (strictly time-bounded)
                donors_all = [f for _, f in run_tours if f != best_file] + all_popdumps[:20]
                if donors_all and (deadline - time.time()) > 8.0:
                    tun_f = os.path.join(workdir, 'tunnel.tour')
                    tun_cap = min(25.0, max(6.0, (deadline - time.time()) * 0.25))
                    try:
                        subprocess.run([os.path.join(HERE, 'tunnel'), args.instance, best_file, tun_f] + donors_all,
                                       env=dict(os.environ, OMP_NUM_THREADS=str(args.threads)),
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=tun_cap)
                    except subprocess.TimeoutExpired:
                        pass
                    consider(tun_f, 'TUNNEL')

                # 3c. Degeneracy-aware exact HiGHS MILP recombination (strictly time-bounded)
                ilp_donors = [f for _, f in sorted(run_tours) if f != best_file]
                if not ilp_donors and len(all_popdumps) >= 2:
                    # Single-run mode: pick up to 2 most distinct POPDUMP basins
                    base_e = read_tour_edges(best_file)
                    scored = sorted([(len(read_tour_edges(f) - base_e), f) for f in all_popdumps], reverse=True)
                    ilp_donors = [f for d, f in scored[:2] if d >= 300]
                if ilp_donors and (deadline - time.time()) > 8.0:
                    ilp_f = os.path.join(workdir, 'milp_out.tour')
                    ilp_cap = min(60.0, max(8.0, (deadline - time.time()) * 0.55))
                    run_adaptive_milp(args.instance, best_file, ilp_f, ilp_donors[:3], xs, ys, ceil2d,
                                      time_per_round=min(25.0, ilp_cap * 0.45),
                                      max_total_secs=ilp_cap, cand_f=cand_f)
                    consider(ilp_f, f'EXACT_MILP ({len(ilp_donors[:3])+1} tours)')

                # 3d. Optional SUBINT opposite-pole rounding-arbitrage funnels (EUC_2D only, safe 32-bit scaled int range)
                bbox_diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                if args.subint and not ceil2d and bbox_diag < 2_000_000.0 and len(all_popdumps) >= 10 and (deadline - time.time()) > 60.0:
                    pool_s = [best_file] + [f for _, f in run_tours if f != best_file] + all_popdumps[:25]
                    pole_secs = min(90.0, (deadline - time.time()) * 0.3)
                    pos_f = os.path.join(workdir, 'sub_pos10.tour')
                    neg_f = os.path.join(workdir, 'sub_neg10.tour')
                    sc_end = auto_scale_params(best_len / n)
                    for sub_val, pf in [('10', pos_f), ('-10', neg_f)]:
                        run_geaxm2(args.instance, pf, len(pool_s), pole_secs, args.seed + 777, args.threads, {
                            'STAGE2': '1', 'CAND': cand_f, 'SMART': '6', 'SUBINT': sub_val, 'SUBSCALE': '1000',
                            'REPAIR_POL': str(sc_end['rpol']), 'DESLACK': str(sc_end['deslack']),
                            'ABORTMARGIN': str(sc_end['abort']),
                        }, init_tours=pool_s)
                        consider(pf, f'SUBINT_{sub_val}')
                    pole_ilp = os.path.join(workdir, 'sub_pole_milp.tour')
                    sub_ilp_cap = min(45.0, max(8.0, (deadline - time.time()) * 0.5))
                    run_adaptive_milp(args.instance, best_file, pole_ilp, [pos_f, neg_f], xs, ys, ceil2d,
                                      time_per_round=min(20.0, sub_ilp_cap * 0.5), max_total_secs=sub_ilp_cap)
                    consider(pole_ilp, 'SUBINT_POLE_MILP')

                # 3e. Final deep 6-opt tsp7 finish if time remains
                rem_end = deadline - time.time()
                if rem_end >= 8.0:
                    lk6_secs = min(rem_end - 1.0, 60.0)
                    lk6_f = os.path.join(workdir, 'tsp7_lk6_final.tour')
                    sc_end = auto_scale_params(best_len / n)
                    env6 = dict(os.environ, CAND=cand_f, THREADS='1', PARTS='1',
                                KOPT='6', KOPTFIX='1', KCHAIN='5', KPATCH='1', KPATCHMAX='4',
                                SLACK=str(sc_end['slack']), LKB0='8', LKB1='5', LKB2='4', LKB3='3', LKD='60',
                                EPSECS=f'{max(1.0, lk6_secs - 1.0):.1f}')
                    subprocess.run([os.path.join(HERE, 'tsp7'), args.instance, f'{lk6_secs:.1f}',
                                    str(args.seed + 9999), lk6_f, best_file],
                                   env=env6, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    consider(lk6_f, f'TSP7_LK6_FINAL ({lk6_secs:.0f}s)')

        # Final independent verification
        final_len = verify_tour(xs, ys, ceil2d, args.out_tour)
        total_t = time.time() - t_start
        if final_len is not None:
            print(f'[APEX-TSP] FINAL VERIFIED: {args.out_tour} VALID {final_len:,} ({metric}) in {total_t:.2f}s', flush=True)
        else:
            print(f'[APEX-TSP] ERROR: no valid tour produced within {total_t:.2f}s budget', file=sys.stderr, flush=True)
        summary = {
            'instance': name, 'N': n, 'metric': metric, 'regime': regime,
            'budget_s': args.seconds, 'elapsed_s': round(total_t, 2),
            'final_len': final_len, 'out_tour': args.out_tour, 'stages': stage_log,
        }
        if args.json:
            with open(args.json, 'w') as h:
                json.dump(summary, h, indent=2)
        return 0 if final_len is not None else 1
    finally:
        if tmp_work:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
