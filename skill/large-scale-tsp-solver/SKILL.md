---
name: large-scale-tsp-solver
description: >-
  Regime-adaptive methodology (APEX-TSP), scale-invariant parameterization,
  exact MILP recombination playbook, and pitfalls guide for solving symmetric
  2D Euclidean/CEIL_2D TSP instances (1K to 500K+ cities) near or at proven
  world-record optimality. Use when the user asks to solve, optimize, or beat
  records on TSPLIB / Art / VLSI / World TSP benchmarks, design or tune EAX /
  Lin-Kernighan (tsp7) / Held-Karp / HiGHS MILP TSP pipelines, or debug TSP
  convergence.
---

# APEX-TSP: Adaptive Large-Scale Euclidean & VLSI TSP Playbook (1K–100K+ Cities)

Use this empirically calibrated, regime-adaptive pipeline to reach proven-optimal
(`0.0000%` on `15/26` small/medium TSPLIB instances) or frontier near-record
quality (`0.000%–0.005%` on `85K–100K`) on any symmetric `EUC_2D` or `CEIL_2D`
TSP instance — without wasting compute on mismatched initialization or unscaled
hyperparameters.

> **Engine Scope Note:** Our clean-room internal sequential 5/6-opt
> Lin-Kernighan engine with non-sequential patching is `tsp7.cpp` (not Keld
> Helsgaun's official LKH-3 binary), and our EAX engine is `geaxm2.cpp`.

For full controlled ablation tables (`pr1002` to `mona-lisa100K`), the
42-instance cross-domain cold-start suite (`0.0140%` mean gap), and command
references, read
[mona_lisa_100k_case_study.md](./references/mona_lisa_100k_case_study.md).

---

## 0. First Rule: Choose Regime by Problem Scale (`N`)

Controlled cold-start ablations across `1K–100K` cities bracket a sharp phase
transition around **`N = 10,000`**:

| Regime | Initialization | Stage 2 EAX | Post-Merge |
| :--- | :--- | :--- | :--- |
| **Small/Medium (`N <= 10,000`, `1–40s`)** | **Skip HK & `tsp7` completely!** Use C++ OpenMP `2-opt + Or-opt` (`POP=80..100`, adaptive `last_dt` refill up to 4 runs) | **`SMART=7`** (`SMART=2` → `SMART=6 + REPAIR_POL` gate) | Bounded exact multi-tour HiGHS DFJ MILP (`< 1s`, hits `15/26` exact `0.0000%` optima!) |
| **Large-Scale (`N > 10,000`, `90s–6h+`)** | **Held-Karp (`KQ=2`) + Full-N 5-opt internal LK (`tsp7`)** (`1.57×–2.38×` tighter than 2-opt at equal clock!) | True `MULTI=1` + **`SMART=7`** adaptive Stage-2 gate | Degeneracy-aware exact HiGHS MILP (`FREEZE_MAJ` if `branch_M > 14K`) + `SUBINT` + 6-opt `tsp7` |

> **Why:** Below `N = 10K`, `2-opt + Or-opt` takes `< 0.5s` and preserves high
> diversity, whereas `tsp7` seeding wastes startup overhead and over-converges
> small populations (`3.9×–62×` worse under `3s–18s` clocks). Above `N = 10K`
> (and especially `N > 50K` where `O(n)` Or-opt disables), `tsp7` starts `~25×`
> closer to opt while keeping `~23%` edge diversity, beating 2-opt EAX
> (`1.57×–2.38×` for `SMART=2`, `1.52×–1.92×` for `SMART=6+RPOL`) and 6-core
> standalone `tsp7` (`9.6×–10.5×` for `SMART=2`, up to `12.8×` for
> `SMART=6+RPOL`) at identical total wall-clock.

---

## Stage 0: Independent Exact Verifier & Scale-Invariant Calibration

1. **Always verify every candidate tour independently (`EUC_2D` AND `CEIL_2D`):**
   - Inspect `EDGE_WEIGHT_TYPE` (`EUC_2D`: `int(hypot + 0.5)` vs `CEIL_2D`:
     `int(ceil(hypot))`) directly from the `.tsp` header and explicitly reject
     unsupported metrics (`GEO`, `ATT`, `EXPLICIT`).
   - Verify permutation validity (`len == N`, exact set `1..N`) via standalone
     `verify_any.py` before promoting.
   - Preserve baseline/milestone tours immutably.

2. **Scale-Invariant Hyperparameter Calibration with Integer Floors (Zero Peeking):**
   - Compute `avg_e = init_best / N` blindly from the best of the first
     `min(20, POP)` Stage-1 tours (or `0.72 * L_SFC / N` in Regime A and Stage-1 `SLACK`):
     - `DESLACK = max(8, round(0.80 * avg_e))`
     - `ABORTMARGIN = max(16, round(1.40 * avg_e))` *(used only if `MULTI > 1`; inactive under default `MULTI=1`)*
     - `REPAIR_POL = max(4, round(0.35 * avg_e))`
     - `SLACK = max(1, round(0.015 * avg_e))` (`tsp7`)
     - `SWITCH = 8e-6` (`LARGE_FRONTIER_PATH`) / `1e-5` (`SMALL_FAST_PATH`)
   - **Why integer floors matter:** On dense fine-grid VLSI instances (e.g.,
     Bonn VLSI chips with `avg_e ≈ 2.8`), pure proportional scaling rounds
     `REPAIR_POL` down to `0` and starves junction repair. With integer floors,
     this formula transfers zero-shot across a **`6,600×` edge-length range**
     (`2.8` to `18,660`).

3. **Held-Karp 1-Tree Duals & Top-8 `α`-Nearness Graph (`N > 10,000` only):**
   - Run self-calibrating subgradient ascent (`UB=0`, `NODENSE=1`) with
     **quadrant neighbors `KQ=2`** (essential on VLSI circuits with empty
     routing channels where pure kNN misses cross-channel bridges!).
   - Extract top-8 `α`-nearness candidates (`KIN=20 KOUT=8`). On 100K art,
     `α`-top-6 covers `99.998%` and `α`-top-8 covers `100.000%` of optimal edges.

---

## Stage 1: Epoch-0-Aware Full-N Internal LK (`tsp7`) Seeding (`N > 10,000`)

- Mix **rotated Hilbert curves (`1/3`)** and **rotated serpentine strips (`2/3`)**
  normalized to `[0, 1]²`, then run parallel unpartitioned full-N `tsp7` using
  the `α`-nearness graph (`KOPT=5 KOPTFIX=1 KCHAIN=4 KPATCH=1 KPATCHMAX=3`,
  `TAU0=0`).
- **Epoch-0-aware time budget rule:** Enforce
  `lkh_pt = min(16.0, 1.15 * max(2.0, N / 7500.0))` (lift the `16s` cap for
  `N > 120K`) and size `POP` / `n_runs` so Stage-1 `tsp7` finishes Epoch 0
  within `~36%` of run budget—preventing raw `+35%–43%` SFC starvation on
  `25K–86K` instances.

---

## Stage 2: Entropy-Preserving Nagata EAX (`MULTI=1`) with `SMART=7` Adaptive Gate

1. **Keep true `MULTI=1` (`E_dis = (-ΔL)/(-ΔH)`):** Greedy `MULTI=4` collapses
   diversity early.
2. **Use `SMART=7` Two-Phase Adaptive Stage-2 Gate (Proven Speed + Depth Win):**
   - Controlled paired Stage-2 forks show `SMART=6 + REPAIR_POL` delivers
     **`2.1×` greater gain per generation** and deeper converged asymptotes,
     **but runs `~6.5×` slower per generation** than `SMART=2`.
   - `SMART=7` runs rapid `SMART=2` (`gRepairPol=0`) at Stage-2 entry, then
     automatically promotes to **`SMART=6 + REPAIR_POL`** (1D `atan2`
     circular-interval blocks + sideways-step `EAX-Block2` subtour absorption +
     2D spatial/half-plane blocks + complement-flip + junction + 1-hop neighbor
     2-opt/Or-opt-1 repair) once `stall >= S2GATE_STALL` (`20` large / `15` small)
     or `72%` of clock elapses.
3. **Correct Convergence & Plateau Tracking (`lastAvg` & `varE`):**
   - Only update `lastAvg` when `stall` resets (`STALL1 ≈ 25`).
   - Under `ALLOW_TIE=1`, track actual varying edges `varE` and never stop on
     `avg - best < 0.5` while `varE > 0`.
4. **Dump Diverse Basins (`POPDUMP=15..30`):** Extract distinct secondary basins
   alongside the primary best.

---

## Stage 3: Degeneracy-Aware Exact HiGHS MILP & Endgame Escalation

1. **Degeneracy-Aware Multi-Basin Exact HiGHS DFJ MILP (`tourmerge_ilp.py`):**
   - Inspect `branch_M` (degree `>= 3` vertices in the edge union) before calling HiGHS:
     - **`branch_M <= 14,000`:** Solve exact zero-freeze DFJ MILP (`1–20s`).
     - **`branch_M > 14,000` (rectilinear VLSI grids):** Automatically engage
       `FREEZE_MAJ` so HiGHS stays in its fast solve zone.
   - Use **sparse pure-DFJ cuts** (`tourmerge_ilp.py`) for tour-union MIPs.
     Reserve Chvátal-Gomory 2-matching blossom cuts (`tools/edge_set_ilp.py`:
     `x(E(H)) + x(T) <= |H| + (|T|-1)//2`) for large restricted-subgraph
     `α`-threshold optimality proofs (proved exact restricted-subgraph
     optimality over **`57,018` branch vertices / `91,647` edges**, `α <= 0.10`,
     on Mona Lisa 100K in `574.6s`).
2. **`SUBINT` Rounding-Arbitrage Plateau Funnels (`EUC_2D` integer grids):**
   - On `EUC_2D` integer grids (bbox diagonal `< 2.0e6` for signed 32-bit
     `SUBSCALE=1000`), running `SUBINT=+10` and `SUBINT=-10`
     (`1000·d_int ± 10·(s − d_int)`) turns flat zero-cost plateaus into directed
     downhill funnels (`42×` wider continuous-Euclidean exploration, `2,771` diff
     edges in 120s at zero integer loss).
3. **Final Polish:** Dynamic-bbox `CEIL_2D`/`EUC_2D` window polish
   (`fast_polish_any.py`), bounded `./tunnel`, and deep 6-opt `tsp7` finish.

---

## Hard-Won Pitfalls & Anti-Patterns

- **Using `tsp7` seeding on `N <= 10K` under short clocks:** Over-converges
  initial diversity and loses `3.9×–62×` to C++ `2-opt+Or-opt` EAX.
- **Splitting tight budgets across 3 runs on `N > 20K` without Epoch-0 sizing:**
  Starves `tsp7` below startup time and feeds raw `+35%–43%` SFC tours into EAX.
- **Omitting integer floors on `DESLACK`/`REPAIR_POL`:** Rounds `REPAIR_POL` to
  `0` on fine integer VLSI grids (`avg_e ≈ 2.8`).
- **Leaving dense Blossom cuts inside tour-union MIPs:** Slows HiGHS `~200×`
  on 6–12 tour unions; keep pure sparse DFJ for tour unions and reserve Blossom
  cuts (`tools/edge_set_ilp.py`) for restricted `α`-threshold exact proofs.
- **Auto-enabled `O(n)` Or-opt on `40K–50K` spatial windows (`NOOROPT=1`):**
  Causes `30×` init slowdown (`215s → 7s`).
- **`static thread_local std::vector` inside OpenMP loops on macOS `g++`:**
  Rare heap corruption; always use plain stack-local vectors.
- **Padding elite Stage-2 walks (`POP > #SEEDS`):** Random bare 2-opt tours blow
  `varE` to `~250K` and slow Stage 2 by `10×`.
