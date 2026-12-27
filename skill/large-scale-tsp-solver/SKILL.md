---
name: large-scale-tsp-solver
description: >-
  Regime-adaptive methodology (APEX-TSP), scale-invariant parameterization,
  exact MILP recombination playbook, and pitfalls guide for solving symmetric
  2D Euclidean/CEIL_2D TSP instances (1K to 500K+ cities) near or at proven
  world-record optimality. Use when the user asks to solve, optimize, or beat
  records on TSPLIB / Art / VLSI / World TSP benchmarks, design or tune EAX /
  LKH-3 / Held-Karp / HiGHS MILP TSP pipelines, or debug TSP convergence.
---

# APEX-TSP: Adaptive Large-Scale Euclidean & VLSI TSP Playbook (1K–500K+ Cities)

Use this empirically calibrated, regime-adaptive pipeline to jump straight to
proven-optimal (`0.0000%` on `1K–6K`) or frontier world-record quality
(`0.000%–0.005%` on `85K–100K+`) on any symmetric `EUC_2D` or `CEIL_2D` TSP
instance — without wasting compute on mismatched initialization or unscaled
hyperparameters.

For full 8-benchmark controlled ablation tables (`pr1002` to `mona-lisa100K`),
verified `apex_tsp.py` runs, and local reference paths, read
[mona_lisa_100k_case_study.md](./references/mona_lisa_100k_case_study.md).

---

## 0. First Rule: Choose Regime by Problem Scale (`N`)

Controlled cold-start ablations across `1K–100K` cities show a sharp phase
transition around **`N ≈ 10,000`**:

| Regime | Initialization | Stage 2 EAX | Post-Merge |
| :--- | :--- | :--- | :--- |
| **Small/Medium (`N <= 10,000`, `1–20s`)** | **Skip HK & LKH-3 completely!** Use C++ OpenMP `2-opt + Or-opt` (`POP=80..100`) | **`SMART=7`** (`SMART=2` → `SMART=6 + REPAIR_POL` gate) | Exact 3–5 tour HiGHS DFJ MILP (`< 1s`, hits exact `0.0000%` opt!) |
| **Large-Scale (`N > 10,000`, `90s–6h`)** | **Held-Karp (`KQ=2`) + Full-N 5-opt LKH-3** (`2.0–2.4×` tighter than 2-opt at equal clock!) | True `MULTI=1` + **`SMART=7`** adaptive Stage-2 gate | Degeneracy-aware exact HiGHS MILP (`FREEZE_MAJ` if `branch_M > 14K`) + `SUBINT` + 6-opt LKH-3 |

> **Why:** Below `N ≈ 10K`, `2-opt + Or-opt` takes `< 0.5s` and preserves high
> diversity, whereas LKH-3 seeding wastes startup overhead and over-converges
> small populations (`5–50×` worse). Above `N ≈ 15K` (and especially `N > 50K`
> where `O(n)` Or-opt disables), LKH-3 starts `25×` closer to opt while keeping
> `~23%` edge diversity, dominating both 2-opt EAX (`2.0–2.4×`) and standalone
> LKH-3 (`10–13×`) at identical total wall-clock.

---

## Stage 0: Independent Exact Verifier & Scale-Invariant Calibration

1. **Always verify every candidate tour independently (`EUC_2D` AND `CEIL_2D`):**
   - Detect `EDGE_WEIGHT_TYPE` (`EUC_2D`: `int(hypot + 0.5)` vs `CEIL_2D`:
     `int(ceil(hypot))`) directly from the `.tsp` header in **every** tool
     (verifier, window polisher, MILP).
   - Verify permutation validity (`len == N`, exact set `1..N`) before promoting.
   - Preserve baseline/milestone tours immutably.

2. **Scale-Invariant Hyperparameter Calibration (Zero Instance-Specific Tuning):**
   - Compute `avg_e = init_best / N` blindly from Stage 1 (or SFC estimate × `0.72`):
     - `DESLACK = int(0.80 * avg_e)`
     - `ABORTMARGIN = int(1.40 * avg_e)`
     - `REPAIR_POL = int(0.35 * avg_e)`
     - `SLACK = max(1, int(0.015 * avg_e))` (LKH-3)
     - `SWITCH = 0.000008` (dimensionless — invariant across `28×+` coordinate jumps!)

3. **Held-Karp 1-Tree Duals & Top-8 `α`-Nearness Graph (`N > 10,000` only):**
   - Run self-calibrating subgradient ascent (`UB=0`, `NODENSE=1`) with
     **quadrant neighbors `KQ=2`** (essential on VLSI circuits with empty
     routing channels where pure kNN misses cross-channel bridges!).
   - Extract top-8 `α`-nearness candidates (`KIN=20 KOUT=8`). On 100K art,
     `α`-top-6 covers `99.998%` and `α`-top-8 covers `100.000%` of optimal edges.

---

## Stage 1: Diverse Full-N LKH-3 Population Seeding (`N > 10,000`)

- Mix **rotated Hilbert curves (`1/3`)** and **rotated serpentine strips (`2/3`)**
  normalized to `[0, 1]²`, then run parallel unpartitioned full-N LKH-3 using
  the `α`-nearness graph (`KOPT=5 KOPTFIX=1 KCHAIN=4 KPATCH=1 KPATCHMAX=3`,
  `TAU0=0`).
- **Time budget rule:** Cap total LKH-3 seeding wall-clock to `~20–35%` of total
  budget so EAX gets `>= 65%`.
- **Validation checkpoint:** Starting population should sit within `~0.2%–1.0%`
  of optimal with `~20–25%` pairwise edge diversity.

---

## Stage 2: Entropy-Preserving Nagata EAX (`MULTI=1`) with `SMART=7` Adaptive Gate

1. **Keep true `MULTI=1` (`E_dis = (-ΔL)/(-ΔH)`):** Greedy `MULTI=4` collapses
   diversity early.
2. **Use `SMART=7` Two-Phase Adaptive Stage-2 Gate (Proven Speed + Depth Win):**
   - Ablations proved `SMART=6 + REPAIR_POL` delivers **`2.1×` greater gain per
     generation** and deeper converged asymptotes (especially on VLSI grids &
     full-budget 100K runs), **but is `~6.5×` slower per generation** than
     `SMART=2`.
   - `SMART=7` runs blazing-fast `SMART=2` during early Stage 2, then
     automatically promotes to **`SMART=6 + REPAIR_POL`** (1D `atan2`
     circular-interval blocks + sideways-step `EAX-Block2` subtour absorption +
     2D spatial/half-plane blocks + complement-flip + junction-only 2-opt/Or-opt-1
     repair) once `SMART=2` stalls (`S2GATE_STALL=20`) or reaches `72%` of time.
3. **Correct Convergence & Plateau Tracking (`lastAvg` & `varE`):**
   - Only update `lastAvg` when `stall` resets (`STALL1 ≈ 25`).
   - Under `ALLOW_TIE=1`, track actual varying edges `varE` and never stop on
     `avg - best < 0.5` while `varE > 0`.
4. **Dump Diverse Basins (`POPDUMP=15..30`):** Extract distinct secondary basins
   alongside the primary best.

---

## Stage 3: Degeneracy-Aware Exact HiGHS MILP & Endgame Escalation

1. **Degeneracy-Aware Multi-Basin Exact HiGHS DFJ MILP (`tourmerge_ilp.py`):**
   - Always inspect `branch_M` (degree `>= 3` vertices in the edge union) before
     calling HiGHS:
     - **`branch_M <= 14,000`** (typical for `EUC_2D` art/geographic 2–4 tour
       unions): Solve exact zero-freeze DFJ MILP (`1–20s`, typically halves the
       remaining optimality gap!).
     - **`branch_M > 14,000`** (common on rectilinear VLSI grids like `pla33810`
       / `pla85900` with massive parallel-rail ties): Automatically engage
       `FREEZE_MAJ` so HiGHS stays in its fast solve zone.
   - Use **sparse pure-DFJ cuts** for tour-union MIPs (`0.1–2s/round`). Only add
     Chvátal-Gomory 2-matching blossom cuts (`x(E(H)) + x(T) <= |H| + (|T|-1)//2`)
     when solving large global `α`-threshold verification problems (proved exact
     optimality over **`57,018` branch vertices** / `α <= 0.10` on Mona Lisa 100K!).
2. **`SUBINT` Rounding-Arbitrage Plateau Funnels (`EUC_2D` integer grids):**
   - On `EUC_2D` integer grids, optima harvest thousands of units of rounding bias
     (`int - float = -2,808` on Mona Lisa). Running `SUBINT=+10` and `SUBINT=-10`
     (`1000·d_int ± 10·(s − d_int)`) turns flat zero-cost plateaus into directed
     downhill funnels (`42×` wider continuous-Euclidean exploration, `2,771` diff
     edges in 120s at zero integer loss), then collides opposite poles via exact
     MILP and deep 6-opt LKH-3 (`KOPT=6 KCHAIN=5 KPATCHMAX=4`).
3. **Final Polish:** Dynamic-bbox `CEIL_2D`/`EUC_2D` overlapping window polish
   (`fast_polish_any.py`), `./tunnel`, and deep 6-opt LKH-3 finish.

---

## Hard-Won Pitfalls & Anti-Patterns

- **Using LKH-3 seeding on `N <= 10K` under short clocks:** Over-converges
  initial diversity and loses `5–50×` to C++ `2-opt+Or-opt` EAX.
- **Hardcoding `EUC_2D` or Mona Lisa grid bounds / `DESLACK=45`:** Fails silently
  on `CEIL_2D` or `28×`-scaled VLSI benchmarks; always auto-detect metric and
  auto-scale from `avg_e = init_best / N`.
- **Leaving dense Blossom cuts inside tour-union MIPs:** Slows HiGHS `~200×`
  (`0.2s → 60s`) on 6–12 tour unions; keep pure sparse DFJ for tour unions, and
  reserve Blossom cuts for global `α`-threshold exact proofs.
- **Auto-enabled `O(n)` Or-opt on `40K–50K` spatial windows (`NOOROPT=1`):**
  Causes `30×` init slowdown (`215s → 7s`).
- **`static thread_local std::vector` inside OpenMP loops on macOS `g++`:**
  Rare heap corruption; always use plain stack-local vectors.
- **Padding elite Stage-2 walks (`POP > #SEEDS`):** Random bare 2-opt tours blow
  `varE` to `~250K` and slow Stage 2 by `10×`.
