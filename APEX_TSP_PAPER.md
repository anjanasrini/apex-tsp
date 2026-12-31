# APEX-TSP: Regime-Adaptive Phase-Gated Edge Assembly Crossover and Exact Sparse-MILP Recombination Across Two Orders of Magnitude (1K–100K Cities)

**Authors:** Anjana Srinivas, Gemini Neon  
**Date:** December 2026  
**Code & Verified Tours:** [https://github.com/anjanasrini/apex-tsp](https://github.com/anjanasrini/apex-tsp) (MIT License)

---

## Abstract

Solving symmetric 2D Traveling Salesman Problem (TSP) instances near or at proven optimality across widely varying scales (1,000 to 100,000+ cities), domains (geographic, stipple art, rectilinear VLSI microchips), and distance metrics (`EUC_2D` vs. `CEIL_2D`) exposes four structural failure modes: initialization regime inversion across problem scales, a sharp speed-versus-depth tradeoff in Stage-2 Edge Assembly Crossover (EAX), coordinate-scale and rectilinear-degeneracy sensitivity, and flat integer-grid rounding plateaus. We present **APEX-TSP**, an open-source C++/Python solver (requiring no commercial MIP solver and no Concorde library) that resolves these failure modes through five empirically validated mechanisms: (1) an automatic regime router separating small/medium instances ($N \le 10{,}000$) from large-scale frontier instances ($N > 10{,}000$) with budget-safe adaptive scheduling; (2) zero-peeking scale-invariant parameter calibration derived from Stage-1 average edge length with small-scale integer floors; (3) **`SMART=7`**, an adaptive two-phase Stage-2 EAX gate transitioning from rapid tabu E-set descent (`SMART=2`) to multi-geometry 1D circular-interval and junction-repair EAX (`SMART=6 + REPAIR_POL`); (4) a degeneracy-aware contracted-multigraph HiGHS MILP tour merger paired with Chvátal-Gomory 2-matching blossom cuts (`tools/edge_set_ilp.py`) for large-scale restricted-subgraph optimality verification; and (5) **`SUBINT`** lexicographic sub-integer tie-breaking funnels for escaping `EUC_2D` rounding plateaus. On a single 6-core desktop (Intel i5-9600K), cold-start **APEX-TSP v1.2** achieves **`0.0140%` mean gap** (to proven optimum on 37/42 instances and open best-known solution on 5/42), **`0.0044%` median gap**, **`0.0695%` worst-case max gap**, and **`0/42` severe budget overruns (`> 10%`; 1 minor `+9.4%` overrun on `u2319`)** across **42 benchmarks** spanning four domains—all 33 symmetric 2D (`EUC_2D`/`CEIL_2D`) TSPLIB instances with $N \ge 1{,}000$ (`15/26` exact small/medium global optima, `0.0127%` mean), 3 National TSPs (`sw24978`, `bm33708`, `ch71009`; `0.0179%` mean), and 6 University of Bonn VLSI microchips (`dga9698`–`fna52057`; `0.0191%` mean, `+1` unit on `xvb13584`)—across a **`6,600×` edge-length dynamic range** with zero per-instance tuning. In controlled equal-wall-clock ablations on `d18512` and `pla33810`, seeding EAX with our internal 5-opt Lin-Kernighan engine (`tsp7`) cuts optimality gaps **`1.57×–2.38×`** (`SMART=2`) and **`1.52×–1.92×`** (`SMART=6 + REPAIR_POL`) over vanilla `2-opt+Or-opt` EAX, and **`9.6×–10.5×`** (`SMART=2`, up to **`12.8×`** with `SMART=6 + REPAIR_POL`) over 6-core standalone `tsp7`; on `pla85900` (`CEIL_2D`), blind zero-shot `POP=300` reaches **`+0.00506%`** (`142,389,843`); and on `mona-lisa100K`, APEX-TSP independently **ties Yuichi Nagata's 17-year-old world record (`5,757,191`)** across 46+ verified basins (`5,757,198` raw from scratch at `POP=900`) and proves **exact restricted-subgraph optimality** of `5,757,191` over `57,018` branch vertices / `91,647` edges ($\alpha \le 0.10$ union incumbent tour) in `574.6s` using open-source HiGHS.

> **Verified Headline Results (Single 6-Core Desktop, Intel i5-9600K, Open-Source Stack Only):**
>
> - **42-Instance Cross-Domain Cold-Start Suite (Zero Tuning, `44.2 min` Total):** Across **all 33 symmetric 2D TSPLIB instances ($N \ge 1{,}000$)** + **3 National TSPs (`25K–71K`)** + **6 Bonn VLSI Microchips (`9.7K–52.1K`)**, `apex_tsp.py` v1.2 achieved **`0.0140%` mean gap** (to proven optimum on 37/42 and open BKS on 5/42), **`0.0044%` median gap**, **`0.0695%` max gap**, **`0/42` severe (`> 10%`) budget overruns** (1 minor `+9.4%` overrun on `u2319`), and **`42/42` independently verified tours** across a **`6,600×` edge-length scale range** ($\bar{e} \in [2.8, 18{,}660]$).
> - **Mona Lisa 100K (`mona-lisa100K.tsp`, `EUC_2D`):** Independently **tied Yuichi Nagata's 2009 world record (`5,757,191`)** across 46+ distinct verified basins; reached **`5,757,198` raw (`+0.00012%`)** from scratch in a single `POP=900` run (`~11.4h` EAX); proved **exact restricted-subgraph optimality** of `5,757,191` over **`57,018` branch vertices / `91,647` edges** ($\alpha \le 0.10$ union incumbent tour) in `574.6s` via Blossom-strengthened HiGHS MILP (`tools/edge_set_ilp.py`).
> - **VLSI Microchips (9 Real Chip Layouts, `7.4K–85.9K`):** Blind zero-shot `POP=300` (`~10.6h`) on Bell Labs `pla85900` (`CEIL_2D`) achieved **`142,389,843` (`+0.00506%`)** vs Concorde's proven optimum (`142,382,641`, Applegate et al., 2009); across 6 University of Bonn VLSI chips (`dga9698`–`fna52057`), cold-start `v1.2` averaged **`+0.0191%`** (hitting **`+1` unit / `+0.0027%`** on `xvb13584` in `99.3s`).
> - **Controlled Equal-Wall-Clock Ablations (`1K–100K` Cities):** On `1K–6K` TSPLIB, `2-opt+Or-opt` EAX (`SMART=2`) beats 6-core standalone internal LK (`tsp7`) by **`27×–55×`** and beats `tsp7`-seeded EAX by **`3.9×–62×`** (with 5-tour HiGHS ILP on `SMART=6` hitting **4/4 exact optima**); on `d18512`/`pla33810`, `tsp7`-seeded EAX cuts gaps **`1.57×–2.38×`** (`SMART=2`) and **`1.52×–1.92×`** (`SMART=6+RPOL`) vs vanilla EAX and **`9.6×–10.5×`** (`SMART=2`, up to **`12.8×`** with `SMART=6+RPOL`) vs 6-core `tsp7`; on paired `300s` Stage-2 forks, **`SMART=7`** matches `SMART=6+RPOL` on `pla85900` (`2/2` seeds, `142,398,396`) while gaining **`2.5×`** more than `SMART=6+RPOL` on `mona-lisa100K`.

---

## 1. Introduction & Positioning

The Symmetric 2D Traveling Salesman Problem (TSP) has been pushed to extraordinary levels over five decades by four foundational pillars: **Held-Karp 1-tree Lagrangean duals & `α`-nearness sparsification** (Held & Karp, 1970; Helsgaun, 2000), **chained and Helsgaun Lin-Kernighan sequential `k`-opt with non-sequential patching** (Lin & Kernighan, 1973; Applegate, Cook & Rohe, 2003; Helsgaun, 2009, 2017), **entropy-preserving Edge Assembly Crossover (EAX)** (Nagata & Kobayashi, 1997, 2013), and **exact branch-and-cut tour merging** (Cook & Seymour, 2003; Applegate et al., 2006).

In practice, however, researchers and practitioners attempting to reach near-record or optimal tours across varying problem scales (`1,000` to `100,000+` cities), domains (geographic, stipple art, rectilinear VLSI layouts), and metrics (`EUC_2D` vs `CEIL_2D`) face four sharp operational failures:

1. **Initialization Regime Inversion:** Standard `2-opt + Or-opt` EAX dominates at small scale (`N <= 10K`), yet catastrophically starves above `N = 50K` (where `O(n)` Or-opt becomes prohibitive and bare `2-opt` starts `+5%–7%` above optimal). Conversely, blindly seeding EAX with our internal 5-opt Lin-Kernighan engine (`tsp7`) at small scale (`N <= 6K`) *degrades* solution quality `3.9×–62×` by consuming startup time and collapsing initial diversity.
2. **Stage-2 Speed-vs-Depth Dilemma:** Sophisticated multi-geometry E-set constructors achieve `>2×` greater tour improvement per generation and deeper converged asymptotes, but run `~6.5×` slower per generation than lightweight tabu E-sets — causing them to lose under tight wall-clock limits.
3. **Hidden Scale & Degeneracy Traps:** Hyperparameters tuned on one coordinate scale (`avg_edge ≈ 57.6` on Mona Lisa) silently misbehave on fine VLSI grids (`avg_edge ≈ 2.8` on Bonn chips) or `28×`-scaled layouts (`avg_edge ≈ 1,658` on `pla85900`), while massive rectilinear parallel-rail degeneracy (`75,520` tied edges on `pla85900`) causes naive exact tour-merging MILPs to stall.
4. **Integer-Grid Rounding Plateaus:** On `EUC_2D` integer grids, near-optimal solutions form vast flat iso-length plateaus (`7,169` varying edges tied at `5,757,191` on Mona Lisa) driven by thousands of units of integer-rounding arbitrage (`-2,808` units below continuous Euclidean length).

**APEX-TSP** (*Adaptive Phase-gated EAX + Exact-MILP TSP*) resolves all four failure modes in a single, self-contained, open-source C++/Python solver (requiring **no** commercial MIP solvers and **no** Concorde C library). Rather than claiming a brand-new mathematical paradigm, we contribute a **principled, empirically calibrated synthesis** featuring five specific mechanisms validated via controlled equal-wall-clock ablations and a 42-instance cross-domain benchmark suite:

1. **Empirically Bracketed Regime Router (`N <= 10K` vs `N > 10K`) with Budget-Safe Scheduling:** Automatic switching (bracketed between our `6K` and `18.5K` ablations) between zero-overhead C++ `2-opt+Or-opt` EAX and Held-Karp (`KQ=2`) + full-N 5-opt internal LK (`tsp7`) seeded EAX.
2. **Zero-Peeking Scale-Invariant Auto-Calibration with Integer Floors:** Computing all energy slacks, repair windows, and LK pruning tolerances purely from Stage 1's own average edge scale (`init_best / N`) with hard minimum floors for fine integer grids, enabling blind transfer across a `6,600×` edge-length range (`EUC_2D` and `CEIL_2D`).
3. **`SMART=7` Two-Phase Adaptive Stage-2 EAX Gate:** Combines rapid `SMART=2` descent with automatic promotion to **`SMART=6 + REPAIR_POL`** (1D `atan2` circular-interval E-sets, sideways-step subtour absorption, complement-flips, and junction-only local repair polish) once `SMART=2` stalls.
4. **Degeneracy-Aware Exact Contracted-Multigraph HiGHS MILP + Chvátal-Gomory Blossom Verification:** Automatic `branch_M` detection switching between zero-freeze sparse DFJ tour merging (`tourmerge_ilp.py`) and `FREEZE_MAJ`, paired with Chvátal-Gomory 2-matching blossom cuts (`tools/edge_set_ilp.py`) enabling exact restricted-subgraph optimality proofs over `57,018` branch vertices in open-source HiGHS (Huangfu & Hall, 2018; Virtanen et al., 2020).
5. **`SUBINT` Sub-Integer Rounding-Arbitrage Plateau Funnels:** Lexicographic sub-integer tie-breaking (`1000·d_int ± 10·(s − d_int)`) converting flat `EUC_2D` plateaus into directed downhill funnels (`42×` wider continuous-geometry exploration at zero integer loss).

---

## 2. System Architecture

Figure 1 illustrates the complete end-to-end APEX-TSP pipeline. Every instance passes through a header inspector that validates `EUC_2D` or `CEIL_2D` (explicitly rejecting unsupported TSPLIB metrics such as `GEO`, `ATT`, or `EXPLICIT`), routes to Regime A ($N \le 10{,}000$) or Regime B ($N > 10{,}000$), and verifies every candidate tour before output (`verify_tour` internally, plus standalone `verify_any.py` sharing no solver code).

![Figure 1: APEX-TSP regime-adaptive architecture routing instances at N = 10,000 between the zero-overhead Small/Medium Fast Path (left) and the Held-Karp / internal LK (tsp7) / SMART=7 / Degeneracy-Aware HiGHS MILP Large-Scale Frontier Path (right).](figures/apex_tsp_architecture.png)

---

## 3. Core Algorithmic Mechanisms

### 3.1 Regime-Adaptive Initialization & Held-Karp Quadrant Sparsification
For `N > 10,000`, Stage 0 runs self-calibrating Held-Karp 1-tree subgradient ascent (`hk.cpp`, `UB = 0`, target `best · (1 + ε)`) on a sparse graph combining `12`-nearest neighbors with **`KQ = 2` quadrant nearest neighbors** (the two closest points in each of the four planar quadrants). Adding quadrant neighbors is critical on VLSI layouts (`pla33810`, `pla85900`) where empty routing channels isolate dense logic blocks and pure Euclidean kNN omits cross-channel bridge edges. Binary-lifting path-maxima (`alpha.cpp`) then extract the top-8 `α`-nearness candidates per city in `O(N log N)`. On `mona-lisa100K`, `α`-top-6 covers **`99,998 / 100,000` (`99.998%`)** and `α`-top-8 covers **`100,000 / 100,000` (`100.000%`)** of world-record edges.

Stage 1 constructs `POP` diverse starting permutations mixing **rotated/shifted 16-order Hilbert curves (`1/3`)** and **rotated serpentine strips (`2/3`)**, and refines each with short unpartitioned full-N runs of our clean-room internal Lin-Kernighan engine **`tsp7`** (implementing sequential 5-opt moves with 3-way non-sequential patching inspired by Helsgaun, 2009: `KOPT=5`, `KCHAIN=4`, `KPATCHMAX=3`, `TAU0=0`, over the `α`-candidate graph). On `mona-lisa100K`, this starts the EAX population `~25×` closer to optimal than bare 2-opt (`avg ≈ 5,773,000` vs `6,135,000`) while retaining `~23,500` differing edges between initial tour pairs.

For `N <= 10,000`, APEX-TSP **deliberately skips Stages 0 and 1**. As shown in Section 4.1, C++ OpenMP `2-opt + Or-opt` completes in `< 0.5s` while maintaining maximal structural diversity, outperforming `tsp7`-seeded EAX by `3.9×–62×` (`Vanilla_S2`) under `3s–18s` budgets.

### 3.2 Scale-Invariant Automatic Calibration with Small-Scale Integer Floors
Let $\bar{e} = L_{\text{init}} / N$ denote the average edge length of the best tour among the first $\min(20, \text{POP})$ Stage-1 tours (or $0.72 \cdot L_{\text{SFC}} / N$ in the small regime and Stage-1 `SLACK`). All distance-dimensioned solver tolerances are derived automatically in `apex_tsp.py` (`auto_scale_params`) without knowledge of the optimum:
$$\text{DESLACK} = \max(8,\, \operatorname{round}(0.80\,\bar{e})), \qquad \text{ABORTMARGIN}^* = \max(16,\, \operatorname{round}(1.40\,\bar{e}))$$
$$\text{REPAIR\_POL} = \max(4,\, \operatorname{round}(0.35\,\bar{e})), \qquad \text{SLACK}_{\text{LK}} = \max(1,\, \operatorname{round}(0.015\,\bar{e}))$$
while the Stage-1 $\to$ Stage-2 spread threshold is dimensionless (`SWITCH = 8e-6` in `LARGE_FRONTIER_PATH` and `1e-5` in `SMALL_FAST_PATH`). (*`ABORTMARGIN` is computed for optional `MULTI > 1` batch mode in `geaxm2.cpp` and is inactive under APEX-TSP's default `MULTI=1` single-child selection.) The hard integer floors (`8, 16, 4, 1`) are essential on dense integer microchip grids such as the University of Bonn VLSI suite ($\bar{e} \approx 2.8$), where pure proportional scaling would round `REPAIR_POL` down to `0` and starve subtour repair. Together with proportional scaling at large $\bar{e}$, this single formula transfers blindly across a **`6,600×` edge-length range** from Bonn VLSI ($\bar{e} \approx 2.8$) through `mona-lisa100K` ($\bar{e} = 57.6$) and `pla85900` ($\bar{e} = 1,658$, `CEIL_2D`) to `dsj1000` ($\bar{e} = 18,660$, `CEIL_2D`).

### 3.3 Entropy-Preserving `MULTI=1` EAX, `SMART=6`, and the `SMART=7` Adaptive Gate
Following Nagata & Kobayashi (2013), APEX-TSP strictly preserves **single-child-per-pair (`MULTI=1`)** selection using the entropy-penalized gain ratio $E_{\text{dis}} = (-\Delta L)/(-\Delta H)$, avoiding premature diversity collapse. Two subtle convergence bugs common in EAX implementations are fixed in `geaxm2.cpp`: (i) `lastAvg` is updated *only* when the stall counter resets (preventing premature Stage-1 termination during slow monotonic descent), and (ii) under `ALLOW_TIE=1`, convergence checks exact varying edge count `varE` across population edge frequencies rather than stopping whenever `avg - best < 0.5`.

In Stage 2, our **`SMART=6`** E-set generator blends five complementary operators:

1. **Sideways-Step `EAX-Block2` Subtour Absorption (25%):** Iteratively adds AB-cycles straddling the smallest current subtour (up to 18 rounds, top-12 candidates), allowing up to 2 sideways steps (`ns_new == ns_cur`) with automatic revert to the best prefix.
2. **1D Tour-Order Circular-Interval Blocks (25%):** Maps every AB-cycle $c$ to its circular mean position $\bar{p}(c) = \frac{N}{2\pi}(\operatorname{atan2}(\sum_{v \in c}\sin\frac{2\pi\,\text{pos}_A(v)}{N},\,\sum_{v \in c}\cos\frac{2\pi\,\text{pos}_A(v)}{N}) \bmod 2\pi)$ along parent $A$ and selects contiguous circular intervals of AB-cycles. Unlike 2D spatial balls, a contiguous 1D tour interval induces only **2 arc cuts on parent $A$**, enabling clean full-canvas macro-swaps with minimal subtour fragmentation.
3. **2D Spatial-Ball / Half-Plane Blocks + Boundary Absorption (25%):** Up to 250 AB-cycles bounded by energy slack `DESLACK`.
4. **Distant Subtour-Bridging Tabu Search (15%):** Targets AB-cycles spanning disjoint subtours anywhere on the canvas.
5. **Complement-Flip (`all \ S`) & `EAX-Rand` (10%):** Drops `1..min(10, |C|/3)` cycles and swaps the entire complement.

For Stage-2 near-miss children (`2 <= subtours <= 16`, $\Delta L \in [-5, \text{REPAIR\_POL}]$), **`REPAIR_POL`** executes ultra-local 2-opt + exact Or-opt-1 (3-opt) strictly on subtour-repair junction vertices and their 1-hop tour neighbors (`< 5%` overhead).

**The `SMART=7` Adaptive Two-Phase Gate:** Our controlled large-scale Stage-2 forks (Section 4.3, Table 3) show that `SMART=6 + REPAIR_POL` yields **`2.1×` larger improvement per generation** and deeper converged asymptotes, yet runs **`~6.5×` slower per generation** than `SMART=2`. **`SMART=7`** resolves this tradeoff by running rapid `SMART=2` (`gRepairPol = 0`) at Stage-2 entry until either `stall >= S2GATE_STALL` (`20` gens in `LARGE_FRONTIER_PATH`, `15` in `SMALL_FAST_PATH`) or `72%` of the EAX clock has elapsed—automatically promoting to **Phase 2B (`SMART=6 + REPAIR_POL`)** to break through `SMART=2` plateaus (validated directly in Table 3).

### 3.4 Degeneracy-Aware Exact HiGHS MILP & Chvátal-Gomory Blossom Proofs
Given distinct tours $T_0, T_1, \dots, T_k$, `tourmerge_ilp.py` forms their edge union $E = \bigcup_j E(T_j)$ and **contracts every maximal degree-2 chain** into a single weighted meta-edge (`lb = 1` whenever a chain contains at least 1 interior vertex), yielding a compact multigraph over the `branch_M` vertices of degree at least 3. We solve the exact TSP over this multigraph via HiGHS (`scipy.optimize.milp`) using LP-relaxation warmup + lazy Dantzig-Fulkerson-Johnson (DFJ) subtour elimination cuts (with automatic `presolve=False` fallback when SciPy returns `res.status == 2` / HiGHS Status 8 numerical false-infeasibility).

Two empirical guardrails make this practical across all domains:

- **Degeneracy Guard (`branch_M > 14,000`):** On `EUC_2D` art/geographic benchmarks, 3–4 independent tours yield `branch_M ≈ 4,000–7,000` and solve to proven optimality in `1–15s`. On rectilinear VLSI grids (`pla33810`, `pla85900`), parallel-rail ties inflate `branch_M` to `38,000+`; APEX-TSP measures `branch_M` beforehand and automatically engages `FREEZE_MAJ` to keep HiGHS in its fast solve regime.
- **Sparse DFJ (`tourmerge_ilp.py`) vs. Chvátal-Gomory 2-Matching Blossom Cuts (`tools/edge_set_ilp.py`):** For any vertex subset $H \subset V$ and any odd-cardinality edge subset $T \subseteq \delta(H)$, summing $2x(E(H)) + x(T) \le 2|H|$ with $x(T) \le |T|$ and rounding down yields the universally valid Chvátal-Gomory rank-1 blossom inequality on any degree-2 multigraph:
  $$x(E(H)) + x(T) \;\le\; |H| + \frac{|T| - 1}{2}$$
  We observed a sharp operational split: **keep pure sparse DFJ cuts (`tourmerge_ilp.py`) for tour-union MIPs** (dense blossom rows slow MIP simplex `~200×` on 6–12 tour unions), **and activate blossom cuts (`tools/edge_set_ilp.py`) for restricted `α`-threshold optimality proofs**—where separating blossom cuts on fractional LP components lifted the LP bound by `+8,419` units and enabled HiGHS to prove **exact restricted-subgraph optimality of `5,757,191` over `57,018` branch vertices / `91,647` edges ($\alpha \le 0.10$ edge set union incumbent tour) in `574.6s`**. (True global optimality over the complete graph $K_{100,000}$ remains open against Concorde's `5,757,084` LP lower bound.)

### 3.5 `SUBINT` Sub-Integer Rounding-Arbitrage Plateau Funnels (`EUC_2D`)
Measuring the continuous Euclidean length $\sum \sqrt{\Delta x^2 + \Delta y^2}$ of Mona Lisa's `5,757,191` integer tours revealed **`float = 5,759,999.18`** — meaning integer `EUC_2D` optima harvest **`-2,808.18` units of `ℤ²` rounding arbitrage** (preferring algebraic distances like $\sqrt{2} \to 1, \sqrt{20} \to 4, \sqrt{29} \to 5$ that round downward). By defining a lexicographic scaled distance:
$$D_{\text{sub}}(u, v) = 1000\,d_{\text{int}}(u, v) + \operatorname{round}(\beta\,(s(u, v) - d_{\text{int}}(u, v))), \quad \beta \in \{+10, -10\}$$
every flat $\Delta d_{\text{int}} = 0$ plateau transition becomes a strict downhill move under $E_{\text{dis}}$ without violating primary integer optimality (`|Δ_tie| <= 5` per edge out of `1000`). Note that `geaxm2.cpp` stores scaled edge weights in 32-bit signed `int`, restricting `SUBSCALE=1000` to `EUC_2D` instances whose single-edge distances stay below $2.14 \times 10^6$.

### 3.6 Budget-Safe Adaptive Scheduling (`v1.2`)
Full-suite testing across all 36 TSPLIB and National instances revealed three wall-clock scheduling failure modes in our initial `v1.0` orchestrator, each resolved in `v1.2` (calibrated to our 3.7 GHz Intel i5-9600K test machine):

1. **Epoch-0-Aware Stage-1 `tsp7` Sizing ($N > 10{,}000$):** Because `tsp7` requires ~1.1s to initialize at $N = 25\text{K}$ and ~2.6s at $N = 71\text{K}$, blindly splitting tight budgets across 3 runs starved per-tour limits below Epoch-0 startup time—feeding raw `+35%–43%` SFC tours into EAX on `sw24978`, `ch71009`, and `pla85900`. Enforcing $\text{lkh\_pt} = \min(16.0,\, 1.15 \max(2.0,\, N/7500))$ and sizing both `POP` and `n_runs` so Stage-1 `tsp7` always completes Epoch 0 within ~36% of the run budget eliminated this failure completely (`497×–1,205×` gap reduction across `sw24978`, `pla85900`, and `ch71009`; for $N > 120\text{K}$ the `16s` cap should be lifted).
2. **Empirical `last_dt` Small-Path Early Refill ($N \le 10{,}000$):** Computing initial `n_runs` from $\min(3, \max(1, \lfloor (T - T_{\text{milp}})/\max(2.2, N/420)\rfloor))$ prevents starving medium instances (`fnl4461`, `pla7397`), while measuring each completed run's actual duration `last_dt` automatically refills spare wall-clock with up to 4 independent seeds followed by exact MILP.
3. **Strict MILP, Polish, and Tunnel Timeouts:** Bounding `tourmerge_ilp.py` round counts and subprocess timeouts to `milp_reserve` (and `./tunnel` to `<= 25s`, `--polish` and `--subint` MILP to remaining clock) reduced severe wall-clock overruns (`> 10%`) from `11/36` to **`0/42`** (leaving only 1 minor `+9.4%` overrun on `u2319`: `13.13s` vs `12s` budget).

---

## 4. Experimental Evaluation & Controlled Ablations

All experiments ran on a single **6-core Intel Core i5-9600K @ 3.70 GHz (40 GB RAM, macOS x86_64)** using `g++-16 -O3 -std=c++17 -march=native -fopenmp` and `Python 3.11` with SciPy 1.11.1 HiGHS on standard TSPLIB (Reinelt, 1991), UWaterloo National, Bonn VLSI (Rohe / Cook), and Mona Lisa Challenge instances. Every reported tour was verified independently by `verify_any.py` (exact permutation + TSPLIB `EUC_2D`/`CEIL_2D` arithmetic).

**Baseline Scope Note:** Controlled ablations in Sections 4.1–4.3 compare APEX-TSP components against our own clean-room internal engines—standalone 6-core `tsp7` (sequential 5/6-opt LK with patching) and `geaxm2 (SMART=2)`—rather than Keld Helsgaun's official LKH-3 binary or Yuichi Nagata's official GA-EAX binary. Head-to-head benchmarking against those official binaries is left to future work.

### 4.1 Small/Medium Cold-Start Ablation (`1K–6K` Cities, `3s–18s`, 5 Paired Seeds)
Every method starts cold at `t = 0` and pays all Held-Karp and `tsp7` initialization time inside `T_total` (Table 1; raw log: `small_results.json`).

| Instance (`N`, Opt, `T_total`) | `tsp7_6x` Cold (Mean) | `Vanilla_EAX_S2` (`2opt+Or`) | `Vanilla_EAX_S6` (`+SMART6+RP`) | `tsp7_EAX_S2` (HK+`tsp7`) | `Vanilla_S6` Opt Hits | 5-Tour HiGHS ILP (`S6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pr1002` (`1,002`, `259,045`, `3s`) | `+0.1136%` | **`+0.0026%`** (`0.8s`) | `+0.0263%` (`0.8s`) | `+0.1624%` | `1/5` (S2: **`3/5`**) | **`259,045` (`0.0000%`)** |
| `pcb3038` (`3,038`, `137,694`, `8s`) | `+0.1254%` | `+0.0046%` (`4.6s`) | **`+0.0020%`** (`4.6s`) | `+0.0231%` | **`3/5`** (S2: `1/5`) | **`137,694` (`0.0000%`)** |
| `fnl4461` (`4,461`, `182,566`, `12s`) | `+0.0891%` | `+0.0032%` (`8.3s`) | **`+0.0023%`** (`9.5s`) | `+0.0903%` | **`2/5`** (S2: `0/5`) | **`182,566` (`0.0000%`)** |
| `rl5934` (`5,934`, `556,045`, `18s`) | `+0.5491%` | **`+0.0099%`** (`4.4s`) | `+0.0213%*` (`5.2s`) | `+0.0383%` | **`1/5`** (S2: `0/5`) | **`556,045` (`0.0000%`)** |

*\*`Vanilla_EAX_S6` beat `Vanilla_EAX_S2` on 3/5 seeds on `rl5934` (hitting exact opt `556,045` in `5.2s`), with one outlier seed (`556,550`).*

**Finding 1 (Small-Scale Phase Inversion):** Below `N ≈ 10K`, `2-opt + Or-opt` EAX (`Vanilla_S2`) beats 6-core standalone `tsp7` by **`27×–55×`** and beats `tsp7`-seeded EAX by **`3.9×–62×`** (`Vanilla_S6` beats `tsp7` by `4.3×–62×` and `tsp7`-seeded EAX by `1.8×–39×`) because `tsp7` seeding consumes startup clock and over-converges small populations. Exact 5-tour HiGHS MILP (`< 0.5s`) on the `Vanilla_S6` runs reaches **exact proven global optimality (`0.0000%`) on 4/4 instances** (`Vanilla_S2`'s 5-tour ILP reached `3/4` optima, `+1` unit on `fnl4461`).

### 4.2 Large-Scale Equal-Total-Wall-Clock Ablation (`18.5K–33.8K` Cities, 3 Paired Seeds)
Stage-1 `tsp7` seeding time (`~57s` on `d18512`, `~97s` on `pla33810`) is **strictly subtracted** from EAX's budget so all five methods consume identical total wall-clock (Table 2; raw log: `part1_results.json`).

| Method (Equal Total Wall-Clock) | `d18512` (`90s`, `EUC_2D`) Mean | `d18512` 3-Tour ILP | `pla33810` (`150s`, `CEIL_2D`) Mean | `pla33810` Best-of-3 / 3-Tour ILP* |
| :--- | :---: | :---: | :---: | :---: |
| `Pure_tsp7_6x` (6 parallel deep `tsp7`) | `+0.1025%` (`+661`) | `+0.0941%` | `+0.4506%` (`+297,595`) | `+0.3926%` |
| `A: Vanilla 2-opt+Or-opt + SMART=2` | `+0.0254%` (`+164`) | `+0.0127%` | `+0.0676%` (`+44,678`) | `+0.0595%` |
| `B: 2-opt+Or-opt + HK CAND + SMART=2` | `+0.0269%` (`+174`) | `+0.0112%` | `+0.0678%` (`+44,769`) | `+0.0589%` |
| `C: tsp7 Init + HK CAND + SMART=2` | **`+0.0107%` (`+69`)** | **`+0.0051%` (`+33`)** | `+0.0430%` (`+28,427`) | `+0.0331%` |
| `D: tsp7 Init + HK CAND + SMART=6 + RPOL` | `+0.0167%` (`+108`) | `+0.0062%` (`+40`) | **`+0.0353%` (`+23,290`)** | **`+0.0222%` (`+14,668`)** |

*\*On rectilinear `pla33810`, un-frozen 3-tour HiGHS ILP produced `0` improvement over `Best-of-3` (`ilp3 == best3`) for all 5 methods due to parallel-rail degeneracy, directly motivating APEX-TSP's `branch_M > 14,000` `FREEZE_MAJ` guard.*

**Finding 2 (Large-Scale Crossover):** At $N = 18.5\text{K}$–$33.8\text{K}$, full-$N$ `tsp7` seeding (`A → C` and `B → D`) wins **6/6 paired seeds** (`B → C` wins **5/6 seeds**, trailing `B` by `+552` on `pla33810` Seed 2). Method `C` (`SMART=2`) cuts mean optimality gap **`1.57×–2.38×`** vs `A` (`2.38×` on `d18512`, `1.57×` on `pla33810`) and **`9.6×–10.5×`** vs `Pure_tsp7_6x`, while Method `D` (`SMART=6 + RPOL`) cuts mean gap **`1.52×–1.92×`** vs `A` (`1.92×` on `pla33810`) and **`12.8×`** vs `Pure_tsp7_6x` on `pla33810`. Notably, **`CAND` alone on 2-opt EAX (`A → B`) yielded a null effect**—its primary leverage comes from powering `tsp7` seeding and candidate-augmented MILP.

### 4.3 Paired Large-Scale Stage-2 Forks (`SMART=2` vs `SMART=6` vs `SMART=7`) & `SUBINT` Ablation
Forking identical Stage-1-converged `POP=240` populations (`STAGE2=1`, 2 paired seeds `401, 402 × 300s`; raw logs: `part2_results.json` & `smart7_ablation.json`):

| Instance (`POP=240`, `300s` Stage 2) | Stage-1 Handoff | `SMART=2` | `SMART=6 + RPOL` | **`SMART=7` (Adaptive Gate)** |
| :--- | :---: | :---: | :---: | :---: |
| **`pla85900`** (`85.9K`, `CEIL_2D`) | `142,408,936` | `142,398,402 / 402` (`avg` stuck `+5,216`) | **`142,398,396 / 396`** (`avg == best`) | **`142,398,396 / 396`** (promoted gen `789/844`; `avg == best`) |
| **`mona-lisa100K`** (`100K`, `EUC_2D`) | `5,758,038` | **`5,757,544 / 593`** (`209` gens, `-2.36`/gen) | `5,757,880 / 880` (`32` gens, `-4.94`/gen) | **`5,757,646 / 639`** (`2.5×` deeper than `S6`; promoted gen `145`) |

`SMART=7` resolves the Stage-2 speed-vs-depth tradeoff empirically: on `pla85900` it ran fast Phase 2A (`SMART=2`) to `142,398,402` in `203–216s`, auto-promoted to Phase 2B (`SMART=6 + REPAIR_POL`), and within 11 generations broke through to **`142,398,396`** while collapsing population `avg` by `-5,277` to match `SMART=6 + RPOL` on 2/2 seeds. On `mona-lisa100K`, where pure `SMART=6 + RPOL` was clock-starved (`-158` gain), `SMART=7` gained **`-392 / -399`** (**`2.5×` deeper** than `SMART=6 + RPOL`) while recovering `76%` of `SMART=2`'s lead over `SMART=6 + RPOL` (`84%` of `SMART=2`'s total gain).

**Controlled 3-Way `SUBINT` Ablation (`mona-lisa100K`, `120s`, exact same 56-tour `5,757,191` pool & seed `501`):**

- `SUBINT=0`: `int = 5,757,191`, `float = 5,760,006.92` (`Δfloat = +7.74`), `1,829` diff edges from start.
- `SUBINT=+10`: `int = 5,757,191`, **`float = 5,759,845.95` (`-153.23`)**, `1,822` diff edges.
- `SUBINT=-10`: `int = 5,757,191`, **`float = 5,760,170.50` (`+171.32`)**, `1,550` diff edges.
- **Opposite-pole separation (`POS10` vs `NEG10`):** **`2,771` differing edges** (`52%` farther than standard plateau walks) spanning **`324.55` continuous Euclidean units** (`42×` wider continuous-geometry exploration than `SUBINT=0`, at zero integer penalty). Demonstrating whether `SUBINT` also improves *integer* tour length on suboptimal instances remains future work.

### 4.4 Frontier Benchmarks (`mona-lisa100K` & Blind Zero-Shot `pla85900`)

| Benchmark & Run | Wall-Clock (6-Core) | Raw Tour | Final Polished / Merged | Gap to Opt / Record |
| :--- | :---: | :---: | :---: | :---: |
| `mona-lisa100K` — Bare 2-opt `geaxm` (`POP=240–300`) | `~1.5–2.5h` | `5,757,235–253` | — | `+0.00076%–0.00108%` |
| `mona-lisa100K` — Pure `tsp7` Init `POP=300 / 540` | `~1.9h / 3.2h` | `5,757,215 / 203` | `5,757,203` | `+0.00021%` |
| `mona-lisa100K` — Pure `tsp7` Init `POP=600` (`SMART=6`) | `~4.7h` (`4.1h` EAX) | `5,757,201` | `5,757,198` (`+7`) | `+0.00012%` |
| `mona-lisa100K` — Pure `tsp7` Init **`POP=900`** (`SMART=6`) | `~11.4h` EAX (`~15h` tot.) | **`5,757,198`** (`+7`) | **`5,757,198`** (4 basins) | **`+0.00012%`** |
| `mona-lisa100K` — Multi-Basin Exact 3-Tour HiGHS MILP | Multi-day campaign | — | **`5,757,191`** (46+ basins) | **`0.00000%` (Tied Record)** |
| `pla85900` (`85.9K` `CEIL_2D`) — **Blind One-Shot `POP=300`** | `~10.6h` (`6.9h` EAX) | `142,395,239` | **`142,389,843`** | **`+0.00506%`** (vs Concorde) |

### 4.5 Comprehensive 42-Instance Cross-Domain Cold-Start Suite (Zero Tuning, `v1.2`)

To test generalization across scales, metrics, and domains without per-instance tuning, we evaluated unified `apex_tsp.py` (`v1.2`, single seed `--seed 101`, `--threads 6`, zero precomputed files) across **42 benchmarks**: (i) **all 33 symmetric 2D (`EUC_2D`/`CEIL_2D`) TSPLIB instances with $N \ge 1{,}000$** (Reinelt, 1991—complete for 2D metrics; excluding only the non-2D `EXPLICIT` matrix instance `si1032`), (ii) **3 representative UWaterloo National TSPs** spanning `25K–71K` (`sw24978`, `bm33708`, `ch71009`), and (iii) **6 openly accessible University of Bonn VLSI microchip layouts** spanning `9.7K–52.1K` (`dga9698`–`fna52057`; Cook / Rohe; `sra104815.tsp` returned HTTP 403 from the UWaterloo host and was excluded). Reference lengths are proven global optima on **37/42** instances and open best-known solutions (BKS) on **5/42** (`pjh17845`, `bm33708`, `bby34656`, `fna52057`, `ch71009`). Because `v1.2` modified only `SMALL_FAST_PATH` ($N \le 10{,}000$), the 10 unchanged `LARGE_FRONTIER_PATH` TSPLIB/National results were carried over from `v1.1` (exact same code path).

#### Engineering Impact of Full-Suite Testing (`v1.0` $\to$ `v1.1` $\to$ `v1.2`, 36 TSPLIB + National Benchmarks)
| Solver Version | Mean Gap (36 inst.) | Median Gap | Worst-Case Max Gap | Total Wall-Clock | Overruns (`> 10%` / any) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.0` (initial orchestrator) | `2.2024%` | `0.0015%` | `37.7212%` (`ch71009`) | `121.3 min` | `11 / 11` |
| `v1.1` (+ Epoch-0 `tsp7` sizing & MILP caps) | `0.0164%` | `0.0040%` | `0.1206%` (`u1817`) | `31.4 min` | `0 / 1` (`u2319`: `+2.4%`) |
| **`v1.2` (+ empirical `last_dt` small refill)** | **`0.0131%`** (`168×` tighter) | **`0.0039%`** | **`0.0695%`** (`543×` lower) | **`31.8 min`** | **`0 / 1`** (`u2319`: `+9.4%`) |

#### Cross-Domain Cohort Summary (`apex_tsp.py` v1.2, All 42 Benchmarks; 37 Proven Opt / 5 Open BKS)
| Benchmark Cohort | Count | Exact Opt (`0.0000%`) | Mean Gap | Median Gap | Max Gap | Total Time | `> 10%` Overruns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL 42 COLD-START BENCHMARKS** | **42** | **15** | **`0.0140%`** | **`0.0044%`** | **`0.0695%`** | **`44.2 min`** | **`0 / 42`** |
| All 33 2D TSPLIB ($N \ge 1{,}000$) | 33 | 15 | `0.0127%` | `0.0029%` | `0.0695%` | `21.3 min` | `0 / 33` |
| — Small/Med TSPLIB (`1K–7.4K`) | 26 | 15 | `0.0114%` | `0.0000%` | `0.0695%` | `3.6 min` | `0 / 26` |
| — Large TSPLIB + National (`11.8K–86K`) | 10 | 0 | `0.0178%` | `0.0088%` | `0.0541%` | `28.2 min` | `0 / 10` |
| UWaterloo National TSPs (`25K–71K`) | 3 | 0 | `0.0179%` | `0.0136%` | `0.0313%` | `10.5 min` | `0 / 3` |
| **Bonn VLSI Microchip TSPs (`9.7K–52.1K`)** | **6** | **0** | **`0.0191%`** | **`0.0196%`** | **`0.0332%`** | **`12.4 min`** | **`0 / 6`** |

![Figure 2: APEX-TSP v1.2 zero-tuning cold-start performance across all 42 benchmarks plus the multi-run Mona Lisa 100K frontier tie, showing smooth transition across the N = 10,000 regime router, v1.0-to-v1.2 bug-fix impact, and 6,600x coordinate edge-scale invariance.](figures/apex_tsp_42bench_overview.png)

#### Complete Per-Instance Cold-Start Results (All 42 Benchmarks, Independently Verified; Raw Logs: `suite_results_v1.2.json`, `vlsi_results_v1.2.json`)
| Instance | `N` | Domain / Metric | Regime | Verified Tour | Opt / BKS | Gap | Time / Budget |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dsj1000` | 1,000 | TSPLIB (`CEIL_2D`) | `SMALL` | **18,660,188** | 18,660,188 | **`0.0000%` OPT** | 2.8 / 10s |
| `pr1002` | 1,002 | TSPLIB (`EUC_2D`) | `SMALL` | **259,045** | 259,045 | **`0.0000%` OPT** | 3.1 / 10s |
| `u1060` | 1,060 | TSPLIB (`EUC_2D`) | `SMALL` | **224,094** | 224,094 | **`0.0000%` OPT** | 4.8 / 10s |
| `vm1084` | 1,084 | TSPLIB (`EUC_2D`) | `SMALL` | **239,297** | 239,297 | **`0.0000%` OPT** | 3.1 / 10s |
| `pcb1173` | 1,173 | TSPLIB (`EUC_2D`) | `SMALL` | **56,892** | 56,892 | **`0.0000%` OPT** | 3.5 / 10s |
| `d1291` | 1,291 | TSPLIB (`EUC_2D`) | `SMALL` | **50,801** | 50,801 | **`0.0000%` OPT** | 3.7 / 10s |
| `rl1304` | 1,304 | TSPLIB (`EUC_2D`) | `SMALL` | **252,948** | 252,948 | **`0.0000%` OPT** | 1.6 / 10s |
| `rl1323` | 1,323 | TSPLIB (`EUC_2D`) | `SMALL` | **270,199** | 270,199 | **`0.0000%` OPT** | 2.0 / 10s |
| `nrw1379` | 1,379 | TSPLIB (`EUC_2D`) | `SMALL` | **56,644** | 56,638 | `+0.0106%` (+6) | 5.5 / 10s |
| `fl1400` | 1,400 | TSPLIB (`EUC_2D`) | `SMALL` | **20,136** | 20,127 | `+0.0447%` (+9) | 8.9 / 10s |
| `u1432` | 1,432 | TSPLIB (`EUC_2D`) | `SMALL` | **153,048** | 152,970 | `+0.0510%` (+78) | 8.2 / 10s |
| `fl1577` | 1,577 | TSPLIB (`EUC_2D`) | `SMALL` | **22,249** | 22,249 | **`0.0000%` OPT** | 10.0 / 12s |
| `d1655` | 1,655 | TSPLIB (`EUC_2D`) | `SMALL` | **62,128** | 62,128 | **`0.0000%` OPT** | 5.4 / 10s |
| `vm1748` | 1,748 | TSPLIB (`EUC_2D`) | `SMALL` | **336,556** | 336,556 | **`0.0000%` OPT** | 4.0 / 10s |
| `u1817` | 1,817 | TSPLIB (`EUC_2D`) | `SMALL` | **57,201** | 57,201 | **`0.0000%` OPT** | 7.1 / 10s |
| `rl1889` | 1,889 | TSPLIB (`EUC_2D`) | `SMALL` | **316,536** | 316,536 | **`0.0000%` OPT** | 4.8 / 10s |
| `d2103` | 2,103 | TSPLIB (`EUC_2D`) | `SMALL` | **80,466** | 80,450 | `+0.0199%` (+16) | 5.6 / 12s |
| `u2152` | 2,152 | TSPLIB (`EUC_2D`) | `SMALL` | **64,258** | 64,253 | `+0.0078%` (+5) | 8.4 / 12s |
| `u2319` | 2,319 | TSPLIB (`EUC_2D`) | `SMALL` | **234,355** | 234,256 | `+0.0423%` (+99) | 13.1 / 12s |
| `pr2392` | 2,392 | TSPLIB (`EUC_2D`) | `SMALL` | **378,032** | 378,032 | **`0.0000%` OPT** | 7.8 / 12s |
| `pcb3038` | 3,038 | TSPLIB (`EUC_2D`) | `SMALL` | **137,701** | 137,694 | `+0.0051%` (+7) | 12.7 / 15s |
| `fl3795` | 3,795 | TSPLIB (`EUC_2D`) | `SMALL` | **28,792** | 28,772 | `+0.0695%` (+20) | 14.6 / 18s |
| `fnl4461` | 4,461 | TSPLIB (`EUC_2D`) | `SMALL` | **182,573** | 182,566 | `+0.0038%` (+7) | 9.3 / 18s |
| `rl5915` | 5,915 | TSPLIB (`EUC_2D`) | `SMALL` | **565,544** | 565,530 | `+0.0025%` (+14) | 18.4 / 22s |
| `rl5934` | 5,934 | TSPLIB (`EUC_2D`) | `SMALL` | **556,045** | 556,045 | **`0.0000%` OPT** | 16.4 / 22s |
| `pla7397` | 7,397 | TSPLIB (`CEIL_2D`) | `SMALL` | **23,269,565** | 23,260,728 | `+0.0380%` (+8837) | 28.9 / 30s |
| `dga9698` | 9,698 | Bonn VLSI (`EUC_2D`) | `SMALL` | **27,729** | 27,724 | `+0.0180%` (+5) | 24.7 / 40s |
| `xmc10150` | 10,150 | Bonn VLSI (`EUC_2D`) | `LARGE` | **28,393** | 28,387 | `+0.0211%` (+6) | 88.7 / 90s |
| `rl11849` | 11,849 | TSPLIB (`EUC_2D`) | `LARGE` | **923,331** | 923,288 | `+0.0047%` (+43) | 99.6 / 100s |
| `usa13509` | 13,509 | TSPLIB (`EUC_2D`) | `LARGE` | **19,984,622** | 19,982,859 | `+0.0088%` (+1763) | 99.0 / 100s |
| `xvb13584` | 13,584 | Bonn VLSI (`EUC_2D`) | `LARGE` | **37,084** | 37,083 | `+0.0027%` (+1) | 99.3 / 100s |
| `brd14051` | 14,051 | TSPLIB (`EUC_2D`) | `LARGE` | **469,404** | 469,385 | `+0.0040%` (+19) | 99.2 / 100s |
| `d15112` | 15,112 | TSPLIB (`EUC_2D`) | `LARGE` | **1,573,129** | 1,573,084 | `+0.0029%` (+45) | 109.2 / 110s |
| `pjh17845` | 17,845 | Bonn VLSI (`EUC_2D`) | `LARGE` | **48,100** | 48,092 (BKS) | `+0.0166%` (+8) | 118.7 / 120s |
| `d18512` | 18,512 | TSPLIB (`EUC_2D`) | `LARGE` | **645,263** | 645,238 | `+0.0039%` (+25) | 119.2 / 120s |
| `sw24978` | 24,978 | National (`EUC_2D`) | `LARGE` | **855,672** | 855,597 | `+0.0088%` (+75) | 149.1 / 150s |
| `bm33708` | 33,708 | National (`EUC_2D`) | `LARGE` | **959,419** | 959,289 (BKS) | `+0.0136%` (+130) | 179.4 / 180s |
| `pla33810` | 33,810 | TSPLIB (`CEIL_2D`) | `LARGE` | **66,079,176** | 66,048,945 | `+0.0458%` (+30231) | 179.4 / 180s |
| `bby34656` | 34,656 | Bonn VLSI (`EUC_2D`) | `LARGE` | **99,182** | 99,159 (BKS) | `+0.0232%` (+23) | 173.6 / 180s |
| `fna52057` | 52,057 | Bonn VLSI (`EUC_2D`) | `LARGE` | **147,838** | 147,789 (BKS) | `+0.0332%` (+49) | 239.2 / 240s |
| `ch71009` | 71,009 | National (`EUC_2D`) | `LARGE` | **4,567,936** | 4,566,506 (BKS) | `+0.0313%` (+1430) | 299.3 / 300s |
| `pla85900` | 85,900 | TSPLIB (`CEIL_2D`) | `LARGE` | **142,459,623** | 142,382,641 | `+0.0541%` (+76982) | 359.0 / 360s |

---

## 5. Structural Anatomy of `mona-lisa100K` & Limitations

1. **Global Coupling & Why Exact 3-Tour MILP Dominates Pairwise Merging:** Comparing two tied `5,757,191` basins (Figure 3, left) revealed `2,182` differing edges (`4,211` cities) with **`82.1%` locked into a single globally coupled component** (shattering into 21+ subtours if flipped partially); our `-2` world-record tie jump (`5,757,193 → 5,757,191`, Figure 3, center) flipped `1,030` edges spanning `19,950 × 19,633` (`74.6%` coupled) via exact 3-tour HiGHS MILP. Figure 4 contrasts a single 179-edge coupled macro-component against a local 3-opt move at identical scale.
2. **A Geometric Lobe Contributing to the 107-Unit LP Gap:** Against Concorde's known LP lower bound of `5,757,084` (`107` units below `5,757,191`), relaxed 2-factor bridge hunting repeatedly isolated a `2,168`-city sparse-sky peninsula on Mona Lisa's middle-right border (`x ∈ [16533, 19979], y ∈ [6713, 10930]`) whose disconnected 2-factor achieves `5,757,190` (`-1`), while every observed Hamiltonian tour across our search pays `+1` across its perimeter. Combined with our exact restricted-subgraph optimality proofs over all $\alpha \le 0.10$ edges (`57,018` branch vertices via `tools/edge_set_ilp.py`) and over the top-`32,000` highest-`α` free vertices augmented with top-6 Held-Karp candidates (`HK_FREE=32,000 + ml.cand:6`, `30,454` branch vertices in `tourmerge_ilp.py`), `5,757,191` remains unbroken across substantial restricted subgraphs, though global optimality over $K_{100,000}$ remains open.
3. **Honest Limitations:**
   - **Metric Scope:** APEX-TSP currently supports symmetric 2D `EUC_2D` and `CEIL_2D` TSPLIB instances only (other metrics such as `GEO`, `ATT`, and `EXPLICIT` are rejected explicitly by `apex_tsp.py`).
   - **External Binary Comparisons & Multi-Seed Variance:** Controlled ablations compare against our internal `tsp7` and `geaxm2 (SMART=2)` baselines rather than official Helsgaun LKH-3 or Nagata GA-EAX binaries; the 42-instance suite ran a single seed (`--seed 101`) per instance, and scheduling heuristics (`n/420`, `n/7500`) are calibrated to our 3.7 GHz Intel i5-9600K test machine.
   - **Rectilinear VLSI Degeneracy:** On `pla85900` (`CEIL_2D`), our blind one-shot `POP=300` (`+0.00506%`) sits slightly behind Nagata & Kobayashi's specialized 2013 `EAX-Block2` average (`~0.001%–0.003%`), largely because rectilinear VLSI degeneracy (`var = 75,520`) limits un-frozen exact MILP merging.

![Figure 3: Global structural topology of tied Mona Lisa 100K world-record basins (5,757,191). Left: Two distinct 5,757,191 tours differing by 2,182 edges (82.1% locked in a single coupled component). Center: The -2 world-record tie jump (5,757,193 -> 5,757,191) via exact 3-tour HiGHS MILP spanning 1,030 edges. Right: 46-basin degeneracy-river map across 7,169 varying edges.](figures/mona_lisa_record_topology.png)

![Figure 4: 10x microscope zoom of a single 179-edge / 352-city coupled macro-component compared at identical pixel scale against a local 3-opt move (inset), illustrating why local k-opt moves cannot cross global macro-barriers without EAX and exact multi-tour MILP recombination.](figures/mona_lisa_macro_vs_3opt_zoom.png)

---

## 6. Reproducibility & Open-Source Repository

All C++17/OpenMP engines (`geaxm2.cpp`, `tsp7.cpp`, `hk.cpp`, `alpha.cpp`, `tunnel.cpp`), Python orchestrators (`apex_tsp.py`, `tourmerge_ilp.py`, `tools/edge_set_ilp.py` with Chvátal-Gomory blossom separation and step-by-step proof instructions in `tools/README.md`), raw ablation and 42-instance suite JSON outputs (`small_results.json`, `part1_results.json`, `part2_results.json`, `smart7_ablation.json`, `suite_results_v1.0.json`, `suite_results_v1.1.json`, `suite_results_v1.2.json`, `vlsi_results_v1.2.json`), verified frontier tours (`mona_lisa_best_5757191.tour`, `pla85900_best_oneshot_142389843.tour`), and exact verification scripts (`verify_any.py`) are openly available under the MIT License at **[https://github.com/anjanasrini/apex-tsp](https://github.com/anjanasrini/apex-tsp)** and run on Linux or macOS (`g++` with OpenMP + Python 3.10+ with NumPy & SciPy 1.11+):

```bash
# 1. Clone and compile all C++17/OpenMP engines (set CXX=g++-16 on macOS if using Homebrew GCC)
git clone https://github.com/anjanasrini/apex-tsp.git && cd apex-tsp
./build.sh

# 2. Solve any EUC_2D or CEIL_2D TSPLIB instance automatically (1K to 500K+ cities)
python3 apex_tsp.py <instance.tsp> <out.tour> <seconds> --threads 6 [--subint] [--polish]

# 3. Independently verify permutation validity and exact TSPLIB integer length
python3 verify_any.py <instance.tsp> <out.tour>
```

---

## 7. Authorship, AI Collaboration & Independent Verification Statement

- **Authorship & Roles:** **Anjana Srinivas** conceived the research goals, directed experimental strategy, designed benchmark and ablation requirements, guided algorithmic pivots, and reviewed and approved the final manuscript and software release. **Gemini Neon** collaborated as an AI research and software engineering co-author on algorithm design, C++/Python implementation, controlled experimentation, analysis, and manuscript drafting.
- **Empirical Integrity & Verification:** Every quantitative result, wall-clock measurement, optimality gap, and restricted-subgraph HiGHS proof bound in this manuscript was produced by executing the released source code on the reported hardware—zero figures, tables, or citations were synthetic or estimated. Every reported tour was verified by an independent exact TSPLIB checker (`verify_any.py`) sharing no code with the C++ solvers, and all archived ablation and 42-instance suite JSON logs listed in Section 6 are included in the public release for independent audit.

---

### References

- Applegate, D., Cook, W., & Rohe, A. (2003). Chained Lin-Kernighan for large traveling salesman problems. *INFORMS Journal on Computing*, 15(1), 82–92.
- Applegate, D. L., Bixby, R. E., Chvátal, V., & Cook, W. J. (2006). *The Traveling Salesman Problem: A Computational Study*. Princeton University Press.
- Applegate, D. L., Bixby, R. E., Chvátal, V., Cook, W., Espinoza, D. G., Goycoolea, M., & Helsgaun, K. (2009). Certification of an optimal TSP tour through 85,900 cities. *Operations Research Letters*, 37(1), 11–15.
- Cook, W. (2009–2026). *TSP Test Data: National, Bonn VLSI (Rohe), and Mona Lisa TSP Collections*. University of Waterloo (`https://www.math.uwaterloo.ca/tsp/`).
- Cook, W., & Seymour, P. (2003). Tour merging via branch-decomposition. *INFORMS Journal on Computing*, 15(3), 233–248.
- Held, M., & Karp, R. M. (1970). The traveling-salesman problem and minimum spanning trees. *Operations Research*, 18(6), 1138–1162.
- Helsgaun, K. (2000). An effective implementation of the Lin-Kernighan traveling salesman heuristic. *European Journal of Operational Research*, 126(1), 106–130.
- Helsgaun, K. (2009). General $k$-opt submoves for the Lin-Kernighan TSP heuristic. *Mathematical Programming Computation*, 1(2–3), 119–163.
- Helsgaun, K. (2017). An extension of the Lin-Kernighan-Helsgaun TSP solver for constrained traveling salesman and vehicle routing problems. Technical Report, Roskilde University.
- Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10(1), 119–142.
- Lin, S., & Kernighan, B. W. (1973). An effective heuristic algorithm for the traveling-salesman problem. *Operations Research*, 21(2), 498–516.
- Nagata, Y., & Kobayashi, S. (1997). Edge assembly crossover: A high-power genetic algorithm for the traveling salesman problem. In *Proceedings of the 7th International Conference on Genetic Algorithms (ICGA)*, pp. 450–457.
- Nagata, Y., & Kobayashi, S. (2013). A powerful genetic algorithm using edge assembly crossover for the traveling salesman problem. *INFORMS Journal on Computing*, 25(2), 346–363.
- Reinelt, G. (1991). TSPLIB—A Traveling Salesman Problem Library. *ORSA Journal on Computing*, 3(4), 376–384.
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272.
