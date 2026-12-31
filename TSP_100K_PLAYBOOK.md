# Large-Scale Euclidean & VLSI TSP (1K–100K+ Cities) Operational Playbook

Distilled from solving **Mona Lisa 100K (`mona-lisa100K.tsp`)**, **Bell Labs `pla85900`**, and the **42-instance cross-domain cold-start suite** (`0.0140%` mean gap, `0/42` severe `>10%` overruns) on a single 6-core Intel i5-9600K desktop:
- **Pure from-scratch single run (`mona-lisa100K`):** **`5,757,198`** (`+7` / **`+0.00012%`** above world record) at **`POP=900`** (`~11.4h` EAX), scaling smoothly from `POP=600` (`5,757,201` raw / `5,757,198` polished in `~4.7h`).
- **Multi-basin exact recombination (`mona-lisa100K`):** **`5,757,191`** — **tied Yuichi Nagata's 2009 world record** across 46+ verified basins, with exact restricted-subgraph optimality proved over `57,018` branch vertices / `91,647` edges (`alpha <= 0.10`) in `574.6s` via Blossom-strengthened HiGHS (`tools/edge_set_ilp.py`).

> **Engine Scope Note:** `tsp7.cpp` is our clean-room internal sequential 5/6-opt Lin-Kernighan engine with non-sequential patching (not Helsgaun's official LKH-3 binary).

---

## 1. The Fast-Path Winning Recipe (For Any New `N > 10,000` 2D TSP)

*(For `N <= 10,000`, skip Stages 0 and 1 completely and run `apex_tsp.py` directly—C++ `2-opt + Or-opt` + `SMART=7` + exact multi-tour MILP beats `tsp7`-seeded EAX by `3.9×–62×` under short clocks.)*

### Stage 0 — Build Held-Karp `α`-Nearness Candidate Graph (`KQ=2`)
- Compute Held-Karp Lagrangean dual potentials (`π_i`) with `KQ=2` quadrant neighbors (`hk.cpp`, `UB=0`, `NODENSE=1`) and extract top-8 `α`-nearness candidates per city (`alpha.cpp`).
- **Why it matters:** On `mona-lisa100K`, `α`-top-6 covers **`99,998 / 100,000` (`99.998%`)** and `α`-top-8 covers **`100,000 / 100,000` (`100.000%`)** of world-record edges. Adding `KQ=2` quadrant neighbors bridges empty VLSI routing channels where pure Euclidean kNN misses cross-channel edges.

### Stage 1 — Diverse Epoch-0-Aware Full-N Internal LK (`tsp7`) Initialization
- **Never initialize large (`N >= 50K`) EAX populations from bare 2-opt** (`geaxm2` disables `O(n)` Or-opt for `N > 50K`, leaving bare 2-opt tours `+378,000` above opt).
- Generate diverse initial tours mixing **rotated Hilbert curves (`1/3`)** and **rotated serpentine strips (`2/3`)**, then refine each with unpartitioned full-N `tsp7` (`KOPT=5 KOPTFIX=1 KCHAIN=4 KPATCH=1 KPATCHMAX=3 TAU0=0`, `SLACK = max(1, round(0.015 * avg_e))`), ensuring `lkh_pt >= max(2.0, N / 7500)` so every tour completes Epoch 0.

### Stage 2 — True `MULTI=1` Nagata EAX (`geaxm2`) with Scale-Invariant `SMART=7`
- Derive tolerances automatically from Stage-1 `avg_e` with small-scale integer floors (essential on fine VLSI grids with `avg_e ~ 2.8`):
  - `DESLACK = max(8, round(0.80 * avg_e))`
  - `REPAIR_POL = max(4, round(0.35 * avg_e))`
  - `SLACK_LK = max(1, round(0.015 * avg_e))`
  - `SWITCH = 8e-6` (dimensionless)
- Use **`SMART=7`** (fast Phase 2A `SMART=2` auto-promoting to deep Phase 2B `SMART=6 + REPAIR_POL` at `stall >= 20` or `72%` clock) with `MULTI=1 MULTI2=1 ALLOW_TIE=1` and `POPDUMP` enabled.

### Stage 3 — Degeneracy-Aware Exact HiGHS MILP (`tourmerge_ilp.py` & `tools/edge_set_ilp.py`)
- Inspect union `branch_M` before solving:
  - `branch_M <= 14,000`: Solve zero-freeze exact sparse DFJ MILP (`tourmerge_ilp.py`). Every endgame breakthrough on Mona Lisa (`201→200→199`, `196→195`, and the `-2` tie `193→191`) came from exact 3-tour HiGHS MILP!
  - `branch_M > 14,000` (rectilinear VLSI grids): Engage `FREEZE_MAJ` so HiGHS stays in its fast solve regime.
- Keep **pure sparse DFJ cuts** (`tourmerge_ilp.py`) for tour-union MIPs; activate **Chvátal-Gomory 2-matching blossom cuts** (`tools/edge_set_ilp.py`, see `tools/README.md`) for large restricted `α`-threshold optimality proofs.

### Stage 4 — Orthogonal Endgame Escalation (`EUC_2D`)
1. **Iso-Length Plateau Teleportation (`STAGE2=1 ALLOW_TIE=1` + fixed `varE`):** Walks thousands of varying edges along iso-length plateaus.
2. **`SUBINT=±10` Lexicographic Tie-Breaking Funnels (`EUC_2D`, bbox `< 2.0e6`):** Converts flat `Δd_int = 0` plateaus into directed downhill funnels (`42×` wider continuous-Euclidean exploration at zero integer loss).
3. **Deep Full-N 6-opt `tsp7` (`KOPT=6 KCHAIN=5 KPATCHMAX=4`) & Bounded `./tunnel`:** Orthogonal sequential moves on distinct plateau basins.

---

## 2. Hard-Won Pitfalls & Anti-Patterns
- **Using `tsp7` seeding on `N <= 10K` under short clocks:** Loses `3.9×–62×` to C++ `2-opt+Or-opt` EAX.
- **Omitting integer floors on `DESLACK`/`REPAIR_POL`:** Rounds `REPAIR_POL` to `0` on fine integer VLSI grids (`avg_e ~ 2.8`).
- **Forgetting `NOOROPT=1` on `M=48K–50K` spatial windows:** `geaxm2` auto-enables `O(n)` Or-opt for `N <= 50,000`, wasting `215s` on init (`NOOROPT=1` drops init to `7s` — `30×` faster).
- **Dense Blossom cuts inside tour-union MIPs:** Slows HiGHS `~200×` on 6–12 tour unions; keep pure sparse DFJ for tour unions and reserve Blossom cuts for restricted `α`-threshold proofs (`tools/edge_set_ilp.py`).
- **Function-scope `static thread_local std::vector` inside OpenMP loops on macOS `g++`:** Causes rare heap corruption; always use plain stack-local vectors.
- **Padding elite Stage-2 populations with extra `POP > #SEEDS`:** Accidental bare 2-opt tours blow `varE` to `~250K` and slow Stage 2 by `10×`.

---

## 3. Reusable Codebase Artifacts
- `apex_tsp.py` — Unified regime-adaptive CLI (`v1.2`)
- `geaxm2.cpp`, `tsp7.cpp`, `hk.cpp`, `alpha.cpp`, `tunnel.cpp`, `hk_xray.cpp` — Core C++17/OpenMP engines
- `tourmerge_ilp.py`, `fast_polish_any.py`, `verify_any.py`, `hk_regopt.py` — Exact MILP, polisher, and independent exact verifier
- `tools/` — `edge_set_ilp.py`, `alpha_edges.cpp`, `mincut_sep.cpp`, `README.md`
