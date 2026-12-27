# Large-Scale Euclidean TSP (50K–200K+ Cities) World-Record Playbook

Distilled from solving **Mona Lisa 100K (`mona-lisa100K.tsp`)** on a 6-core Intel i5-9600K desktop:
- **Pure from-scratch single run:** **`5,757,201`** (`+10` / **`0.00017%`** above world record) in **~4.1 hours** (`POP=600`).
- **Combined exact recombination:** **`5,757,191`** — **tied Yuichi Nagata's March 2009 world record** (unbeaten for 17 years).

---

## 1. The Fast-Path Winning Recipe (Day-1 Blueprint for Any New 100K+ TSP)

Skip days of bare 2-opt experiments and go straight to this 4-stage pipeline:

### Stage 0 — Build Held-Karp `α`-Nearness Candidate Graph (`runs/ml.cand`)
- Compute Held-Karp Lagrangean dual potentials (`π_i`) and extract top-8 `α`-nearness candidates per city (0-based, `runs/ml.cand`).
- **Why it is non-negotiable:** On Mona Lisa 100K, `ml.cand:8` covers **`100,000 / 100,000`** (`100.000%`) of optimal edges and `ml.cand:6` covers **`99,998 / 100,000`** (`99.998%`). Euclidean kNN alone misses critical sparse-region edges and degrades both EAX repair and exact MILP.

### Stage 1 — Diverse Deep LKH-3 Initialization (`~15–20 min` on 6 cores)
- **Never initialize large (`N >= 50K`) EAX populations from bare 2-opt** (`geaxm2` disables O(n) Or-opt for `N > 50K`, leaving bare 2-opt tours `+378,000` above opt and starving Stage 1).
- Generate `300–600` independent tours in parallel across CPU cores by mixing **rotated Hilbert curves** and **rotated serpentine strips (SFC)**, then running `12–18s` each of **unpartitioned full-N LKH-3 (`tsp7`)** with its hidden 5-opt + non-sequential patching flags enabled:
  ```bash
  CAND=runs/ml.cand THREADS=1 PARTS=1 KOPT=5 KOPTFIX=1 KCHAIN=4 KPATCH=1 KPATCHMAX=3 SLACK=2 EPSECS=17 \
    ./tsp7 inst.tsp 18 $SEED out.tour init_sfc.tour
  ```
- **Result:** Population starts only `~12,000–16,000` above opt (`avg ~5,773,000`) with `~23,500` differing edges between any pair — **25× closer to optimal than bare 2-opt** at ~15 min total wall-clock cost.

### Stage 2 — True `MULTI=1` Nagata EAX (`geaxm2`) with `SMART=6` + `REPAIR_POL=20` + `CAND`
- Run `geaxm2` (`POP=300..600`) with:
  ```bash
  OMP_NUM_THREADS=6 SMART=6 REPAIR_POL=20 ALLOW_TIE=1 CAND=runs/ml.cand \
    MULTI=1 MULTI2=1 KIDS2=35 MSCAN=25 MSCAN2=0 SWITCH=0.000008 STALL1=25 STALL=200 REFRESH=0 \
    POOLK=24 TABUIT=14 DESLACK=45 ABORTMARGIN=80 KNM=16 KN=30 \
    CKPT=run.ck POPDUMP=pop_ POPDUMPN=30 \
    ./geaxm2 inst.tsp 21600 $SEED out.tour $POP 30 "${INIT_TOURS[@]}"
  ```
- **What made `geaxm2` scale monotonically (`253 → 230 → 215 → 203 → 201`):**
  1. **`CAND=runs/ml.cand`:** Prepends top-8 Held-Karp α-nearness neighbors ahead of Euclidean kNN in `nbr[]`.
  2. **True `MULTI=1` (NOT `MULTI=4`):** Preserves Nagata's exact `E_dis = (-ΔL)/(-ΔH)` entropy-preserving descent.
  3. **`SMART=6` Stage-2 E-sets:** Combines iterative smallest-subtour absorption (`EAX-Block2` with sideways-chain steps), **1D tour-order circular interval blocks** (only 2 arc cuts on parent `A`, even across full-canvas swaps), 2D spatial-ball/half-plane blocks (up to 250 AB-cycles), distant subtour-bridging tabu search, and complement-flip E-sets.
  4. **`REPAIR_POL=20`:** Stage-2-only local 2-opt + exact Or-opt-1 3-opt polish strictly on repair junctions for near-misses (`lastNs ∈ [2..16]`, `ΔL ∈ [-5..20]`) — <5% runtime overhead, rescues near-miss macro-swaps.
  5. **Fixed `lastAvg` & `varE` convergence:** Only resets `lastAvg` when `stall` resets (prevents premature Stage-1 cutoff), and tracks true varying edges `varE` so `ALLOW_TIE=1` walks iso-length plateaus instead of terminating when `avg - best < 0.5`.

### Stage 3 — Multi-Basin Exact HiGHS MILP Recombination (`tourmerge_ilp.py`)
- **The highest-ROI move on 100K TSP:** Run `2–4` completely independent Stage-2 populations (extracting primary + secondary distinct basins from `POPDUMP`), polish each via `fast_polish_any.py`, then collide **triples (`best + indep_A + indep_B`)** and **4-tuples** using exact HiGHS subtour-elimination MILP (`tourmerge_ilp.py`).
  - **Every major endgame breakthrough** (`201→200→199`, `196→195`, and the **`-2` world-record tie `193→191`** across `1,030` edges / `19,950 × 19,633`) came from exact 3-tour HiGHS ILP!
- **Global Reduced-Cost / α-Nearness Exact Verification (`tourmerge_ilp.py`):**
  - `HK_FREE=32000 + CAND_FILE=runs/ml.cand:6`: Solves exact optimality over **30,454 vertices / 74,788 edges** (~1/3 of the 100K graph!) in `~112s`.
  - `FREEZE_MAJ=K + HK_UNFREEZE=runs/hk_edges.txt:ALPHA:1 + CAND_FILE=runs/ml.cand:5`: Combines multi-donor disputed corridors with all high-α Held-Karp defects simultaneously.

### Stage 4 — Orthogonal Endgame Escalation (When Standard EAX + ILP Saturate)
1. **Iso-Length Plateau Teleportation (`STAGE2=1 ALLOW_TIE=1` + fixed `varE`):** Walks thousands of edges along the best-length plateau (`7,169` varying edges at `5,757,191`) to discover new basins from which `./tunnel` or 6-opt LKH-3 can punch `-1` (produced `195→194` and `194→193`).
2. **Sparse HK-Penalized & Anti-Tour Escape (`PEN_EDGES` / `PEN_TOUR`):** Forces EAX to route around high-α defects (`PEN_EDGES=top-150 PENALTY=6`, excising `141/150` worst HK edges) or `α=0` near-tie corridors (`PEN_TOUR=best PENALTY=1`, shifting `26,566` edges), then unweight-polishes and merges via exact ILP.
3. **Deep Full-N LKH-3 (`KOPT=6 KOPTFIX=1 KCHAIN=5 KPATCH=1 KPATCHMAX=4 SLACK=3 LKB0..3=8/5/4/3 LKD=60`):** Orthogonal sequential 6-opt + 4-way non-sequential patching on distinct plateau basins.
4. **First-Principles Multi-Continent 2-Factor Mining & Zero-Freeze Bridge Hunting:** Mines sub-record `2..12`-continent 2-factors (`obj < best`), applies all `0`-cost merges, then unfreezes all `N` cities along the stubborn peninsula perimeter to hunt exact `ml.cand:6/8` bridges.

---

## 2. Hard-Won Pitfalls & Anti-Patterns (Never Waste Compute Repeating These)
- **Forgetting `NOOROPT=1` on `M=48K–50K` windows:** `geaxm2` auto-enables O(n) Or-opt for `N <= 50,000`, wasting `215s` on init alone (`NOOROPT=1` drops init to `7s` — **30× faster**).
- **Dense contiguous `PATCH` or `3-tour + CAND8` MILPs:** Dense `CAND8` on `>10K` branch vertices times out in HiGHS; use **`ml.cand:5` or `ml.cand:6`** (`99.998%` coverage, **3–5× faster** solves!) and keep pure-union ILPs to 2-, 3-, or 4-tour sets or `FREEZE_MAJ`.
- **Function-scope `static thread_local vector` inside OpenMP loops on macOS `g++-16`:** Causes rare heap corruption (`malloc` abort) after hundreds of generations — always use plain stack vectors inside parallel regions.
- **`TAU0 > 0` threshold accepting in `tsp7`:** Drifts `+700..+2,300` without enough quench budget; keep `TAU0=0` with `KOPT=5/6 + KPATCH + SLACK=2..3`.
- **Under-budgeting `M=48K–50K` super-windows (`FRESHT < 600`):** Cuts Stage 2 off after ~15 gens (`+220` delta); use `FRESHK=1 FRESHT=650 secs=1250` so Stage 2 actually finishes (`+10..+30`).
- **Padding elite Stage-2 populations with extra `POP > #SEEDS`:** Accidental bare 2-opt `6.1M` tours blow `varE` to `248,000` and slow Stage 2 by `10×` — always set `POP = ${#SEEDS[@]}`.

---

## 3. Reusable Codebase Artifacts Included in This Repository
- `geaxm2.cpp` → `./geaxm2` (upgraded `SMART=6/7`, `REPAIR_POL=20`, `SUBINT`, `CAND`, `PEN_EDGES`/`PEN_TOUR`, fixed `lastAvg`/`varE`)
- `tourmerge_ilp.py` (exact HiGHS subtour-elimination MILP with `CAND_FILE`, `HK_FREE`, `FREEZE_MAJ`, `HK_UNFREEZE`, `PATCH`)
- `tsp7.cpp` → `./tsp7` (full-N LKH-3 with `KOPT=5/6`, `KCHAIN`, `KPATCHMAX`, `SLACK`, `CAND`)
- `hk_regopt.py`, `fast_polish_any.py`, `verify_any.py`, `verify.py`
