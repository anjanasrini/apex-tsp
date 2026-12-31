# APEX-TSP Empirical Benchmarks & Command Reference (1K to 100K Cities)

Hardware baseline: 6-core Intel Core i5-9600K @ 3.70 GHz, 40 GB RAM, macOS
x86_64 (`g++-16 -O3 -std=c++17 -march=native -fopenmp`, `python3` + SciPy
1.11.1 HiGHS `scipy.optimize.milp`).

> **Baseline Scope Note:** Controlled ablations compare APEX-TSP components
> against our clean-room internal engines—standalone 6-core `tsp7` (sequential
> 5/6-opt LK with patching) and `geaxm2 (SMART=2)`—rather than official
> Helsgaun LKH-3 or Nagata GA-EAX binaries.

---

## 1. Unified Product CLI (`apex_tsp.py` v1.2)
Reference codebase (`https://github.com/anjanasrini/apex-tsp`):
- **Unified CLI:** `apex_tsp.py` (validates `EUC_2D`/`CEIL_2D`, auto-selects `SMALL_FAST_PATH` `N <= 10K` vs `LARGE_FRONTIER_PATH` `N > 10K`, Epoch-0-aware `tsp7` sizing, `last_dt` small refill, `SMART=7` gate, degeneracy-aware HiGHS MILP, exact built-in verifier).
- **Core C++/Python engines:** `geaxm2.cpp` (`SMART=1..7`, `REPAIR_POL`, `SUBINT`, `CAND`, `PEN_EDGES`/`PEN_TOUR`), `tsp7.cpp` (internal 5/6-opt LK with patching), `hk.cpp`, `alpha.cpp`, `tunnel.cpp`, `tourmerge_ilp.py`, `fast_polish_any.py`, `verify_any.py`, `tools/edge_set_ilp.py`.

```bash
# Automatic small/medium or large-scale solve (any symmetric EUC_2D or CEIL_2D .tsp)
python3 apex_tsp.py instance.tsp best.tour 120 --threads 6 --seed 101 [--subint] [--polish]
```

### 42-Instance Cross-Domain Cold-Start Suite (`apex_tsp.py` v1.2, Single Seed `101`, Zero Tuning)
| Benchmark Cohort | Count | Exact Opt | Mean Gap | Median Gap | Max Gap | Total Time | `> 10%` Overruns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL 42 COLD-START BENCHMARKS (v1.2)** | **42** | **15** | **`0.0140%`** | **`0.0044%`** | **`0.0695%`** | **`44.2 min`** | **`0 / 42`**\* |
| All 33 symmetric 2D TSPLIB (`N >= 1,000`, excl. `EXPLICIT` `si1032`) | 33 | 15 | `0.0127%` | `0.0029%` | `0.0695%` | `21.3 min` | `0 / 33`\* |
| UWaterloo National TSPs (`25K–71K`) | 3 | 0 | `0.0179%` | `0.0136%` | `0.0313%` | `10.5 min` | `0 / 3` |
| **Bonn VLSI Microchip TSPs (`9.7K–52.1K`)** | **6** | **0** | **`0.0191%`** | **`0.0196%`** | **`0.0332%`** | **`12.4 min`** | **`0 / 6`** |

*\*1 minor `+9.4%` overrun on `u2319` (`13.13s` vs `12s` budget); all other 41/42 finished below budget. Reference lengths: 37/42 proven OPT, 5/42 open BKS.*

---

## 2. Controlled Equal-Wall-Clock Ablation Suite (1K to 100K Cities)

### A. Small/Medium Cold-Start Regime (`N = 1K–6K`, 5 paired seeds, all overhead paid inside `T`)

| Benchmark (`N`, Opt, `T`) | `tsp7_6x` Cold | `Vanilla_S2` | `Vanilla_S6` | `tsp7_EAX_S2` | `S6` Opt Hits | 5-Tour HiGHS ILP (`S6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pr1002` (`1,002`, `259,045`, `3s`) | `+0.1136%` | **`+0.0026%`** (`0.8s`) | `+0.0263%` (`0.8s`) | `+0.1624%` | `1/5` (`S2`: `3/5`) | **`0.0000%` OPT** |
| `pcb3038` (`3,038`, `137,694`, `8s`) | `+0.1254%` | `+0.0046%` (`4.6s`) | **`+0.0020%`** (`4.6s`) | `+0.0231%` | **`3/5`** (`S2`: `1/5`) | **`0.0000%` OPT** |
| `fnl4461` (`4,461`, `182,566`, `12s`) | `+0.0891%` | `+0.0032%` (`8.3s`) | **`+0.0023%`** (`9.5s`) | `+0.0903%` | **`2/5`** (`S2`: `0/5`) | **`0.0000%` OPT** |
| `rl5934` (`5,934`, `556,045`, `18s`) | `+0.5491%` | **`+0.0099%`** (`4.4s`) | `+0.0213%` (`5.2s`, beat S2 3/5) | `+0.0383%` | **`1/5`** (`S2`: `0/5`) | **`0.0000%` OPT** |

### B. Large-Scale Equal-Wall-Clock Regime (`N = 18.5K–33.8K`, 3 paired seeds, `tsp7` time subtracted!)

| Method | `d18512` (`90s`, `EUC_2D`) Mean | `d18512` 3-Tour ILP | `pla33810` (`150s`, `CEIL_2D`) Mean | `pla33810` Best-of-3 / ILP\* |
| :--- | :---: | :---: | :---: | :---: |
| `Pure_tsp7_6x` | `+0.1025%` | `+0.0941%` | `+0.4506%` | `+0.3926%` |
| `A: 2-opt+Or-opt + SMART=2` | `+0.0254%` | `+0.0127%` | `+0.0676%` | `+0.0595%` |
| `B: 2-opt + HK CAND + SMART=2` | `+0.0269%` | `+0.0112%` | `+0.0678%` | `+0.0589%` |
| `C: tsp7 + HK CAND + SMART=2` | **`+0.0107%`** | **`+0.0051%`** (`+33`) | `+0.0430%` | `+0.0331%` |
| `D: tsp7 + HK CAND + SMART=6 + RPOL` | `+0.0167%` | `+0.0062%` (`+40`) | **`+0.0353%`** | **`+0.0222%`** |

*\*Un-frozen 3-tour HiGHS ILP produced `0` gain over Best-of-3 on `pla33810` due to rectilinear parallel-rail degeneracy (`FREEZE_MAJ` guard).*

### C. Paired Stage-2 Forks (`SMART=2/6/7`, `POP=240`, `2 × 300s`) & Frontier Benchmarks
- **`pla85900` (Bell Labs VLSI, `85,900`, `CEIL_2D`, Concorde opt `142,382,641`):**
  - Blind one-shot (`POP=300`, `~10.6h`): **`142,389,843`** (**`+0.00506%`**).
  - Paired Stage-2 fork (`300s`): **`SMART=7`** matched `SMART=6 + RPOL` on `2/2` seeds (`142,398,396`, `avg == best`), beating `SMART=2` (`142,398,402`, `avg +5,216`).
- **`mona-lisa100K` (`100,000`, `EUC_2D`, Nagata 2009 world record `5,757,191`):**
  - Paired Stage-2 fork (`300s`): **`SMART=7`** reached `5,757,646 / 639` (`2.5×` deeper than `SMART=6 + RPOL`'s `5,757,880`, recovering `76%` of `SMART=2`'s lead / `84%` of `SMART=2`'s total gain).
  - Pure from-scratch scaling: `POP=300` (`5,757,215`) → `POP=540` (`5,757,203`) → `POP=600` (`5,757,201` raw / `5,757,198` pol) → **`POP=900` (`5,757,198` raw, `+0.00012%`, `~11.4h` EAX)**.
  - Multi-basin exact 3-tour HiGHS MILP: **tied world record `5,757,191`** across **46+ verified distinct basins** (`7,169` varying edges).
  - Controlled `SUBINT` ablation (`120s`, 56-tour pool): `POS10` vs `NEG10` reached **`2,771` differing edges** across **`324.55` continuous Euclidean units** (`42×` wider than `SUBINT=0`) at exact `5,757,191`.
  - Exact restricted-subgraph verification (`tools/edge_set_ilp.py`): proved exact optimality of `5,757,191` over **`57,018` branch vertices / `91,647` edges** (`α <= 0.10` edge set union incumbent tour) in `574.6s` (global optimality over $K_{100,000}$ remains open against Concorde's `5,757,084` LP LB).
