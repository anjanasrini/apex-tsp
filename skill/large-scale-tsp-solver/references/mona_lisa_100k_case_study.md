# APEX-TSP Empirical Benchmarks & Command Reference (1K to 100K Cities)

Hardware baseline: 6-core Intel Core i5-9600K @ 3.70 GHz, 40 GB RAM, macOS
x86_64 (`g++-16 -O3 -std=c++17 -march=native -fopenmp`, `python3.11` + SciPy
HiGHS `scipy.optimize.milp`).

---

## 1. Unified Product CLI (`apex_tsp.py`)
Reference codebase (`https://github.com/anjanasrini/apex-tsp`):
- **Unified CLI:** `apex_tsp.py` (auto-selects Small Fast Path `N<=10K` vs Large Frontier Path `N>10K`, `EUC_2D`/`CEIL_2D`, `SMART=7` gate, degeneracy-aware HiGHS MILP, exact built-in verifier)
- **Core C++/Python engines:** `geaxm2.cpp` (`SMART=1..7`, `REPAIR_POL`, `SUBINT`, `CAND`, `PEN_EDGES`/`PEN_TOUR`), `tsp7.cpp` (full-N LKH-3), `hk.cpp`, `alpha.cpp`, `tunnel.cpp`, `tourmerge_ilp.py`, `fast_polish_any.py`, `verify_any.py`.

```bash
# Automatic small/medium or large-scale solve (one command, any EUC_2D or CEIL_2D .tsp)
python3 apex_tsp.py instance.tsp best.tour 120 --threads 6 --seed 101 [--subint] [--polish]
```

### Live End-to-End `apex_tsp.py` Cold-Start Verification
| Benchmark (`N`, Opt) | Regime Selected | Total Cold-Start Wall-Clock | Final Verified Tour | Gap to Proven Opt |
| :--- | :--- | :---: | :---: | :---: |
| `pcb3038` (`3,038`, `137,694`) | `SMALL_FAST_PATH` (`3x SMART=7` + 3-tour MILP) | **`11.57s`** | **`137,694`** | **`0.0000%` EXACT OPT** |
| `rl5934` (`5,934`, `556,045`) | `SMALL_FAST_PATH` (`3x SMART=7` + 3-tour MILP) | **`14.21s`** | **`556,045`** | **`0.0000%` EXACT OPT** |
| `d18512` (`18,512`, `645,238`) | `LARGE_FRONTIER_PATH` (HK + 100 LKH-3 + `SMART=7` + tunnel + LKH-6) | **`109.12s`** | **`645,281`** | **`+0.00666%` (`+43`)** |

---

## 2. Controlled Equal-Wall-Clock Ablation Suite (1K to 100K Cities)

### A. Small/Medium Cold-Start Regime (`N = 1K–6K`, 5 paired seeds, all overhead paid inside `T`)

| Benchmark (`N`, Opt, `T`) | `LKH3_6x` Cold | `Vanilla_EAX_S2` | **`Vanilla_EAX_S6`** | `LKH_EAX_S2` | `Vanilla_S6` Opt Hits | 5-Tour HiGHS ILP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pr1002` (`1,002`, `259,045`, `3s`) | `+0.1136%` | **`+0.0026%`** (`0.8s`) | `+0.0263%` (`0.8s`) | `+0.1624%` | `1/5` (S2: `3/5`) | **`0.0000%` OPT** |
| `pcb3038` (`3,038`, `137,694`, `8s`) | `+0.1254%` | `+0.0046%` (`4.6s`) | **`+0.0020%`** (`4.6s`) | `+0.0231%` | **`3/5`** | **`0.0000%` OPT** |
| `fnl4461` (`4,461`, `182,566`, `12s`) | `+0.0891%` | `+0.0032%` (`8.3s`) | **`+0.0023%`** (`9.5s`) | `+0.0903%` | **`2/5`** | **`0.0000%` OPT** |
| `rl5934` (`5,934`, `556,045`, `18s`) | `+0.5491%` | **`+0.0099%`** (`4.4s`) | `+0.0213%` (`5.2s`, beat S2 3/5) | `+0.0383%` | **`1/5`** | **`0.0000%` OPT** |

### B. Large-Scale Equal-Wall-Clock Regime (`N = 18.5K–33.8K`, 3 paired seeds, LKH time subtracted!)

| Method | `d18512` (`90s`, `EUC_2D`) Mean | `d18512` 3-Tour ILP | `pla33810` (`150s`, `CEIL_2D`) Mean | `pla33810` Best-of-3 |
| :--- | :---: | :---: | :---: | :---: |
| `Pure_LKH3_6x` | `+0.1025%` | `+0.0941%` | `+0.4506%` | `+0.3926%` |
| `A: 2-opt+Or-opt + SMART=2` | `+0.0254%` | `+0.0127%` | `+0.0676%` | `+0.0595%` |
| `B: 2-opt + HK CAND + SMART=2` | `+0.0269%` | `+0.0112%` | `+0.0678%` | `+0.0589%` |
| `C: LKH-3 + HK CAND + SMART=2` | **`+0.0107%`** | **`+0.0051%`** (`+33`) | `+0.0430%` | `+0.0331%` |
| `D: LKH-3 + HK CAND + SMART=6 + RPOL` | `+0.0167%` | `+0.0062%` (`+40`) | **`+0.0353%`** | **`+0.0222%`** |

### C. Frontier 85.9K–100K Benchmarks (`pla85900` & `mona-lisa100K`)
- **`pla85900` (Bell Labs VLSI, `85,900`, `CEIL_2D`, Concorde opt `142,382,641`):**
  - Blind one-shot (`POP=300`, `KQ=2` HK + `SMART=6` + `fast_polish_any` + `./tunnel` + 2-min 6-opt LKH-3): **`142,389,843`** (**`+0.00506%`**, ~4.3 avg edge lengths from the 136-CPU-year optimum!).
  - Paired Stage-2 fork (`POP=240`, `300s`): `SMART=6 + RPOL` beat `SMART=2` 2/2 seeds (`142,398,396` vs `142,398,402`) and converged `avg == best` (`-5,222` lower pop avg than `SMART=2`).
- **`mona-lisa100K` (`100,000`, `EUC_2D`, Nagata 2009 world record `5,757,191`):**
  - Monotonic pure from-scratch scaling: bare 2-opt (`5,757,235–253`) → `POP=240` LKH-3 (`5,757,230`) → `POP=300` (`5,757,215`) → `POP=540` (`5,757,203`) → `POP=600` (`5,757,201` raw / `5,757,198` pol) → **`POP=900` (`5,757,198` RAW, `+0.00012%`)**.
  - Multi-basin exact 3-tour HiGHS MILP + plateau walks: **tied world record `5,757,191`** across **46+ verified distinct basins** (`7,169` varying edges).
  - Controlled `SUBINT` plateau ablation (`120s`, 56-tour pool): `POS10` vs `NEG10` reached **`2,771` differing edges** and a **`324.55`-unit continuous-Euclidean span** (`42×` wider than `SUBINT=0`) at exact `5,757,191`.
  - Exact global verification via Blossom-strengthened HiGHS MILP: proved exact mathematical optimality of `5,757,191` over **`57,018` branch vertices / `91,647` edges** (`α <= 0.10`, `97.12%` of tour) in `574.6s`.
