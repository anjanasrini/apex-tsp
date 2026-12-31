# APEX-TSP (v2.0)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25840135.svg)](https://doi.org/10.5281/zenodo.25840135) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Regime-Adaptive Phase-Gated Edge Assembly Crossover and Exact Sparse-MILP Recombination Across Two Orders of Magnitude (1K–100K Cities)**

**Authors:** Anjana Srinivas, Gemini Neon  
**DOI (Zenodo v2.0.0):** [https://doi.org/10.5281/zenodo.25840135](https://doi.org/10.5281/zenodo.25840135) (Concept DOI — all versions: [10.5281/zenodo.25716216](https://doi.org/10.5281/zenodo.25716216))  
**Preprint:** [alphaXiv (`2612.apex-tsp`)](https://www.alphaxiv.org/abs/2612.apex-tsp) · [PDF (`APEX_TSP_PAPER.pdf`)](APEX_TSP_PAPER.pdf) · [Markdown (`APEX_TSP_PAPER.md`)](APEX_TSP_PAPER.md) · [LaTeX (`APEX_TSP_PAPER.tex`)](APEX_TSP_PAPER.tex) · [Word (`APEX_TSP_PAPER.docx`)](APEX_TSP_PAPER.docx)  
**License:** [MIT License](LICENSE)

---

## Verified Headline Results (Single 6-Core Intel i5-9600K Desktop, Open-Source Stack Only)

| Benchmark / Suite | Scope & Metric | Result | Gap to Proven Opt / Open BKS / Record |
| :--- | :--- | :---: | :---: |
| **42-Instance Cold-Start Suite (`v1.2`)** | All 33 symmetric 2D TSPLIB (`N >= 1,000`, excl. `EXPLICIT` `si1032`) + 3 National + 6 Bonn VLSI (`44.2 min` total, zero tuning) | **`0.0140%` mean / `0.0044%` median / `0.0695%` max** | **`15/26`** small/med exact OPT; **`0/42`** severe (`>10%`) overruns (1 minor `+9.4%` on `u2319`); 37/42 vs. proven OPT, 5/42 vs. open BKS |
| **Bonn VLSI Microchips (6 chips)** | `dga9698`–`fna52057` (`9.7K–52.1K`, `EUC_2D`, `avg_edge ~ 2.8`) | **`0.0191%` mean** (`12.4 min`) | **`+1` unit (`+0.0027%`)** on `xvb13584` in `99.3s`; `0/6` overruns |
| **`mona-lisa100K` (Frontier)** | `100,000` cities (`EUC_2D`) | **`5,757,191`** (46+ verified basins) | **`0.00000%`** (Tied 2009 world record; **`5,757,198`** raw from scratch at `POP=900`, `~11.4h` EAX) |
| **`mona-lisa100K` Restricted-Subgraph Proof** | `57,018` branch verts / `91,647` edges (`alpha <= 0.10` union incumbent) | **`5,757,191` PROVEN OPT** | Exact restricted-subgraph optimality proved in `574.6s` via Blossom-strengthened HiGHS (`tools/edge_set_ilp.py`); global opt over $K_{100,000}$ remains open vs. Concorde LB `5,757,084` |
| **`pla85900`** (largest TSPLIB) | `85,900` cities (`CEIL_2D`) | **`142,389,843`** (blind zero-shot `POP=300`, `~10.6h`) | **`+0.00506%`** vs. Concorde's proven optimum (`142,382,641`, Applegate et al., 2009) |
| **Controlled Ablations (`1K–100K`)** | Equal total wall-clock vs. internal `tsp7` & `geaxm2 (SMART=2)` | **Small (`1K–6K`):** 4/4 exact OPT via 5-tour ILP (`S6`) · **Large (`18.5K–33.8K`):** `C` (`S2`) & `D` (`S6+RPOL`) · **Stage-2 Fork (`85.9K–100K`):** `SMART=7` | Small (`S2`): `27×–55×` vs. 6-core `tsp7`, `3.9×–62×` vs. `tsp7`-EAX · Large: `1.57×–2.38×` (`S2`) / `1.52×–1.92×` (`S6+RPOL`) vs. vanilla EAX; `9.6×–10.5×` (`S2`, up to `12.8×` `S6+RPOL`) vs. 6-core `tsp7` · `SMART=7` matches `S6+RPOL` on `pla85900` (2/2) and gains `2.5×` more on `mona-lisa100K` |

> **Baseline Scope & Legacy JSON Key Note:** Controlled ablations compare APEX-TSP components against our clean-room internal sequential 5/6-opt Lin-Kernighan engine (`tsp7.cpp`) and `geaxm2 (SMART=2)` rather than official Helsgaun LKH-3 or Nagata GA-EAX binaries. Archived raw JSON files `results/small_results.json` and `results/part1_results.json` preserve their original run-time dictionary keys (`LKH3_6x_Cold`, `Pure_LKH3_6x`, `C_LKH3_CAND_SMART2`, `D_LKH3_CAND_SMART6_RP`), all of which correspond to our internal `tsp7.cpp` engine (`tsp7_6x` / `Pure_tsp7_6x` / `C` / `D` in the manuscript).

![APEX-TSP Regime-Adaptive Architecture](figures/apex_tsp_architecture.png)

![APEX-TSP v1.2 42-Benchmark Cross-Domain Cold-Start Overview](figures/apex_tsp_42bench_overview.png)

---

## Quick Start

### 1. Requirements
- **C++17 compiler with OpenMP** (`g++` on Linux, or Homebrew `g++-16` on macOS)
- **Python 3.10+** with `numpy` and `scipy >= 1.11` (for open-source HiGHS MILP)

```bash
pip install numpy scipy
```

### 2. Compile All Core & Tool C++ Engines
```bash
# Linux
./build.sh

# macOS (Homebrew GCC)
CXX=g++-16 ./build.sh
```

### 3. Solve Any Symmetric `EUC_2D` or `CEIL_2D` TSPLIB Instance
```bash
python3 apex_tsp.py <instance.tsp> <out.tour> <seconds> --threads 6 [--subint] [--polish]
```

`apex_tsp.py` validates `EUC_2D` or `CEIL_2D` (explicitly rejecting unsupported metrics such as `GEO`, `ATT`, or `EXPLICIT`), routes instances at `N <= 10,000` vs. `N > 10,000`, self-calibrates tolerances with small-scale integer floors, runs the `SMART=7` adaptive Stage-2 EAX gate and degeneracy-aware HiGHS MILP, and verifies every output tour before writing.

### 4. Independently Verify Any Tour
```bash
python3 verify_any.py <instance.tsp> <out.tour>
```

---

## Visual Anatomy of `mona-lisa100K` World-Record Basins

![Mona Lisa 100K Global Topology](figures/mona_lisa_record_topology.png)

---

## Repository Contents

- `APEX_TSP_PAPER.pdf` / `.tex` / `.docx` / `.md` — Full v2.0 publication manuscript (Anjana Srinivas, Gemini Neon)
- `TSP_100K_PLAYBOOK.md` — Concise large-scale operational playbook
- `apex_tsp.py` — Unified regime-adaptive product CLI (`v1.2`, `N <= 10K` fast path vs. `N > 10K` frontier path)
- `geaxm2.cpp`, `tsp7.cpp`, `hk.cpp`, `alpha.cpp`, `tunnel.cpp`, `hk_xray.cpp` — Core C++17/OpenMP engines (`SMART=1..7`, `SUBINT`, `REPAIR_POL`, `KQ=2`)
- `tourmerge_ilp.py`, `fast_polish_any.py`, `verify_any.py`, `hk_regopt.py` — Exact contracted-multigraph HiGHS MILP, universal polisher, and independent exact verifier
- `tools/` — Restricted-subgraph Chvátal-Gomory Blossom-strengthened `alpha`-threshold MILP tools (`edge_set_ilp.py`, `alpha_edges.cpp`, `mincut_sep.cpp`, and step-by-step proof recipe in `tools/README.md`)
- `results/` — Verified frontier tours (`mona_lisa_best_5757191.tour`, `pla85900_best_oneshot_142389843.tour`) and all 8 archived raw JSON logs (`small_results.json`, `part1_results.json`, `part2_results.json`, `smart7_ablation.json`, `suite_results_v1.0.json`, `suite_results_v1.1.json`, `suite_results_v1.2.json`, `vlsi_results_v1.2.json`)
- `figures/` — High-resolution architecture, 42-benchmark cold-start overview, Mona Lisa topology, and 10× macro-vs-3-opt microscope figures
- `skill/` — Portable `large-scale-tsp-solver` skill package

---

## Citation

```bibtex
@misc{srinivas2026apextsp,
  title   = {APEX-TSP: Regime-Adaptive Phase-Gated Edge Assembly Crossover and Exact Sparse-MILP Recombination Across Two Orders of Magnitude (1K--100K Cities)},
  author  = {Anjana Srinivas and Gemini Neon},
  year    = {2026},
  month   = {December},
  version = {2.0.0},
  doi     = {10.5281/zenodo.25840135},
  url     = {https://doi.org/10.5281/zenodo.25840135}
}
```
