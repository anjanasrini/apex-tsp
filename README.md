# APEX-TSP

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25716217.svg)](https://doi.org/10.5281/zenodo.25716217) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Regime-Adaptive Phase-Gated Edge Assembly Crossover and Exact Sparse-MILP Recombination Across Two Orders of Magnitude (1K–100K Cities)**

**Authors:** Anjana Srinivas, Gemini Neon  
**DOI (Zenodo):** [https://doi.org/10.5281/zenodo.25716217](https://doi.org/10.5281/zenodo.25716217)  
**Preprint:** [alphaXiv (`2612.apex-tsp`)](https://www.alphaxiv.org/abs/2612.apex-tsp) · [PDF (`APEX_TSP_PAPER.pdf`)](APEX_TSP_PAPER.pdf) · [Markdown (`APEX_TSP_PAPER.md`)](APEX_TSP_PAPER.md) · [LaTeX (`APEX_TSP_PAPER.tex`)](APEX_TSP_PAPER.tex) · [Word (`APEX_TSP_PAPER.docx`)](APEX_TSP_PAPER.docx)  
**License:** [MIT License](LICENSE)

---

## Verified Headline Results (Single 6-Core Intel i5-9600K Desktop, Open-Source Stack Only)

| Benchmark | Metric & Scale | Result | Gap to Proven Opt / World Record |
| :--- | :--- | :---: | :---: |
| **`mona-lisa100K`** | `100,000` cities (`EUC_2D`) | **`5,757,191`** (46+ verified basins) | **`0.00000%`** (Tied 2009 world record; `5,757,198` RAW from scratch at `POP=900`) |
| **`mona-lisa100K` Exact Proof** | `57,018` branch verts / `91,647` edges ($lpha \le 0.10$) | **`5,757,191` PROVEN OPT** | Exact optimality proved in `574.6s` via Blossom-strengthened open-source HiGHS MILP |
| **`pla85900`** (largest TSPLIB) | `85,900` cities (`CEIL_2D`) | **`142,389,843`** (blind zero-shot) | **`+0.00506%`** vs Concorde's 136-CPU-year optimum (`142,382,641`) |
| **`pr1002`, `pcb3038`, `fnl4461`, `rl5934`** | `1,002–5,934` cities (`EUC_2D`) | **4/4 Proven Optima** (`3s–18s`) | **`0.0000%` EXACT OPT** (`39×–63×` tighter than 6-core LKH-3) |
| **`d18512` & `pla33810`** | `18,512–33,810` cities (`90s–150s`) | `645,281` (`109s` unified cold start) | **`2.0–2.4×`** tighter than vanilla EAX, **`9.6–12.8×`** tighter than 6-core LKH-3 |

![APEX-TSP Regime-Adaptive Architecture](figures/apex_tsp_architecture.png)

---

## Quick Start

### 1. Requirements
- **C++17 compiler with OpenMP** (`g++` on Linux, or Homebrew `g++-16` on macOS)
- **Python 3.10+** with `numpy` and `scipy >= 1.11` (for open-source HiGHS MILP)

```bash
pip install numpy scipy
```

### 2. Compile Core C++ Engines
```bash
# Linux
./build.sh

# macOS (Homebrew GCC)
CXX=g++-16 ./build.sh
```

### 3. Solve Any `EUC_2D` or `CEIL_2D` TSPLIB Instance
```bash
python3 apex_tsp.py <instance.tsp> <out.tour> <seconds> --threads 6 [--subint] [--polish]
```

`apex_tsp.py` automatically inspects the TSPLIB header, routes instances at `N <= 10,000` vs `N > 10,000`, self-calibrates all energy/repair tolerances from Stage-1 average edge length, runs the `SMART=7` adaptive Stage-2 EAX gate and degeneracy-aware HiGHS MILP, and verifies every output tour independently.

### 4. Independently Verify Any Tour
```bash
python3 verify_any.py <instance.tsp> <out.tour>
```

---

## Visual Anatomy of `mona-lisa100K` World-Record Basins

![Mona Lisa 100K Global Topology](figures/mona_lisa_record_topology.png)

---

## Repository Contents

- `APEX_TSP_PAPER.pdf` / `.tex` / `.docx` / `.md` — Full publication manuscript (Anjana Srinivas, Gemini Neon)
- `TSP_100K_PLAYBOOK.md` — Concise large-scale operational playbook
- `apex_tsp.py` — Unified regime-adaptive product CLI (`N <= 10K` fast path vs `N > 10K` frontier path)
- `geaxm2.cpp`, `tsp7.cpp`, `hk.cpp`, `alpha.cpp`, `tunnel.cpp`, `hk_xray.cpp` — Core C++17/OpenMP engines (`SMART=1..7`, `SUBINT`, `REPAIR_POL`, `KQ=2`)
- `tourmerge_ilp.py`, `fast_polish_any.py`, `verify_any.py`, `hk_regopt.py` — Exact contracted-multigraph HiGHS MILP, universal polisher, and exact verifier
- `tools/` — Global Chvátal-Gomory Blossom-strengthened `alpha`-threshold MILP & LP tools (`edge_set_ilp.py`, `alpha_edges.cpp`, `global_lp_rc.py`, `mincut_sep.cpp`)
- `results/` — Verified tours (`mona_lisa_best_5757191.tour`, `pla85900_best_oneshot_142389843.tour`) and raw controlled ablation JSONs (`small_results.json`, `part1_results.json`, `part2_results.json`)
- `figures/` — High-resolution architecture, Mona Lisa topology, and 10× macro-vs-3-opt microscope visualizations
- `skill/` — Portable `large-scale-tsp-solver` skill package

---

## Citation

```bibtex
@misc{srinivas2026apextsp,
  title  = {APEX-TSP: Regime-Adaptive Phase-Gated Edge Assembly Crossover and Exact Sparse-MILP Recombination Across Two Orders of Magnitude (1K--100K Cities)},
  author = {Anjana Srinivas and Gemini Neon},
  year   = {2026},
  month  = {December},
  doi    = {10.5281/zenodo.25716217},
  note   = {alphaXiv:2612.apex-tsp},
  url    = {https://doi.org/10.5281/zenodo.25716217}
}
```
