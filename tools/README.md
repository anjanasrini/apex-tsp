# Restricted-Subgraph Exact Optimality Verification Tools (`tools/`)

This directory contains the C++ and Python utilities used to compute Held-Karp $\alpha$-nearness edge sets and solve large-scale restricted-subgraph TSP optimality proofs via Chvátal-Gomory 2-matching blossom cuts in open-source HiGHS (`scipy.optimize.milp`).

> **Scope Note:** `tools/edge_set_ilp.py` implements `EUC_2D` integer distance rounding (`int(hypot + 0.5)`) and was developed specifically for the `mona-lisa100K` (`EUC_2D`) restricted-subgraph optimality proof. For general `EUC_2D`/`CEIL_2D` tour merging, use `tourmerge_ilp.py` at the repository root.

---

## Reproducing the `mona-lisa100K` Restricted-Subgraph Optimality Proof (`57,018` Branch Vertices, `574.6s`)

After compiling all binaries via `./build.sh` (which builds `hk`, `alpha`, `tools/alpha_edges`, and `tools/mincut_sep`):

```bash
# 1. Compute Held-Karp 1-tree Lagrangean dual potentials (ml_pi.txt) and top-8 alpha candidates (ml.cand)
KQ=2 NODENSE=1 HKTIME=600 ./hk mona-lisa100K.tsp 0 2000 ml_pi.txt
KQ=2 ./alpha mona-lisa100K.tsp ml_pi.txt ml.cand 20 8

# 2. Extract all edges with Held-Karp alpha-nearness <= 0.10 (0-based edge list)
./tools/alpha_edges mona-lisa100K.tsp ml_pi.txt ml.cand results/mona_lisa_best_5757191.tour alpha010_edges.txt 0.10

# 3. Prove exact optimality over the contracted union graph (incumbent tour U {alpha <= 0.10})
#    using LP warmup + lazy DFJ subtour cuts + Chvatal-Gomory 2-matching blossom cuts in HiGHS
python3 tools/edge_set_ilp.py mona-lisa100K.tsp results/mona_lisa_best_5757191.tour \
    proof_out.tour alpha010_edges.txt 120 30 25
```

On a 6-core Intel Core i5-9600K (SciPy 1.11.1 HiGHS), Step 3 contracts the `100,000`-city union graph (`alpha <= 0.10` union incumbent tour) down to **`57,018` branch vertices / `91,647` edges**, separates Chvátal-Gomory rank-1 blossom cuts (`x(E(H)) + x(T) <= |H| + (|T| - 1)/2`) lifting the LP relaxation bound by **`+8,419` units**, and proves exact restricted-subgraph optimality of **`5,757,191`** in **`574.6s`**. (True global optimality over the complete graph $K_{100,000}$ remains open against Concorde's `5,757,084` LP lower bound.)
