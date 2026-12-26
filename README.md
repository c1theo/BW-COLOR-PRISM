# BW-COLOR-PRISM

Clean-room native C++20/OpenMP vertex graph coloring solver and zero-monochromatic-edge verification suite across **45 official CMU/DIMACS `.col` benchmarks** (`270` verified runs, `4,210,560` edges checked on `45/45` persisted `.col.sol` certificates).

![BW-COLOR-PRISM Dashboard](results/bw_color_prism_dashboard.png)

## Highlights

- **Clean-Room Native C++20/OpenMP (`bw_color_prism.cpp`):** Compiles with `0` warnings under `g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra`. Strictly blind CLI with zero BKS target inputs.
- **Core Algorithmic Architecture:** Multi-strategy initialization (`DSATUR` + `RLF` + Stochastic Conflict-Degree MIS Peeling with `1-2` swaps) + HEAD-style Dual-Parent `GPX2` Crossover with elite diversity refresh + Exact Zero-Degradation Kempe-Chain (`c1 <-> c2`) Bipartite Swaps + Cache-Pruned `O(deg)` Dynamic-Frequency Adaptive `TabuCol` + Cooperative OpenMP Island Descent.
- **Controlled Equal-Time 4-Arm Ablation (`5.0 s`, `1` thread, `45` official graphs, `180` runs):**
  - **BW-COLOR-PRISM:** `Sum-K = 2,462` (`+211` over BKS, `19/45` exact BKS), beating `TabuCol` (`2,482`) **`14W-28T-3L`** (`-20` colors, Wilcoxon **`p = 1.656e-02`**), `RLF` (`2,693`) **`36W-9T-0L`** (`-231` colors, `p = 1.538e-07`), and `DSATUR` (`2,804`) **`36W-9T-0L`** (`-342` colors, `p = 1.598e-07`).
- **Deep Multi-Thread Push (`4` threads, `45` graphs, `90` runs):**
  - **BW-COLOR-PRISM (4T):** `Sum-K = 2,435` (`+184` over BKS, **`20/45` exact BKS** including `18` proven `OPT*`: `flat300_26_0 = 26 OPT*`, `le450_15c = 15 OPT*`, `le450_15d = 15 OPT*`, `r1000.1c = 98 OPT*`, `DSJC250.9 = 72`), beating `TabuCol (4T)` (`2,454`) **`13W-30T-2L`** (`-19` colors, **`p = 4.539e-03`**).
- **100% Zero-Monochromatic-Edge Verification:** All `45/45` `.col.sol` certificates in `results/certs/` verified with `0` monochromatic edges (`verify_coloring.py`, `test_coloring_op16.py` `6/6 PASSED`).

## Quickstart

```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra bw_color_prism.cpp -o bw_color_prism
./bw_color_prism --col data/flat300_26_0.col --mode bw_color_prism --time 20.0 --threads 4 --out-sol flat300_26_0.col.sol
python3 verify_coloring.py --col data/flat300_26_0.col --sol flat300_26_0.col.sol
```

Maintained by Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai)). See [BW_COLOR_PRISM_REPORT.md](BW_COLOR_PRISM_REPORT.md) for the complete CC-BY-4.0 paper and SHA-256 manifest.
