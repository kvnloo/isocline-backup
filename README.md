# Isocline

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/42aa9c49-63d6-4386-b755-67e4f73e2cb3

**Donor-replicated differential expression for single-cell and bulk RNA-seq with zero tuning knobs.**

Isocline models single-cell cohorts as donor-replicated expression fields over an arm-blind cellular state geometry, eliminating pseudoreplication, depth-confounded false calls, and composition bias without manual clustering or dataset-specific parameter tuning.

---

## Key Capabilities

- **Zero tuning knobs:** Dispersion priors, effective degrees of freedom, unequal-depth shot-noise amplification, and unimodal state boundaries are inferred directly from the data.
- **Arm-blind cellular geometry:** Discovers discrete states with a donor-replicated capped-window pooled and second-order donor-pair valley union test, keeping convex and heavy-tailed continuous gradients intact while resolving uneven-donor cell types.
- **Exact unequal-depth Poisson noise modeling:** Uses a non-negative within-donor Poisson residual with depth deconvolution and empirical-Bayes shrinkage so 3x to 20x sequencing-depth shifts between arms stay calibrated.
- **Translation-equivariant effect shrinkage:** Pins the global null mode from null-spike Student-t weights before 250-cycle projected SQUAREM asymmetric shrinkage, eliminating shifted-null local false sign rate (lfsr) blowups at any shift (0 to 5 SE) while preserving one-sided DE recall when the majority of genes are null.
- **General linear designs and blocking:** Handles arbitrary formulas, multi-row contrasts, TREAT thresholds, paired fixed-block designs, and random-intercept designs with exact p-value contrast-scale invariance and within-block variance identifiability guards.
- **Production speed and scale:** Runs 1.61x to 15.97x faster than v0.3.3 across real scRNA-seq cohorts (17.78x on simulated muscat, 6.27x on the core evaluation pack, 5.36x on disk-backed h5ad at 1,428 MB peak RSS) and scales to 2M cells (1.0B non-zeros) in 21.9 to 35.3 s on 8 CPU cores (5.68x to 10.61x faster than v0.3.3, using an O(D*G) star gauge above 32 donors).

## Installation

```bash
pip install isocline
```

Requires Python 3.10+ with NumPy, SciPy, pandas, anndata, patsy, and statsmodels. On Linux x86-64 the bundled C++ OpenMP extension builds automatically with runtime AVX2/AVX-512 dispatch inside pairwise gauge estimation; macOS, Windows, ARM, and Clang builds run the same scalar C++ path.

## Quick Start

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("cohort.h5ad")
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + sex",
    contrast="condition[T.disease]",
)
print(res.table.head())
```

For pre-annotated cell types, pass `strata_key="cell_type"`. For repeated-measures or paired designs, pass `block="patient_id"`. For bulk RNA-seq count matrices, call `isocline.bulk(...)`.

---

## Benchmark Summary (v0.3.3 vs v0.6.0)

All v0.6.0 numbers below were measured from a single compiled wheel on identical inputs against live v0.3.3 (`5e9b626f`, byte-identical `src/` to `a17bb6c7`). Every table cell in both columns is verified programmatically against the release metrics ledger.

### Core Accuracy & Real-Data Calibration

| Benchmark | v0.3.3 | v0.6.0 | Notes |
|---|---:|---:|---|
| SEQC MAQC-III TaqMan AUROC | 0.9406 | 0.9406 | Exact parity (FDP 0.0632) |
| SEQC MAQC-III AUCC@200 | 0.7911 | 0.7910 | Exact parity on bulk RNA-seq |
| Schurch 12v12 TPR (T00) | 0.4396 | 0.4396 | AUPRC 0.9036, WT50 max 0 |
| Squair-5 mean AUCC@500 | 0.2078 | 0.2521 | +0.0443 gain (edgeR-LRT 0.277) |
| muscat p_type=0.20 AUPRC | 0.9156 | 0.9405 | AUCC@200 1.0000, ARI 1.0000 |
| muscat p_type=0.20 TPR | 0.6733 | 0.5900 | FDP cut 0.0146 to 0.0000 |
| muscat p_type=0.20 DB TPR | 0.4364 | 0.1818 | Unsplit K=3 (ARI 1.0000), FDP 0.0000 |
| muscat legacy (p_type=0) AUPRC | 0.9169 | 0.9635 | TPR 0.7033, DB 0.5636, FDP 0 |
| Haber Salmonella gut (sig genes) | 199 | 909 | 8/8 markers vs 5/8; 227 PyDESeq2 |
| Kang IFN-beta PBMC (sig genes) | 1967 | 3796 | 12/12 canonical ISGs, 0 nonconv |
| Airway bulk RNA-seq (sig genes) | 3732 | 3738 | 8/8 qPCR markers |
| TMS aging muscle (sig genes) | 83 | 205 | 115 PyDESeq2-supported vs 73 |
| Kong IBD 12v6 (sig genes) | 1734 | 857 | Neutral PyDESeq2 prec 91.8% vs 52.0% |
| Kong CD6 6v6 (sig genes) | 977 | 223 | Neutral PyDESeq2 prec 97.8% vs 51.7% |
| TMS pancreas 10x median ARI | 0.713 | 0.825 | K=6 vs 12..47 in v0.3.3 (0.820 in unreleased v0.5.0) |

### Adversarial Nulls, Depth Shifts & Effect-Size Calibration

| Null / Stress Suite | v0.3.3 | v0.6.0 | Notes |
|---|---:|---:|---|
| Wilk+Kong 17 donor perms (n>0) | 13 | 0 | Max FP cut 47 to 0 |
| Synthetic 5x depth shift (FP) | 6 | 0 | Both A/B and B/A orientations |
| Kong 15k 3x / 5x / 20x depth | 8 / 8 / 34 | 0 / 0 / 0 | Both A/B and B/A orientations |
| Kong 6k 3x / 5x / 20x depth | 5 / 2 / 1 | 0 / 0 / 1 | 20x depth ties v0.3.3 at 1 |
| Kong 6k 50x / 500x burst+5x | 25 / 22 | 0 / 0 | Both orientations |
| Kong 15k crossed 5x x 3x comp | 1 | 0 | Both orientations |
| Wilk 3x depth shift | 4 | 5 | Slight +1 on Seq-Well 3x depth |
| High-ICC r~0.99 block null (mean) | 30.8 | 0.2 | 10 seeds, random-intercept mode |
| 1-pair + 20 singles block null (mean) | 0.47 | 0.15 | 40 runs bulk; 1p+2s SD 0.4 cut 26.25 to 0.00 |
| 1-pair + 6 singles SC strata_key (mean) | 0.30 | 0.03 | 30 runs single-cell; runs>0 cut 8/30 to 1/30 |
| TMS pancreas 28 2v6 nulls (median / worst) | 9.0 / 59 | 0.5 / 251 | Mean 14.46 to 21.93; splits>0 cut 23/28 to 14/28 |
| TMS 5-perm mean (unstratified) | 118.4 | 5.2 | Per-perm [3, 0, 20, 0, 3] |
| TMS balanced set A (20 splits, mean FP) | 0.25 | 0.10 | 18/20 zero; pval_global 0/20 |
| TMS balanced set B half (20 splits, mean FP) | 0.35 | 0.00 | 20/20 zero; pval_global 0/20 |
| TMS balanced set C alt (20 splits, mean FP) | 0.45 | 0.05 | 19/20 zero; pval_global 0/20 |
| TMS 5x depth 40-run auto (mean) | 0.00 | 0.075 | 37/40 zero, max 1; pval_global 0/40 |
| TMS strata_key set A (20 splits, mean FP) | 0.45 | 0.20 | 18/20 zero; pval_global 0/20 |
| TMS strata_key set B half (20 splits, mean FP) | 0.25 | 0.00 | 20/20 zero; pval_global 0/20 |
| TMS strata_key set C alt (20 splits, mean FP) | 0.25 | 0.15 | 19/20 zero; pval_global 1/20 |
| TMS strata_key 5x 40-run (mean) | 0.50 | 0.05 | 38/40 zero, max 1 (10x drop) |
| TMS unconstrained 200 splits (mean) | 0.375 | 7.94 | Max 9 to 401 (includes non-age splits) |
| Kong 5x x missing stromal (12 seeds) | 317.7 | 312.6 | 6/12 zero vs 0/12; 1 large fresh tail (3105) |
| Opposed-sign 2.5 SD D=12/24/48 (of 480) | 0 / 0 / 0 | 5 / 1 / 1 | 3.0 SD D=12/24/48: 0 / 1 / 0 (8 seeds each) |
| Shifted-null lfsr 0.5..5.0 SE (%) | 100.0 | 0.0 | Shared-mode ASH, 0.0% at all shifts |
| TMS aging muscle lfsr<0.05 (per-stratum) | 13318 | 30 | Cured 13,318 of 13,319 tested genes (99.99%) |

### Runtime & Peak Memory (Same-Container AB/BA Interleaved, 8 CPU Cores)

| Workload | Baseline | v0.6.0 | Speedup & Peak RSS (VmHWM) |
|---|---:|---:|---|
| Core evaluation pack (3x median) | 879.23 s | 140.27 s | 6.27x faster; 2967.2 to 2702.2 MB |
| Kang IFN-beta PBMC (3x median) | 211.62 s | 13.25 s | 15.97x faster; 1541.5 to 1065.0 MB |
| Kong IBD 12v6 (3x median) | 469.46 s | 38.74 s | 12.12x faster; 3197.9 to 1752.8 MB |
| Kong CD6 6v6 (3x median) | 248.59 s | 18.26 s | 13.61x faster; 2739.4 to 1765.4 MB |
| Kong IBD backed h5ad (standalone) | 474.03 s | 88.45 s | 5.36x faster; 2735.6 to 1428.3 MB |
| TMS 20 balanced splits suite (3x median) | 760.54 s | 127.96 s | 5.94x faster; 1128.4 to 734.6 MB |
| Haber gut runtime (3x median) | 56.86 s | 35.29 s | 1.61x faster; 2394.8 to 2030.9 MB |
| muscat p_type=0.20 (5x median) | 11.20 s | 0.63 s | 17.78x faster; 517.5 to 342.5 MB |
| 1M x 20k K=8 Fixture 1 (8c, vs v0.3.3) | 106.96 s | 21.56 s | 4.96x faster; 5957.9 to 6168.9 MB; K=8 vs 1 |
| 2M x 20k K=8 Fixture 1 (8c, vs v0.3.3) | 200.78 s | 35.32 s | 5.68x faster; 9871.8 to 10148.5 MB; K=8 vs 1 |
| 1M x 20k Fixture 2 (K=63 vs 128, vs v0.3.3) | 166.42 s | 185.03 s | 0.90x; 6545.1 to 6350.9 MB (-14.0 GB vs v0.5.0) |
| 2M x 20k struct 1B nnz (8c, vs v0.3.3) | 232.24 s | 21.89 s | 10.61x faster; 10254.1 to 9547.0 MB; K=1, 0 FP |
| 500k x 20k D=200 K=40 (16c, vs v0.3.3) | 52.16 s | 107.05 s | K=40 ARI 1.0000 vs K=1 collapsed; 4126.7 to 10090.2 MB |
| 1.0M x 20k D=100 K=30 (16c, vs v0.3.3) | 105.78 s | 125.54 s | K=30 ARI 1.0000 vs K=1 collapsed; 5981.9 to 11306.6 MB |

---

## Master Benchmark Plates

*Figure provenance note: Figures 1–3 below display locked v0.1.1 provenance benchmark plates for visual overview; exact v0.6.0 numbers are reported in the tables above and in `CHANGELOG.md`.*

![Figure 1: Donor-replicated calibration and null control](figures/fig1_calibration_and_closure.png)

![Figure 2: Biological discovery and depth/composition robustness](figures/fig2_continuous_isoclines_and_biology.png)

![Figure 3: Blind held-out accuracy and million-cell scaling](figures/fig3_blind_heldout_and_scaling.png)

---

## Known Limitations & Tradeoffs

- **Incumbent gaps on bulk & pseudobulk benchmarks:** On Squair-5, v0.6.0 reaches AUCC@500 0.2521 versus edgeR-LRT 0.277; on Schurch 12v12 yeast, T00 TPR is 0.4396 versus ~0.80 for edgeR/DESeq2 (at 0/6530 WT50 false calls).
- **Mean-shift ceiling on pure differential bimodality (DB):** On muscat p_type=0.20, v0.6.0 recovers exact K=3 (ARI 1.0000) with 0.0% FDP, yielding 18.2% DB recall (vs 43.6% in over-split v0.3.3). Pure zero-mean bimodal genes require a dedicated second-moment test, planned for v0.7.0.
- **Held-out pancreas tail trade vs live v0.3.3:** Across 28 2v6 null splits of TMS pancreas 10x, v0.6.0 cuts median false calls (9.0 to 0.5) and failing splits (23/28 to 14/28) and improves cell-type ARI (0.713 to 0.825, K=6 vs 12..47), while mean (14.46 to 21.93) and worst split (59 to 251; down from 315 in unreleased v0.5.0) increase on extreme splits.
- **Unconstrained aging-muscle donor splits:** Across 200 unconstrained random splits of TMS aging muscle, mean calls increase from 0.375 (max 9) to 7.94 (max 401), reflecting recovered aging signal on age-imbalanced splits plus occasional non-age-imbalanced splits (e.g. split 13: 283 calls); balanced age-by-sex splits sit at 0.00 to 0.10.
- **Overlapping diffuse vs tight clouds:** On synthetic 2.5 to 3.0 SD overlapping clouds with arm-exclusive subpopulations, diffuse-vs-tight null mean is 7.2 (first 10 seeds 10.1 vs 0.1 in v0.3.3).
- **Opposed-sign overlapping clouds by donor count & separation:** Wrong-direction calls stay near zero at D>=24 donors and >=2.25 SD separation (1/480 on 8 seeds; 7..10/1,200 on 20 fresh cohorts at 2.5 SD), while 2.0 SD still fails (298/480 at D=24 vs 0 in v0.3.3) and D=12 fails on fresh cohorts (95/2,400 at 1,500 UMI, 384/2,400 at 2,000 UMI).
- **Missing cell-type x 5x depth tails:** Across 12 seeds of Kong 5x depth with stromal cells deleted from controls, v0.6.0 achieves 6/12 zero-FP seeds (vs 0/12 in v0.3.3) with mean 312.6 vs 317.7; among the 9 fresh seeds, 5 are zero, 3 are small (1, 9, 27), and 1 has a large tail (3105 FPs).
- **Small single-condition cohorts (3 vs 3 / 4 vs 4):** Across five 3 vs 3 human cohorts, fewer splits fail than v0.3.3 in every group (37/70; Kong healthy mean 62.9 to 2.1, kidney 21.1 to 6.5), though Wilk groups have higher worst tails (153 vs 15 healthy, 103 vs 28 COVID) and `pval_global` is uncalibrated (mean 136 on Kong 3 vs 3).
- **Sparse paired blocking (`block=`):** When `df_within < 1` (1 pair plus singletons), v0.6.0 runs the random-intercept solver with `rho = 0` (`df = Da - p`, distinct from omitting `block=`); it beats v0.3.3 at SD 0.4 and 1.0, though SD 1.5 (`1 pair + 12 singles`) still calls FPs in 33/40 runs (mean 2.95 vs 11.7 in v0.3.3; 0/40 without `block=`).
- **Repeated same-arm visits (`block=`):** On 4 vs 4 patients sampled twice at patient SD 1.0, false calls occur in 24/40 runs (mean 2.6 vs 5.4 in v0.3.3), and high-ICC `r~0.99` shows 9.6% nominal `p < 0.05` (vs 18.7% in v0.3.3).
- **Non-convex trajectories and step-shaped densities:** Curved non-convex manifolds (e.g. half-circles), step-shaped densities (20:1 or steeper at large donor cell counts), and ultra-shallow 8 to 16 UMI discrete lattices can still split.
- **Gauge normalization graph above 32 donors:** Above 32 active donors (`Da > 32`), pairwise gauge estimation switches from complete-graph pairwise Hodge to an O(Da * G) leave-one-donor-out star graph for atlas speed; end-to-end checks at 32 to 60 donors agree within 0.002 log2FC.
- **Effect-size shrinkage scope (`lfsr`):** Shared-mode ASH assumes the largest gene group is null (>50% identical +4 SE shift drops recall to ~0.014; spread-out effects stay calibrated up to ~60%). Exact contrast-scale invariance applies to p-values; `lfsr` is not invariant below ~1e-4 contrast scale.
- **Standalone ASH runtime:** 250-cycle projected SQUAREM takes ~1.52 s for 22,146 genes (vs ~1.00 s for unconverged 400-step EM) while cutting peak Python memory by 1.91x (36.3 to 19.0 MB) and eliminating shifted-null blowups.
- **Pre-annotated strata (`strata_key=`) on single-donor or sex-linked genes:** When cell-type labels are supplied via `strata_key=`, `fit_joint_stratum_global` can treat multiple cell types from the same donor as separate evidence for single-donor or sex-linked genes (e.g. XIST, XAGE3), whereas default `basis="auto"` keeps `padj` calibrated (0/17 donor perms; `pval_global` flags 2/17).
- **Determinism & random-intercept scope:** Thread-count parity (1t vs 4t vs 8t) holds per host within 4e-10 max p-value difference (0 call flips); cross-architecture reductions may differ at machine epsilon. Random-intercept blocking models equal within-block correlation rather than nested random slopes such as `(1 + time | donor)`.

---

## Citation & License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `CITATION.cff` for citation metadata.
