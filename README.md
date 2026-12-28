# Isocline

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/42aa9c49-63d6-4386-b755-67e4f73e2cb3

**Donor-replicated differential expression for single-cell and bulk RNA-seq with zero tuning knobs.**

Isocline models single-cell cohorts as donor-replicated expression fields over an arm-blind cellular state geometry. It eliminates pseudoreplication, depth-confounded false calls, and composition bias without manual clustering or dataset-specific tuning.

---

## Key Capabilities

- **First-principles calibration, cross-study meta-analysis & megascale speed (v1.1.0):** Replaces Venter's narrow mode window with Rousseeuw-Leroy 50%-mass shortest-half and majority-null ($\pi_0 \ge 0.5$) dual-start log-likelihood selection (eliminating tight-minority DE inversion), adds deterministic OpenMP Bell-McCaffrey CR2 + Satterthwaite empirical-Bayes variance calibration (curing heteroscedastic-arm and longitudinal covariate pseudoreplication), calibrates every single-node, `stratum_pval`, and correlated multi-state test against each gene's own exact null without cross-gene pooling, replaces cross-arm amplification pooling with a per-donor leave-one-cell-out integrated PGF quadratic + Bayes-factor shrinkage, fixes paired crossover interactions (`~ cond * sex, block=`), donor-centered `strays()`, information-weighted `law_apart_c`, expression-level variance borrowing in `pval_global` (`+10.00 pp` 5-cohort AUCC@500), and Patsy tuple contrasts across all encodings, adds `isocline.meta_de` for zero-gene-intersection cross-study meta-analysis, and accelerates megascale multi-donor and backed cohorts via sparse-pair spread, tiled inverse-leverage Newton, and headroom-gated streaming (`1.48x` faster and `-2.04 GiB` RAM on `2.0M x 25k x 500d x K=50 x p=8`; `2.52x` faster on `1.1M x 20k` backed gzip CSR).
- **Unified one-model convex log-normal-Poisson core & 8-lane SIMD engine (v1.0.0):** Replaces the multi-stage heuristic pipeline (`9/11` legacy constant cliffs retired) with one exact empirical-Bayes convex log-normal-Poisson likelihood, exact likelihood-ratio sparse-arm zero-point initialized by Venter's zero-constant shortest-interval mode, LAD Fano-intercept copy-number estimation with free-intercept zero-clamp-free spread testing, and an 8-lane SIMD C++/OpenMP engine running `1.35x–7.42x` faster than `v0.11.0` across in-memory and backed benchmarks (with lower RAM on 1M-cell, 300k 250-donor, backed 1.1M, and `mixed_6w` workloads; `mixed_6w` wall time is `3.74s -> 4.94s` at `-108 MB` lower RAM).
- **Multi-core C++/OpenMP in-memory engine (v0.11.0):** Accelerates empirical-Bayes moderation (`smyth_phipson_eb`, 5.2x–12.2x), Stage-B mode refinement and jackknife (5.9x–13.3x), kurtosis/effective-gene estimation (4.9x–6.2x), companion dispersion tests (2.3x–9.2x), and joint stratum CR2 inference (1.73x–2.23x) via 13 portable OpenMP C++ kernels, speeding up Kong IBD 1.51x (24.48 to 16.21 s), 200k x 20k x 40-donor `strata_key` 1.96x (17.15 to 8.74 s), 1.0M x 25k x 120-donor `auto` 1.27x (71.08 to 56.01 s), and 300k x 25k x 250-donor (`K=35`) 1.39x (292.25 to 210.28 s) with zero changed calls across all cohorts.
- **Backed HDF5 streaming & lazy exact QDA tournaments (v0.10.0):** Streams backed gzip CSR and CSC `.h5ad` cohorts once through typed paged sparse row windows (`RowWindows`) with zero-copy empty-row views, 64-bit moment accumulators, and an exact branch-and-bound nearest-leaf QDA tournament, delivering 17.1x speedup and 6.7x lower peak RAM on 1.1M x 20k gzip CSR (746.2 to 43.6 s; 8,106 to 1,203 MiB) and 193.7x speedup on 50k x 10k gzip CSC (1,330.4 to 6.9 s) with 100% bit-exact output parity and zero in-memory RAM overhead.
- **Exact multi-group reference-level invariance (v0.10.0):** Projects effective-donor support orthogonal to the nuisance subspace at the observation level with per-side block aggregation, eliminating reference-level drift in 3+ group contrasts (Pancreas 4-age auto 0.3044 to 0.0000; 3/4-group bulk 0.32 to 0.0000) while preserving full power on partially paired repeated-measures designs.
- **Normalized, `log1p`, and binary `0/1` resilience:** Automatically recovers exact raw UMI counts from library-normalized (`normalize_total`) and `log1p`-transformed matrices across in-memory and `backed="r"` files (0 false calls on 5x depth shifts), and models strictly binary `0/1` data via pooled monotone isotonic exposures (73.2x fewer depth false calls and +4.3 pp higher recall).
- **Calibrated high-ICC repeated measures with covariates:** Fits conditional patient random intercepts via Laplace/PQL with unbalanced Woodbury whitening and exact effective between-block degrees of freedom, reducing high-ICC (`r ~ 0.999`) repeated-measures false discoveries with continuous covariates from 10/10 runs (mean 26.5) to 0/10.
- **Stage-B signed VIF, child-leaf geometry & continuous effective-donor support:** Combines weighted signed VIF with an O(D*G) 1-step Newton leave-one-donor/block-out jackknife, local participation-ratio child-leaf partitioning, and continuous effective-donor scaling, reaching Squair-5 AUCC@500 0.2651 (Spearman 0.4918), Schurch 12v12 TPR 0.7301 (+29.1 pp at 0.0188 FDP), and 408 TMS aging discoveries while cutting Pancreas 2v6 nulls (4.75 to 2.71, worst 78 to 39) and 20-seed missing-stromal nulls (53.45 to 43.20).
- **Zero tuning knobs:** Dispersion priors, effective degrees of freedom, unequal-depth shot noise, and unimodal state boundaries are inferred directly from the data.
- **Self-consistent heavy-tail moderation:** Estimates cross-gene empirical-Bayes priors before applying donor kurtosis deflation consistently to both posterior variance and degrees of freedom, slashing uneven-cohort and random-split false-call tails.
- **Companion dispersion testing at all scales:** Computes depth-invariant biological variance shifts (`pval_disp`, `padj_disp`) via fused Pass-2 or memory-bounded stratum tiling, lifting equal-mean bimodality recall 2.08x (4/349 real null splits: 0/240 TMS, 0/40 TMS 5x, 0/17 blood/gut, 1/24 missing stromal, 3/28 pancreas).
- **Arm-blind cellular geometry with native OpenMP refinement:** Combines donor-replicated valley testing with deterministic C++ Bartlett QDA leaf assignment and zero-copy sparse CSR sums, running 1.32x faster on 2-run 1M-cell (K=63) benchmarks and 1.28x–1.59x faster on single paired 500k/1M atlas runs with dispersion enabled.
- **Donor-clustered global inference for `strata_key=`:** Aggregates cross-state evidence via exact linear-contrast-invariant donor-clustered Wald tests, controlling patient-level pseudoreplication on pre-annotated cell types.
- **Scale-equivariant self-stopping effect shrinkage:** Normalizes effect estimates by median standard error before self-stopping projected SQUAREM asymmetric shrinkage, keeping predictor-unit rescaling (days vs seconds vs years) exact for power-of-two scales and within 1e-7 across arbitrary units.
- **General linear designs and nullable dtypes:** Supports arbitrary formulas, multi-row contrasts, TREAT thresholds, paired fixed-block and random-intercept blocking, and pandas nullable extension dtypes (`Int64`, `Float64`, `boolean`, `string`).

## Installation

```bash
pip install isocline
```

Requires Python 3.10+ with NumPy, SciPy, pandas, patsy, and statsmodels (plus optional `anndata` for `AnnData` inputs). On Linux x86-64 the bundled C++ OpenMP extension builds automatically with runtime AVX2 and AVX-512 dispatch; macOS, Windows, and ARM builds run the same deterministic scalar C++ path.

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
print(res.table[["gene", "log2fc", "padj", "padj_disp"]].head())
```

Pass `strata_key="cell_type"` for pre-annotated cell types, or `block="patient_id"` for paired and repeated-measures designs. For bulk RNA-seq count matrices, call `isocline.bulk(...)`. On single-cell 1-df contrasts with at least 4 donors, `isocline.de` also populates `pval_disp` and `padj_disp` (returning `NaN` on bulk, `q > 1`, or `< 4` donors).

---

## Benchmark Summary (v1.0.0 vs v1.1.0)

Isocline v1.1.0 hardens zero-point identifiability, heteroscedastic and longitudinal calibration, per-gene/per-stratum null p-values, per-donor amplification-free dispersion testing, and megascale CPU/RAM scaling under one unified zero-tuning-knob statistical core, while introducing `isocline.meta_de` for disjoint-vocabulary cross-study meta-analysis. All values below are from matched same-host 16-vCPU CPU-vs-CPU runs (`v1.0.0` vs `v1.1.0`, fresh subprocesses).

### v1.1.0 Calibration, Accuracy, Speed & Scaling (Same-Host v1.0.0 vs v1.1.0)

| Benchmark | v1.0.0 | v1.1.0 | Notes |
|---|---:|---:|---|
| Backed gzip CSR 1.1M x 20k clean wall (s) / peak RSS (MiB) | 31.876 / 983.47 | 11.944 / 2935.06 | 16-vCPU Spot; 2.67x faster parallel HDF5 chunk-slice |
| Backed gzip CSR 350k x 16k wall (s) / peak RSS (MiB) | 11.328 / 808.35 | 6.354 / 1194.90 | 16-vCPU Spot; 1.78x faster, 0.0 parity |
| In-memory CSR 2.0M x 25k x 500d (K=50, p=8) wall (s) / peak RSS (MiB) | 297.406 / 8645.2 | 177.963 / 6807.6 | 16-vCPU Spot; 1.67x faster & -1838 MiB RAM |
| In-memory CSR 300k x 25k x 120d (K=35, p=10) wall (s) / peak RSS (MiB) | 71.142 / 2819.3 | 50.823 / 2574.4 | 16-vCPU Spot; 1.40x faster & -245 MiB RAM |
| In-memory CSR 1.0M x 25k x 120d (auto, K=14) wall (s) / peak RSS (MiB) | 15.10 / 6619.0 | 21.09 / 6599.9 | 16-vCPU Spot; -19 MiB RAM, CR2 + exact p_own |
| In-memory CSR 300k x 25k x 250d (stratakey, K=35) wall (s) / peak RSS (MiB) | 54.24 / 4310.0 | 50.58 / 3968.5 | 16-vCPU Spot; 1.07x faster & -342 MiB RAM |
| In-memory CSR 300k x 25k x 250d (auto, K=35) wall (s) / peak RSS (MiB) | 61.79 / 4361.3 | 56.56 / 4161.4 | 16-vCPU Spot; 1.09x faster & -200 MiB RAM |
| Kong IBD auto wall (s) | 11.23 | 13.54 | 16-vCPU Spot; CR2 + exact per-gene omnibus null |
| Multi-donor 5-cohort mean pval / pvalglobal AUCC@500 vs edgeR-QLF | 0.4467 / 0.4845 | 0.5079 / 0.5845 | +6.12 pp pval & +10.00 pp pval_global across 5/5 cohorts |
| Kong / Wilk / TMS / Haber AUCC@500 vs edgeR-QLF | 0.1419 / 0.2698 / 0.5451 / 0.5059 | 0.2686 / 0.3684 / 0.6139 / 0.5188 | All 4/4 cohorts improved vs v1.0.0 |
| Airway paired (block=cell / cell + dex) / unblocked discoveries | 4482 / 4482 / 1873 | 4102 / 4102 / 1402 | Exact block == formula parity |
| Schurch 12v12 TPR at 5% FDR / FDP / AUCC@500 | 0.7805 / 0.0289 / 0.8405 | 0.7876 / 0.0308 / 0.8422 | 48-vs-48 yeast bulk RNA-seq reference |
| Muscat raw AUPRC / binary 0/1 AUPRC / DB union TPR | 0.9326 / 0.9032 / 0.5517 | 0.9410 / 0.9081 / 0.4310 | Higher AUPRC; CR2 + unpooled p_own on D=6 |
| Rare 1%-niche 4x / 2.8x TPR | 0.9778 / 0.7222 | 0.9778 / 0.7444 | +2.22 pp TPR at 2.8x rare niche |
| Tight minority DE (5 scenarios, 25 seeds) min AUROC / max FDP | 0.0207 / 0.913 | 1.0000 / 0.039 | Rousseeuw-Leroy majority-null zero |
| Heteroscedastic arms & skewed covariates null (9 shapes, 45 seeds) max FP (%) | 42.1 | 0.1 | Bell-McCaffrey CR2 + Smyth upper-half chi2 EB |
| High-expression null p<0.05 (%) / K=20 stratum pval BH FDP (%) | 78.0 / 55.2 | 5.0 / 4.5 | Exact unpooled p_own + per-gene omnibus |
| Raw UMI inverse-burst disp AUROC / global 100% DD TPR (%) | 0.1440 / 91.4 | 0.9996 / 100.0 | Per-donor PGF+BF+intercept copies (bimodal 0.9677, ZIP 0.9947) |
| Paired crossover interaction TPR (%) / longitudinal covariate null FP (%) | 0.0 / 46.0 | 97.6 / 0.2 | Within-block interaction + replicate CR2 clustering |
| Kong 5x depth raw / binary auto / missing-stromal 20-seed mean FP | 0 / 0 / 27.25 | 0 / 0 / 0.90 | 11/11 Kong 5x depth nulls = 0; 30x lower stromal FP |
| TMS 5-perm mean / pvalglobal mean / Schurch WT5 max FP | 186.8 / 142.2 / 16 | 91.8 / 0.2 / 9 | All 3 real permutation nulls lowered |
| Pancreas 28 2v6 null (mean / worst / pglob worst FP) | 15.00 / 191 / 91 | 0.68 / 8 / 6 | 24x lower worst FP (191 -> 8) |
| Pancreas 4v4 12-split blocked null (mean / worst FP) | 30.67 / 114 | 0.00 / 0 | Zero false calls across all 12 splits |
| Blocked Pancreas seed-3 stratakey total / worst FP (28 splits) | 91 / 88 | 10 / 5 | 9x lower total FP (91 -> 10) |
| Extreme one-sided DE asymmetry 40% / 45% FDP | 0.0373 / 0.0557 | 0.0350 / 0.0497 | Both asymmetric stress tests improved |
| 1.0M planted-DE untouched disp / 120d unequal-cell gamma / 100k backed hi500 wall (s) | 0 / 2 / 7.372 | 0 / 0 / 12.896 | 0 disp FPs at 1.0M; >255 uint8 fallback tracked for v1.2.0 |

---

## Benchmark Summary (v0.11.0 vs v1.0.0)

Isocline v1.0.0 replaces the multi-stage heuristic pipeline with one unified convex log-normal-Poisson empirical-Bayes core (`9/11` legacy constant cliffs retired) powered by an 8-lane SIMD C++/OpenMP engine, exact likelihood-ratio sparse-arm zero-point estimation, and LAD Fano-intercept amplification with free-intercept background-offset spread testing. All values below are from matched same-host 16-vCPU CPU-vs-CPU runs (`v0.11.0` vs `v1.0.0`, fresh subprocesses; `n = 1` on backed 1.1M/100k/50k, `n = 2` on backed 350k, `n = 3` alternating on in-memory megascale and Kong auto, `n = 5` alternating on Airway, paired-block, and mixed-model bulk).

### v1.0.0 Speed, Scaling, Accuracy & Null Calibration (Same-Host v0.11.0 vs v1.0.0)

| Benchmark | v0.11.0 | v1.0.0 |
|---|---:|---:|
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) wall (s) | 56.47 | 20.52 |
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) peak RSS (MiB) | 6857.9 | 6578.2 |
| In-memory CSR 300k x 25k x 250d (`strata_key`, K=35) wall (s) | 213.03 | 62.71 |
| In-memory CSR 300k x 25k x 250d (`strata_key`, K=35) peak RSS (MiB) | 4624.1 | 4315.0 |
| In-memory CSR 300k x 25k x 250d (`auto`, K=35) wall (s) | 203.77 | 72.26 |
| In-memory CSR 200k x 20k x 40d (`strata_key` / `auto`, K=10) wall (s) | 8.79 / 11.73 | 3.95 / 6.42 |
| In-memory CSR 45k x 20k (8 states) wall (s) | 14.12 | 4.42 |
| Kong IBD `auto` wall (s) | 16.20 | 9.01 |
| Airway paired bulk (`block=cell`) wall (s) | 5.61 | 0.76 |
| Paired block 40d x 15k bulk wall (s) | 2.49 | 1.12 |
| Mixed-model 6w x 15k bulk wall (s) / peak RSS (MB) | 3.74 / 420.2 | 4.94 / 312.5 |
| Backed gzip CSR 1.1M x 20k clean wall (s) / peak RSS (MiB) | 35.03 / 1024.1 | 25.98 / 871.5 |
| Backed gzip CSR 350k x 16k wall (s) / peak RSS (MiB) | 17.64 / 860.4 | 9.92 / 816.8 |
| Backed gzip CSC 50k x 10k wall (s) | 5.59 | 3.62 |
| TMS aging muscle AUCC@500 vs edgeR-QLF / discoveries | 0.2032 / 408 | 0.5451 / 1135 |
| TMS 3-age multi-group discoveries (q=2) | 137 | 715 |
| Airway paired bulk (`block=cell` / `~ cell + dex`) discoveries | 3210 / 3319 | 4482 / 4482 |
| Airway unblocked bulk discoveries | 1141 | 1873 |
| Schurch 12v12 AUROC / AUCC@500 | 0.9183 / 0.8381 | 0.9275 / 0.8405 |
| Schurch 12v12 TPR at 5% FDR / FDP | 0.7301 / 0.0188 | 0.7805 / 0.0289 |
| Real Schurch 1v6 / 2v2 small-arm confirmed TPs (10 splits, mean) | 19.6 / 820.9 | 926.9 / 1206.2 |
| Muscat raw TPR / union TPR / DB union TPR (0.0000 FDP) | 0.6167 / 0.6633 / 0.4655 | 0.6333 / 0.7000 / 0.5517 |
| Muscat binary 0/1 AUPRC / TPR at 0.0000 FDP | 0.8941 / 0.5033 | 0.9032 / 0.5267 |
| Rare 1%-niche 4x / 2.8x TPR | 0.8944 / 0.6333 | 0.9778 / 0.7222 |
| Kang 1-pair partially paired (`auto` / `strata_key` / `none`) calls | 620 / 1156 / 589 | 1638 / 1400 / 1218 |
| Kong 5x depth binary 0/1 (`auto` / `strata_key` / `none` / `lfsr` FP) | 18 / 676 / 2070 / 911 | 0 / 0 / 0 / 0 |
| Kong missing-stromal 5x 20-seed null (mean / worst FP) | 43.20 / 576 | 27.25 / 241 |
| Pancreas 4v4 12-split blocked null (mean / worst FP) | 13.50 / 22 | 30.67 / 114 |
| Unseen 21 Pancreas 2v6 blocked null (median / worst / lfsr FP) | 0.0 / 37 / 0 | 0.0 / 111 / 54 |
| Pancreas 28 2v6 null (mean / worst FP) | 2.71 / 39 | 15.00 / 191 |
| Schurch WT5 6v6 null worst FP / Kong 10-perm mean FP / TMS 5-perm mean FP | 0 / 7.9 / 3.0 | 16 / 22.9 / 186.8 |
| Extreme one-sided DE asymmetry 40% / 45% FDP | 0.0315 / 0.0354 | 0.0373 / 0.0557 |
| Kong / Wilk / Haber AUCC@500 vs edgeR-QLF | 0.2393 / 0.3974 / 0.6190 | 0.1419 / 0.2698 / 0.5059 |
| Blocked Pancreas seed-3 `strata_key` total FP (28 splits) | 140 | 91 |
| Pancreas 4-age reference-level max dpval (`auto` / `strata_key`) | 0.000000 / 0.000446 | 0.000000 / 0.000000 |
| Heavy-tailed t3 1v6 / outlier D=6 / outlier D=12 FWER runs | 2 / 0 / 5 | 0 / 0 / 0 |
| Asymmetric PCR spread null / twin FP (1.0 vs 2.64x) | 1182 / 1066 | 0 / 2 |
| 1.0M-cell planted-DE untouched dispersion FP / 120d unequal-cell gamma FP | 0 / 0 | 0 / 0 |
| Sparse-arm null 20x1500 total FP (of 30,000 tests) | 0 | 0 |

### Prior Release Summary (v0.10.0 vs v0.11.0)

Isocline v0.11.0 ports empirical-Bayes moderation (`smyth_phipson_eb`), Stage-B mode refinement and jackknife, residual kurtosis and effective gene count (`signal_free_kurtosis_and_geff`), adaptive shrinkage SQUAREM, zero-copy `Da > 32` star gauge sums, and row-major joint stratum CR2 inference to 13 portable OpenMP C++ kernels, and synchronizes direct HDF5 chunk reads under `h5py._objects.phil`. Every row below was measured side-by-side in fresh isolated OS subprocesses on identical 16-vCPU hosts against live v0.10.0 (`n = 3` to `5` alternating runs for in-memory timing and `VmHWM` peak RSS; `n = 1` paired runs for the four backed HDF5 streaming rows, `n = 2` on 350k).

### v0.11.0 In-Memory Multi-Core Acceleration, Backed Streaming & Parity (Same-Host v0.10.0 vs v0.11.0)

| Benchmark | v0.10.0 | v0.11.0 |
|---|---:|---:|
| In-memory CSR 200k x 20k x 40d (`strata_key`, K=10) wall (s) | 17.15 | 8.74 |
| In-memory CSR 200k x 20k x 40d (`auto`, K=10) wall (s) | 19.39 | 11.61 |
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) wall (s) | 71.08 | 56.01 |
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) peak RSS (MiB) | 6878.8 | 6866.0 |
| In-memory CSR 300k x 25k x 250d (`strata_key`, K=35) wall (s) | 292.25 | 210.28 |
| In-memory CSR 300k x 25k x 250d (`auto`, K=35) wall (s) | 273.25 | 204.45 |
| Kong IBD auto wall (s) | 24.48 | 16.21 |
| In-memory CSR 45k x 20k (8 states) wall (s) | 16.99 | 14.07 |
| Airway paired bulk (`block=cell`) wall (s) | 5.91 | 5.67 |
| Airway paired bulk (`block=cell`) peak RSS (MiB) | 299.2 | 289.5 |
| Backed gzip CSR 1.1M x 20k clean wall (s) | 31.37 | 30.11 |
| Backed gzip CSR 350k x 16k wall (s) | 19.11 | 17.54 |
| Backed gzip CSC 50k x 10k wall (s) | 6.29 | 5.54 |
| Backed gzip CSR 100k x 10k (1 empty row, max 500) wall (s) | 8.24 | 7.02 |
| Kong IBD AUCC@500 vs edgeR-QLF pseudobulk | 0.2393 | 0.2393 |
| Multi-donor 5-cohort mean AUCC@500 vs edgeR-QLF | 0.4534 | 0.4534 |
| Airway paired bulk (`block=cell` / `~ cell + dex`) discoveries | 3210 / 3319 | 3210 / 3319 |
| Squair-5 AUCC@500 (Spearman) | 0.2651 (0.4918) | 0.2651 (0.4918) |
| Schurch 12v12 TPR at 5% FDR (FDP) | 0.7301 (0.0188) | 0.7301 (0.0188) |
| Muscat raw TPR at 5% FDR (FDP 0.0000) | 0.6167 | 0.6167 |
| Pancreas 4-age reference-level max dpval (`auto`) | 0.000000 | 0.000000 |
| Pancreas 4-age reference-level max dpval (`strata_key`) | 0.000483 | 0.000446 |
| Kong missing-stromal 5x 20-seed null (mean / worst FP) | 43.20 / 576 | 43.20 / 576 |
| Pancreas 28 2v6 null (mean / worst FP) | 2.71 / 39 | 2.71 / 39 |
| Pancreas 4v4 12-split blocked null (mean / worst / lfsr FP) | 13.50 / 22 / 0 | 13.50 / 22 / 0 |
| Unseen 21 Pancreas 2v6 blocked null (median / worst / lfsr FP) | 0.0 / 37 / 0 | 0.0 / 37 / 0 |

Across all 11 tested real scRNA and bulk cohorts and all 5 null classes, v0.11.0 is numerically equivalent with 0 changed calls (within `1.71e-10` on Kang `strata_key` + `block` and within `3.48e-4` on ill-conditioned Pancreas 4-age `strata_key`, where reference-level drift improved from 0.000483 to 0.000446) and leaves all 11 open empirical constants unchanged (8/17 bit-exact output digests on 1.1M backed CSR). On 1.1M x 20k backed gzip CSR with an empty cell and a housekeeping count of 500, v0.11.0 completes in 54.80 s at 1,003.7 MiB peak RSS (`K=4`, 21 calls).

### Prior Release Summary (v0.9.1 vs v0.10.0)

Isocline v0.10.0 added backed HDF5 sparse row-window streaming (`RowWindows`), a lazy exact branch-and-bound QDA tournament (`K >= 3`, bounded 256 MiB scratch), 3-pass bucketed radix sorting, unique-df lookup deduplication, and observation-level reference-level-invariant `s_arm_inv` (delivering 17.1x speedup and 6.7x lower peak RAM on 1.1M x 20k backed gzip CSR and 193.7x speedup on 50k x 10k backed gzip CSC with 100% bit-exact parity).

### Prior Release Summary (v0.9.0 vs v0.9.1)

Isocline v0.9.1 upgraded multi-state `basis="auto"` p-value combination from Bonferroni to **unweighted Simes across all supported states (valid under PRDS)** while preserving `strata_key=`'s unweighted Simes combination of donor-clustered `pval_global` and per-type p-values, replaced the small-df `nu/(nu-2)` Stage-B VIF pole with smooth `(nu+2)/nu` (recovering +469 paired Airway calls under `~ cell + dex`, 91% of which are independently supported by paired PyDESeq2), added cancellation-free `expm1`/`log1p` Firth `delta_D`, tightened Stage-B EM stopping tolerances, and eliminated nested OpenMP thread spawning inside Windows mixed-model workers. Every row below was measured side-by-side in paired fresh OS subprocesses against live v0.9.0 on identical inputs.

### v0.9.1 Accuracy, Power & Null Calibration (Paired Fresh-Process v0.9.0 vs v0.9.1)

| Benchmark | v0.9.0 | v0.9.1 |
|---|---:|---:|
| Airway paired bulk (`block=cell`) discoveries | 2741 | 3210 |
| Airway paired bulk (`~ cell + dex`) discoveries | 2845 | 3319 |
| Blocked Pancreas seed-3 `strata_key` total FP (28 splits) | 140 | 140 |
| Blocked Pancreas seed-3 `strata_key` worst FP (28 splits) | 80 | 80 |
| TMS aging muscle `strata_key` discoveries | 1793 | 1795 |
| Wilk COVID `strata_key` discoveries | 937 | 939 |
| Kang `strata_key` (`~ stim + replicate` / `block=`) discoveries | 3681 / 4452 | 3682 / 4459 |
| Kong IBD `strata_key` discoveries | 270 | 270 |
| Kong IBD AUCC@500 vs pseudobulk | 0.2402 | 0.2407 |
| Kong IBD discoveries | 191 | 208 |
| Wilk COVID AUCC@500 vs pseudobulk | 0.3882 | 0.3900 |
| TMS aging muscle discoveries | 378 | 408 |
| TMS 3-age multi-group discoveries (q=2) | 133 | 137 |
| Muscat raw AUPRC (TPR 0.6167 at 0 FDP) | 0.9383 | 0.9359 |
| Muscat binary 0/1 TPR at 5% FDR | 0.4967 | 0.5033 |
| Rare 1%-niche 4x / 2.8x TPR (0-1 FP) | 0.8667 / 0.6000 | 0.8667 / 0.6000 |
| Unseen 21 Pancreas 2v6 splits worst FP | 37 | 37 |
| Kong 5x depth binary 0/1 auto (mean / lfsr FP) | 18 / 911 | 18 / 911 |
| TMS frozen 5-perm null (mean FP) | 3.00 | 3.00 |
| Schurch 12v12 TPR at 5% FDR | 0.7301 | 0.7301 |
| Squair-5 AUCC@500 | 0.2654 | 0.2651 |

### v0.9.0 Systems, Memory & Parity (Paired Fresh-Process v0.8.1 vs v0.9.0)

Isocline v0.9.0 was a **100% bitwise-exact native systems, memory, and portability release** over v0.8.1 (timing and memory rows below ran alternating 3x in fresh OS subprocesses with `VmHWM` peak RSS; High-p 50d x 60cov rejection ran 1x per version).

| Benchmark | v0.8.1 | v0.9.0 |
|---|---:|---:|
| 1M x 20k log1p count recovery wall (s) | 55.40 | 0.97 |
| 1M x 20k normalize_total recovery wall (s) | 57.48 | 0.76 |
| 200d x 20ct x 10k strata_key peak RSS (MB) | 3009.7 | 916.9 |
| 200d x 20ct x 10k strata_key wall (s) | 64.19 | 59.01 |
| 15k-gene 120x30 mixed model 6w wall (s) | 41.51 | 8.60 |
| 15k-gene 120x30 mixed model 1w wall (s) | 49.47 | 24.77 |
| 15k-gene 120x30 mixed model 1w peak RSS (MB) | 795.1 | 534.6 |
| 1M x 20k binary streaming peak RSS (MB) | 796.7 | 601.2 |
| 1M x 300g (20 nnz/cell) raw auto wall (s) | 2.16 | 1.98 |
| High-p 50d x 60cov unblocked rejection (ms) | 32844.2 | 1.77 |
| Squair-5 AUCC@500 | 0.2654 | 0.2654 |
| Schurch 12v12 TPR at 5% FDR | 0.7301 | 0.7301 |
| TMS aging muscle discoveries | 378 | 378 |
| TMS 3-age multi-group discoveries (q=2) | 133 | 133 |
| Kong 5x depth binary 0/1 auto (mean / lfsr FP) | 18 / 911 | 18 / 911 |
| Pancreas 28 2v6 (mean / worst FP) | 2.68 / 39 | 2.68 / 39 |

**Multi-core mixed-model note:** The 4.83x multi-core mixed-model (`block=`) speedup uses `OPENBLAS_NUM_THREADS=1` with `threadpoolctl` installed and OpenMP enabled; single-worker Linux runs stay serial without mutating global BLAS state and gain 2.00x speed with -260.5 MB lower peak RSS (macOS and non-OpenMP wheels run serial without OpenMP).

**Comparison against `dreampy` (v0.2.1):** On matched v0.8.0/v0.9.0 runs, Isocline beats `dreampy` on Squair-5 (0.2654 vs 0.2417 AUCC@500; 0.4918 vs 0.4722 Spearman), SEQC 613 (0.9273 vs 0.9190 AUROC; 2.0x higher top-200 AUCC), 40–45% asymmetric shifts (2.7% / 1.9% vs 38.5% / 46.7% FDP), and matched 10-seed High-ICC repeated measures (0/10 vs 2/10 runs >0, >18x faster), while `dreampy` achieves higher Schurch 12v12 recall (0.8012 vs 0.7301) at the cost of compositional-shift blowups.

### Prior Release History (v0.7.0 vs v0.8.0)

All v0.8.0 numbers below were measured from one compiled release wheel against v0.7.0 on identical inputs and paired runs. Every table cell matches the release metrics file.

### v0.8.0 Core Upgrades (Paired v0.7.0 vs v0.8.0)

Isocline v0.8.0 upgrades Stage-B compositional alignment to weighted signed VIF plus an O(D*G) 1-step Newton leave-one-donor/block-out jackknife, accelerates empirical-Bayes shrinkage with BLAS-dgemv SQUAREM, and hardens repeated-measures and non-raw inputs across in-memory and `backed="r"` matrices.

| Benchmark | v0.7.0 | v0.8.0 |
|---|---:|---:|
| Squair-5 AUCC@500 | 0.2519 | 0.2654 |
| Squair-5 LFC Spearman | 0.4758 | 0.4918 |
| Schurch 12v12 TPR at 5% FDR | 0.4396 | 0.7301 |
| Schurch 12v12 AUCC@500 | 0.7420 | 0.8381 |
| Schurch 12v12 wall time (s) | 7.82 | 3.95 |
| SEQC 613 TaqMan AUROC | 0.9405 | 0.9273 |
| SEQC 613 top-200 AUCC | 0.7911 | 0.6654 |
| SEQC 613 FDP at 5% FDR | 0.0632 | 0.0939 |
| SEQC 613 wall time (s) | 17.99 | 6.10 |
| Airway paired wall time (s) | 28.53 | 8.61 |
| 1M x 300 sparse raw auto wall (s) | 18.07 | 16.18 |
| Kang PBMC IFN-beta discoveries | 3781 | 3258 |
| Haber gut Salmonella discoveries | 707 | 697 |
| Muscat raw TPR at 5% FDR | 0.5900 | 0.6167 |
| Muscat binary 0/1 AUPRC | 0.8759 | 0.8930 |
| Muscat binary 0/1 TPR at 5% FDR | 0.4533 | 0.4967 |
| TMS aging muscle discoveries | 147 | 378 |
| Kong 5x depth raw (mean / disp FP) | 0 / 0 | 0 / 0 |
| Kong 5x depth normalized 1e4 (mean / disp FP) | 35 / 9037 | 0 / 0 |
| Kong 5x depth log1p(norm1e4) (mean / disp FP) | 360 / 11638 | 0 / 0 |
| Kong 5x depth binary 0/1 auto (mean / disp FP) | 1318 / 2438 | 18 / 0 |
| Kong 5x depth binary 0/1 auto global FP | 112 | 65 |
| Kong 5x depth binary 0/1 strata key (mean / disp FP) | 1805 / 5804 | 675 / 0 |
| High-ICC r=0.999 with covariate (runs >0 / p below 0.05 share) | 10 / 0.2915 | 0 / 0.0145 |
| Pancreas 28 2v6 (mean / worst FP) | 4.75 / 78 | 2.68 / 39 |
| Kong Stromal 20-seed drop-out (mean FP) | 53.45 | 43.15 |

**Non-raw input scope and boundaries:** Raw integer UMI counts remain the recommended input. Exact cell-level UMI recovery applies only when 100% of all non-empty cells satisfy exact integer-step scaling (`normalize_total(S) + log1p`, `log1p(raw_counts)`, or unlogged `normalize_total(S)` in float32 up to ~3e5 counts/gene); length-normalized `TPM`/`FPKM`, `log2(x+1)`, mixed UMI+TPM matrices, and subsetted normalized matrices are left unmodified and receive `NaN` for `pval_disp`/`padj_disp`. On strictly binary `0/1` matrices with heterogeneous cell types, pass `basis="auto"` or `strata_key=` rather than unstratified `basis=None` so pooled PAVA depth exposures condition on cell state.

### Historical Baseline (v0.6.1 vs v0.7.0)


All v0.7.0 numbers below were measured from one compiled release wheel against live main (v0.6.1 + PR #10) on identical inputs, with the runtimes below paired in the same container (except the shrinkage step). Every table cell is generated programmatically from the release metrics file.

### Core Accuracy & Real-Data Calibration

| Benchmark | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| SEQC MAQC-III TaqMan AUROC | 0.9406 | 0.9405 | Parity (FDP 0.0632) |
| SEQC MAQC-III AUCC@200 | 0.7910 | 0.7911 | Parity on bulk RNA-seq |
| Schurch 12v12 TPR (T00) | 0.4396 | 0.4396 | AUPRC 0.9036, WT50 max 0 |
| Squair-5 mean AUCC@500 | 0.2521 | 0.2519 | Parity (edgeR-LRT 0.277) |
| muscat ptype=0.20 AUPRC | 0.9405 | 0.9404 | AUCC@200 1.0000, FDP 0.0000 |
| muscat ptype=0.20 mean TPR | 0.5900 | 0.5900 | Parity at zero false discoveries |
| muscat ptype=0.20 DB TPR (mean + disp) | 0.2167 | 0.4500 | 2.08x per gene-by-cell-type (n=60; 20.7% to 43.1% per-gene, 0 FPs/191 calls) |
| muscat legacy (ptype=0) AUPRC | 0.9635 | 0.9634 | TPR 0.7067, DB 0.5636, FDP 0 |
| Haber Salmonella gut (sig genes) | 909 | 707 | 8/8 markers; PyDESeq2 prec 31.1% vs 25.0% |
| Kang IFN-beta PBMC (sig genes) | 3796 | 3729 | 12/12 canonical ISGs |
| Airway bulk RNA-seq (sig genes) | 3738 | 3738 | 8/8 qPCR markers |
| TMS aging muscle (sig genes) | 205 | 147 | 78/147 (53.1% v0.7.0); 236/378 (62.4% v0.8.1/v0.9.0); 253/408 (62.0% v0.9.1) |
| Kong IBD 12v6 (sig genes) | 854 | 810 | PyDESeq2 prec 92.7% vs 91.8% |
| Kong CD6 6v6 (sig genes) | 223 | 198 | PyDESeq2 prec 96.0% (190 supported) |
| TMS pancreas 10x state ARI | 0.8291 | 0.8448 | Higher state recovery (K=6) |

### Adversarial Nulls, Depth Shifts & Effect-Size Calibration

| Null / Stress Suite | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| TMS unconstrained 200 splits (mean / max) | 7.940 / 401 | 1.335 / 106 | 5.9x lower mean, 3.8x lower max |
| TMS pancreas 10x 28 unbalanced 2v6 nulls (mean / worst) | 10.86 / 132 | 4.75 / 78 | 0/28 above 100 FPs; 24/28 zero |
| TMS 5-perm mean (unstratified) | 5.20 | 2.20 | 2.4x reduction on Smart-seq2 |
| TMS balanced set A / B / C (mean FP) | 0.10 / 0.00 / 0.95 | 0.00 / 0.00 / 0.25 | Calibrated across all 60 balanced splits |
| TMS 5x depth 40-run auto (mean) | 0.075 | 0.000 | Zero pval_global false calls across 40 runs |
| Kong strata_key 9 perms (omni / global >0) | 2 / 6 | 0 / 0 | Controls donor pseudoreplication on strata_key |
| Wilk strata_key 8 perms (omni / global >0) | 7 / 6 | 4 / 2 | 3x fewer global false calls across 19 cell types |
| Companion dispersion 109 real nulls (>0) | 0 | 0 | 4/349 all real splits: 1/24 stromal, 3/28 pancreas |
| Extreme heavy-tail 220 nulls (>0) | 1 | 0 | t3, t4, t2.5 3v3, and ZINB t3 3v3 all zero |
| High-ICC r=0.99 10-seed block null (no cov, >0) | 5 | 0 | 0/10 on ~ g alone (covariate caveat below) |
| 1-pair + 12 / 20 singles block null (mean) | 0.12 / 0.15 | 0.00 / 0.03 | 1p+6s bulk 0.28; SC strata_key 0.03 |
| Wilk+Kong 17 donor perms (n>0) | 0 | 1 | 1 borderline gene (padj 0.0465) across 17 runs |
| Synthetic 5x depth shift (FP) | 0 | 0 | Zero in both arm orientations |
| Kong 15k 3x / 5x / 20x depth | 0 / 0 / 0 | 0 / 1 / 0 | Symmetric single-gene hit (CYBA) at 5x |
| Kong 6k 50x / 500x burst+5x | 0 / 0 | 0 / 0 | Zero in both orientations |
| Kong 5x x missing stromal (12 seeds, mean) | 312.67 | 282.25 | Max cut 3105 to 2906 |
| Diffuse vs tight cloud null (20 / 10 mean) | 7.20 / 10.10 | 1.70 / 0.90 | 4.2x lower across all 20 seeds (11.2x on first 10) |
| Arm-exclusive 3.0 SD diffuse cloud null (mean) | 3.25 | 10.50 | Higher mean on 3.0 SD arm-exclusive diffuse clouds |
| Opposed-sign 3.0 SD D=24 / 48 (of 480) | 50 / 101 | 27 / 22 | 4.6x lower at D=48 (2.5 SD D=48: 129 to 82) |
| Shifted-null lfsr 0.5..5.0 SE (%) | 0.0 | 0.0 | Zero at all shifts up to 5 SE |
| ASH predictor unit invariance (max dlfsr) | 0.8383 | 0.0000 | 0.0 dyadic; 2.2e-16 across 31.5M yr units |

### Runtime & Peak Memory (Paired v0.6.1 vs v0.7.0, 8 to 16 CPU Cores)

| Workload | v0.6.1 | v0.7.0 | Speedup & Peak RSS (VmHWM) |
|---|---:|---:|---|
| Core evaluation pack (3x median) | 111.78 s | 144.51 s | 0.77x; 2719.3 to 2845.0 MB |
| Kang IFN-beta PBMC (3x median) | 9.98 s | 11.10 s | 0.90x; 1067.1 to 1069.2 MB |
| Kong IBD 12v6 (3x median) | 29.42 s | 30.99 s | 0.95x; 1757.0 to 1757.1 MB |
| Kong CD6 6v6 (3x median) | 13.81 s | 14.93 s | 0.92x; 1765.3 to 1763.8 MB |
| Kong CD6 backed h5ad (same container) | 185.10 s | 179.62 s | Single paired run; 1891.8 to 2107.5 MB |
| TMS 20 balanced splits suite (3x median) | 98.05 s | 102.26 s | 0.96x; 735.9 to 748.3 MB |
| Haber gut runtime (3x median) | 25.96 s | 26.02 s | 1.00x; 2034.9 to 2000.0 MB |
| muscat ptype=0.20 (5x median) | 0.46 s | 0.52 s | 0.88x; 342.5 to 342.6 MB |
| 1M x 20k K=8 Fixture 1 (8c) | 20.06 s | 20.38 s | 0.98x; 6139.0 to 6252.4 MB |
| 2M x 20k K=8 Fixture 1 (8c, 1B nnz) | 33.68 s | 31.28 s | 1.08x faster; 10124.6 to 10229.0 MB |
| 1M x 20k Fixture 2 (8c, K=63) | 197.04 s | 149.26 s | 1.32x faster; 6315.9 to 6355.1 MB |
| 2M x 20k structureless 1B nnz (8c) | 17.49 s | 20.30 s | 0.86x; 9545.0 to 9547.0 MB |
| 500k x 20k D=200 K=40 atlas (16c) | 122.28 s | 95.69 s | 1.28x faster; 10043.0 to 10047.0 MB |
| 1.0M x 20k D=100 K=30 atlas (16c) | 140.29 s | 88.06 s | 1.59x faster; 11277.1 to 11276.3 MB |

---

## Master Benchmark Plates

![Figure 4: Isocline v0.7.0 calibration, companion dispersion, scale invariance, and million-cell scaling](figures/fig4_v070_breakthroughs.png)

*Isocline v0.7.0 against v0.6.1. (A) False calls when there is no real difference. (B) Changes found by adding the companion dispersion test. (C) Stability to predictor units and agreement with PyDESeq2. (D) Run time and peak memory. Orange marks where v0.7.0 is worse.*

*Figures 1–3 below preserve the locked v0.1.1 baseline overview plates alongside the v0.7.0 master plate above; exact v0.7.0 vs v0.6.1 numbers are reported in the tables above and in `CHANGELOG.md`.*

![Figure 1: Donor-replicated calibration and null control](figures/fig1_calibration_and_closure.png)

![Figure 2: Biological discovery and depth/composition robustness](figures/fig2_continuous_isoclines_and_biology.png)

![Figure 3: Blind held-out accuracy and million-cell scaling](figures/fig3_blind_heldout_and_scaling.png)

---

## Known Limitations & Tradeoffs

- **Calibration-versus-call-count trade:** Post-EB kurtosis moderation cuts TMS unconstrained nulls 5.9x and pancreas 2v6 nulls 2.3x, while trimming borderline calls on Haber (909 to 707, +6.1 pp precision), Kong IBD (854 to 810, +0.9 pp), Kong CD6 (223 to 198), and aging muscle (205 to 147).
- **Incumbent bulk & asymmetric-shift tradeoffs:** On Squair-5, v0.8.0 reaches AUCC@500 0.2654 (Spearman 0.4918, ahead of PyDESeq2 0.2636 / 0.4882) vs edgeR-LRT 0.277; on Schurch 12v12 yeast, T00 TPR reaches 0.7301 at 0.0188 FDP (zero WT5 false calls) vs ~0.80 at 0.023 FDP for DESeq2.
- **Symmetric Stage-B EM tradeoffs:** Symmetric Stage-B trades SEQC top-200 AUCC (0.7911 to 0.6654) and FDP (0.0632 to 0.0939), extreme 80% small-varied one-sided UP shifts (27% vs 5% null p below 0.05), 1 of 60 random 6v6 WT yeast splits (887 calls vs 0), and slightly lower gut PyDESeq2 overlap.
- **Single-donor-arm & binary-depth tradeoffs:** `max(1, 2/D_eff)^2` halves Pancreas 2v6 nulls (4.75/78 to 2.68/39) while lowering 1v6 power at SD 0.4 (2/100 vs 94/100; 1v6 at SD 0.15 and 2v6 at SD 0.4 stay 99-100/100; same under `block=`). On 5x binary depth shifts, isotonic exposure holds nulls near zero at lower recall (0-2/40 planted vs 36-40 raw; 250 calls & 12/12 ISGs on thinned Kang).
- **Companion dispersion scope & union FDR:** `pval_disp`/`padj_disp` return `NaN` on bulk, `q > 1`, `< 4` donors (or `< 4` blocks), or between-block `block=` contrasts with within-block covariates, and unioning two 5% tests omits joint FWER control (0 FPs in 191 `muscat` calls; 4/349 real null splits and 1 on the 32k disc).
- **Dispersion mean-shift coupling:** On equal-CV2 simulations with strong 4x mean shifts at 12v12 donors, mean-variance coupling triggers ~2.5 false dispersion calls out of 119 shifted genes in 15/20 runs (0–1/20 at 6v6).
- **High-ICC & repeated-measures `block=` calibration:** v0.8.0 eliminates high-ICC (`r ~ 0.999`) repeated-measures false calls with covariates (`0/30` across `~ g`, `~ g + batch`, and `~ g + ph`) and cuts Pancreas 2v6 seed-3 `de(..., block=)` `auto` false calls 814x (1,628 to 2; `lfsr` 0 vs blank in v0.7.0).
- **Unseen `de(..., block=)` 2v6 splits:** Across 21 unseen Pancreas split seeds (50–70), `~ g` on `24-M-60 + 30-M-4` gives median 0 (worst 37, 8/21 in 30–37 vs worst 15 in v0.7.0; 0/21 `lfsr`) and `21-F-54 + 24-M-60` drops worst 551 to 19 (0/21 above 20); `~ g + weight` gives median 0 (worst 17 and 1, 0/21 above 20 vs 589 in v0.7.0).
- **Repeated-measures 4v4 `lfsr` & `strata_key` tails:** On 12 splits of one 4v4 pancreas pair (`18-F-50, 18-M-52, 21-F-55, 30-M-4`), 10/12 splits give 0 `auto` `lfsr` calls while 2/12 give 111 and 197 in v0.9.1 (87 and 167 in v0.9.0; down from 457 and 575 without the LRT SE floor). On blocked Pancreas seed-3 `strata_key=` (28 splits), v0.9.1 matches v0.9.0 (140 total, worst 80) while preserving `strata_key=` shared-effect power across all labelled cohorts. Under the `(nu + 2) / nu` small-df VIF factor, simulated 4-pair nulls with one strong shared factor rise from 2 to 5 of 150 runs with a false call.
- **Planted-effect `bulk(block=)` power vs FDR:** On seeds 9001–9004 (muscle) and 9001–9002 (gut), v0.8.0 finds 2,252 vs 2,708 on muscle (ahead of 1-sample-per-donor 2,111 at 1.0% FDP; FDP 2.55% vs 5.38%) and 1,814 vs 2,125 on gut (vs 1-sample-per-donor 2,398 at 1.4%; FDP 0.49% vs 2.43%); bulk `1 pair + 6 singles` stays at mean 0.28.
- **`strata_key=` global tail & explicit-`basis` splits:** On 6 fresh gut shuffles with `strata_key=`, `padj` gave 0/6 false calls while unadjusted `pval_global` gave 25 calls in 1/6. On explicit `basis=`, the 2-GMM BIC split can also subdivide heavy-tailed or non-Gaussian clouds while keeping null DE calls at zero.
- **Other nonzero real-data nulls:** Annotated-type TMS 5-perm drops 120.8 to 92.6 (worst split 463); Wilk 3x depth stays at 5 calls; Kong 6k 20x depth stays at 1; default-path `pval_global` calls occur in 25/125 unrestricted TMS shuffles (326 total, max 137 vs 11/125 and 22 total in v0.7.0) and 9/28 pancreas 2v6 splits (max 80 in v0.9.1, 79 in v0.9.0 vs 7/28 max 27 in v0.7.0).
- **Single-gene & shallow-donor edge nulls:** Across 17 Wilk+Kong perms, 1 borderline gene crosses 0.05 (ENSG00000262372, padj 0.0465); Kong 15k 5x calls CYBA symmetrically; the 3 main non-zero pancreas 2v6 splits pair one 2,133-cell donor with a 51–135-cell donor (1–3 cells in a stratum).
- **Missing stromal & small-cohort tails:** On Kong 5x depth with stromal cells deleted from controls (20 original seeds), mean FP is 43.20 (worst 576) in v0.9.1 vs 43.15 (worst 575) in v0.9.0; on Wilk 3v3 healthy splits, one subgroup split calls 103 genes while 9/10 sit at 0 to 2.
- **Diffuse & opposed-sign clouds:** Across 20 diffuse-vs-tight seeds false calls drop 4.2x (7.20 to 1.70), and D=48 opposed-sign errors drop 4.6x at 3.0 SD (101 to 22); however, 3.0 SD arm-exclusive diffuse clouds rise (3.25 to 10.50), D=12 opposed-sign rises (8 to 13), and 2.0 SD remains open.
- **Honest v1.1.0 tradeoffs:** Removing cross-gene pooling in `pval`/`stratum_pval` and adding protective CR2 variance calibration eliminates severe heteroscedastic, longitudinal, and cross-stratum false-call inflation while preserving `0` false calls across all `11/11` `Kong 5x` depth nulls, cutting `Kong 10-perm` (`22.9 -> 4.9`), `Kong missing-stromal` (`27.25 -> 0.90`), `Pancreas 28` worst split (`191 -> 8`), and `Pancreas 4v4` (`30.67/114 -> 0.0/0`), and keeping `w4b` asymmetric PCR at `0`; mild expected tradeoffs under exact unpooled `p_own` and CR2 include `t_3 1v6` heavy-tailed FWER (`0/30 -> 6/30`, mean `0.27` FP/run; Gaussian `1v6` stays `0/30`), `t_3` outlier `D=12` (`0/15 -> 1/15`; `t_3` log-dose `D=12` improves `3/15 -> 2/15`), `real_airway_2v2_6` mean calls (`1,928.33 -> 1,344.83`), `real_schurch_1v6_10` mean TP (`926.9 -> 924.8`; `2v2` improves `1,206.2 -> 1,225.2`), `Muscat raw DB union TPR` (`0.5517 -> 0.4310`, while `AUPRC` rises `0.9326 -> 0.9410`), `Airway` discoveries (`4,482 -> 4,102` paired, `1,873 -> 1,402` unblocked), `Schurch` AUROC (`0.9275 -> 0.9239`, while TPR rises `0.7805 -> 0.7876` and `AUCC@500` rises `0.8405 -> 0.8422`), `mixed_6w` bulk peak RSS (`308.25 -> 694.83 MiB`, `2.25x`), modest wall overhead on `Kong auto` (`11.23 -> 13.54 s`) and `200k`/`1.0M` (`15.10 -> 21.09 s`, while high-`D`/high-`p` megascale `300k x 250d`, `300k p=10`, and `2M x 500d p=8` run `1.07x–1.67x` faster at `-200` to `-1,838 MiB` lower RAM), and headroom-gated backed streaming speeding up `1.1M` (`2.67x`) and `350k` (`1.78x`) at higher working RAM (`2935` / `1195 MiB`) while the `100k` overflow (`>255`) backed fallback runs slower (`7.372 -> 12.896 s`, `4012 MiB` peak RSS).
- **Honest v1.0.0 tradeoffs & `basis="auto"` scope:** `basis="auto"` discovers discrete expression-gap states directly from the raw count matrix; pass `basis="X_pca"` (or another continuous embedding) when resolving gapless opposing continuous trajectories or condition-shifted rare populations without shared non-DE markers. Venter's shortest-interval mode initializer keeps extreme one-sided DE asymmetry calibrated through 45% (`3.73%` FDP at 40%, `5.57%` FDP at 45%; unsupervised centering remains unidentifiable past 50%). Under `t_3` heavy-tailed log-dose covariates at small sample sizes (`D = 6`), `2/15` runs show false calls (`0/15` on outlier covariates, `0/30` on `t_3 1v6`, and `3/15` vs `6/15` at `D = 12`). Honest tradeoffs versus `v0.11.0` on `Pancreas Unseen 21` (median `0.0`, worst `37 -> 111`), `Pancreas 4v4` (`13.50 -> 30.67`), `TMS` 5-perm (`3.0 -> 186.8`), `Kong` 10-perm (`7.9 -> 22.9`), `Schurch WT5` (`0 -> 16`), `mixed_6w` wall time (`3.74s -> 4.94s` at `-108 MB` RAM), and `AUCC@500` ranking against `edgeR-QLF` on `Kong`/`Wilk`/`Haber` are documented in the release benchmark report.
- **Backed streaming temp spill & continuous-covariate leverage tradeoffs (v0.10.0):** `RowWindows` writes a temporary unlinked spill file in `$TMPDIR` (~3 B/nnz for UMI counts; checked up front for >= 2x free disk headroom before spooling, falling back cleanly if space is tight). Because the reference-level-invariant effective-donor factor projects `u = (I - P_X0) x1` without restricting to two unique levels, strongly skewed or single-outlier continuous covariates (e.g., 6-sample log-dose or single-outlier leverage designs) also engage mild Kish damping (`s_arm_inv > 1`), reducing heavy-tailed null false alarms alongside moderate-signal recall; on unbalanced single-pair partially paired cohorts (`1 pair + 1 stim + 6 ctrl`), mild unequal-arm leverage slightly trims borderline calls (Kang 1-pair 706 to 620) while preserving full power on balanced partially paired random-intercept designs.
- **Runtime & memory tradeoffs:** v0.9.0 resolves the v0.8.0 `strata_key=` memory overhead via streaming state accumulation (3,009.7 to 916.9 MB on 200d x 20ct x 10k) and accelerates million-cell `log1p`/`normalize_total` UMI recovery 57.2x–75.6x via C++ (`umi_rows_c`); on 1M x 20k 30-nnz/cell binary inputs, streaming cuts peak RSS by 195.5 MB (796.7 to 601.2 MB) with a 0.42 s wall tradeoff (1.06 to 1.48 s).
- **Large-atlas scaling notes:** In the batched run, v0.6.1 hit the 1,200 s cap on 500k D=200 K=40 while v0.7.0 took 65.6 s; the 122.3 to 95.7 s pair is a dedicated same-container run (10,043 to 10,047 MB), and smaller-state 1M/2M fixtures sit within 2-run range (bench JSON records spread 0.0 for n < 3 runs).
- **Open constants & geometry scope:** Isocline v1.1.0 preserves the `9/11` retired legacy empirical constants (`0` new constant cliffs added; 3,123 Python AST numeric literals across `src/isocline/*.py`) and all multi-stage heuristic gates; only `2` open empirical items remain (`state_geometry.py` gap-search grid constants and `evidence.py` variance-prior kernel width `WIDTH`), both documented in the release constant-cliff audit.

---

## Citation & License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `CITATION.cff` for citation metadata.
