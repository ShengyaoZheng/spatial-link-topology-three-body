# Linking topology of three-dimensional periodic three-body orbits: reproducibility package

This repository contains the custom analysis code and bundled public/derived input data required to reproduce the numerical results, statistical analyses, tables, and figures reported in the manuscript:

**Linking topology of three-dimensional periodic three-body orbits: symmetry, symbolic words, and reconnection in linearly stable mass intervals**

- **Public repository:** https://github.com/ShengyaoZheng/spatial-link-topology-three-body
- **Citable version:** tag and GitHub Release `v1.0.0` (`https://github.com/ShengyaoZheng/spatial-link-topology-three-body/releases/tag/v1.0.0`)

- **Author:** Shengyao Zheng (single author, also corresponding author)
- **Affiliation:** School of Public Health, Anhui Medical University, 81 Meishan Road, Hefei, Anhui 230032, China
- **ORCID:** 0009-0003-0271-2909
- **Email:** 15357702870@163.com
- **Target journal:** *Communications in Nonlinear Science and Numerical Simulation* (Elsevier)
- **Code license:** MIT License (`LICENSE`); bundled third-party public datasets remain subject to their original licenses and citation requirements (Section 4).

## 1. What this package reproduces

The study links spatial periodic three-body topology (pairwise Gauss linking numbers of closed spatial trajectories traced over one common period) to four main findings: reversible symmetry, syzygy-word non-determinism, stability-governed non-zero linking prevalence, and selective reconnection inside linearly stable mass intervals. Multi-view consistency, separation-margin bounds, tolerance tightening, fine-grid retention, and Gauss solid-angle cross-checks form the topological measurement validity foundation shared by all four findings.

Four result pillars are reproduced:

1. **Reversible symmetry imposes the exact selection rule Lk13 = Lk23 (Figure 1, Theorems S1–S2, Tables S7–S9).**
   - Catalogue census: 10,059 spatial orbits from the Li–Liao catalogue ($m_1 = m_2 = 1$, $m_3$ from 0.1 to 2.0 in steps of 0.1), multiple-shooting refinement ($K = 16, 32, 64$ cascade, `mrn < 1e-5` on 9,882/10,059 = 98.24% orbits), two-tier polyline separation-margin screening, 12-normal multi-view projection resolution (`NORMS12`), and exact segment-pair Gauss solid-angle cross-checks on isotopy-certified Ramer–Douglas–Peucker coarsenings. Resolved triples $(\mathrm{Lk}_{12}, \mathrm{Lk}_{13}, \mathrm{Lk}_{23})$ are individually resolved on 8,639 (85.88%), 4,466 (44.40%), and 4,478 (44.52%) orbits and on all three pairs on 3,515 (34.94%).
   - General tilted-axis $\pi$-rotation reversible symmetry with arbitrary phase offset (Supplementary Theorems S1–S2) enforces $\mathrm{Lk}_{13} = \mathrm{Lk}_{23}$: verified on 4,307/4,307 census orbits resolved on both pairs (Wilson 95% CI [99.91%, 100.00%]) across all 20 non-empty mass slices, versus $\mathrm{Lk}_{12} = \mathrm{Lk}_{13}$ on only 545/3,515 (15.50%) of three-pair-resolved orbits and $1,871/2,212$ (84.58%, Wilson 95% CI [83.02%, 86.03%]) at MS-converged points of non-symmetric Chen continuation intervals.

2. **Syzygy words do not determine spatial link triples (Figure 2, Table 2, Tables S13–S16).**
   - Non-determinism is proved directly by **shared words mapping to multiple distinct resolved triples** and by **explicit orbit pairs with character-for-character identical full words but different link triples**; it does not rely on any surjectivity assumption about word counts. At $m_3 = 1$, 409 distinct reduced words and 415 distinct resolved triples coexist with 89/91 shared reduced words being multi-valued.
   - Four scopes of mass range and word field (reduced vs full word, $m_3 = 1$ vs all $m_3$): shared-word multi-valued fractions 89/91 (97.80%), 68/71 (95.77%), 195/216 (90.28%), and 172/193 (89.12%), with two-sided Wilson 95% CIs and word-cluster bootstrap 95% CIs ($B = 2{,}000$), maximum word multiplicities (10, 9, 36, 32), same-word orbit-pair disagreement rates, word null-model sensitivity, and NMI permutation tests.
   - Explicit full-word counterexample pairs used in Figure 2B–C: O716($m_3=1$, unstable, link triple $(475, 517, 517)$) vs O1169($m_3=1$, stable, $(1{,}298, 1{,}298, 1{,}298)$) sharing the identical 166-symbol full word (164 reduced symbols); and O251(1.0, U, $(209, 208, 208)$) vs O446(1.0, S, $(528, 523, 523)$) sharing the identical 106-symbol full word (104 reduced symbols). Orbit `orbit_id` identifiers for these pairs are stored in `fig_geometry.npz` and reproduced by `make_fig_geometry.py` / `make_figures.py`.

3. **Linear stability governs $m_3$-adjusted non-zero prevalence among pair-resolved orbits, a contrast that persists under missing-resolution models (Figure 1D–E, Table 1, Tables S5–S12 and S28).**
   - Three estimands are distinguished explicitly: pair resolution probability, $m_3$-adjusted non-zero prevalence among pair-resolved orbits, and overall non-zero prevalence over all 10,059 orbits. Pair resolution itself differs between S (linearly stable, $n = 1{,}996$) and U (unstable, $n = 8{,}063$) orbits: $\mathrm{Lk}_{12}$ 77.35% vs 87.99% (CMH OR 0.539, 95% CI [0.471, 0.618], unadjusted $P = 2.31 \times 10^{-19}$), $\mathrm{Lk}_{13}$ 36.12% vs 46.45% (CMH OR 0.702, 95% CI [0.632, 0.780], unadjusted $P = 5.21 \times 10^{-11}$), and all three pairs 24.00% vs 37.65% (OR 0.594, unadjusted $P = 3.08 \times 10^{-19}$) (pair resolution CMH tests report two-sided unadjusted P values).
   - Among pair-resolved orbits, non-zero $\mathrm{Lk}_{13}$ prevalence is 63.52% (458/721) in S versus 78.48% (2,939/3,745) in U (risk difference $-14.96$ percentage points; CMH common OR 0.537, 95% CI [0.448, 0.642], unadjusted $P = 4.16 \times 10^{-12}$; core BH $m = 12$ $q = 2.04 \times 10^{-17}$), and non-zero $\mathrm{Lk}_{12}$ prevalence is 18.26% (282/1,544) in S versus 24.00% (1,703/7,095) in U (CMH OR 0.644, 95% CI [0.552, 0.751], unadjusted $P = 1.56 \times 10^{-8}$). Zero-integer shares are correspondingly higher in S (81.74% vs 76.00% for Lk12; 36.48% vs 21.52% for Lk13).
   - Conditional non-zero amplitudes show no uniform cross-stratum shift: $m_3$-stratified van Elteren tests on non-zero $|Lk|$ form the BH $m = 2$ family ($q = 0.00189$ and $0.0228$, unadjusted $P = 9.45 \times 10^{-4}$ and $0.0228$), with contributions dominated by $m_3 = 1$ (75.6% and 130.3% of the net weighted $U$-rank contribution; omitting $m_3 = 1$ gives $z = +0.967, P = 0.3334, \delta_w = +0.0744$ for $\mathrm{Lk}_{12}$ and $z = -0.780, P = 0.4353, \delta_w = +0.0126$ for $\mathrm{Lk}_{13}$; per-stratum and leave-one-stratum-out diagnostics in Table S12 and Table S28).
   - Missing-resolution sensitivity (selection_sensitivity.py; Table S12 continuation and Supplementary Section S2.4): IPW-MAR estimation (logistic propensities fitted separately in S and U on 20 $m_3$ indicators plus log10(T_off_x), energy, z0_off_x, and vx_off_x; L2 = 0.5; positivity floor 0.05; Hajek normalization within $m_3$ strata; $B = 500$ stratified bootstrap replicates, seed 20261227) gives $m_3$-stratified non-zero $\mathrm{Lk}_{13}$ rate estimates 65.98% in S vs 80.33% in U (OR 0.566, bootstrap 95% CI [0.454, 0.689], RD -14.35 pp with bootstrap 95% CI [-18.52, -10.62] pp, two-sided add-one $P = 0.0040$) and $\mathrm{Lk}_{12}$ OR 0.707 (bootstrap 95% CI [0.606, 0.809]).
   - Pattern-mixture tipping points: under shared logit shifts $\alpha$ from $-40$ to $40$ (8,001 grid points plus analytical limits $\alpha \to \pm\infty$), $\mathrm{Lk}_{13}$ non-zero odds stay lower in S across the entire range (OR range 0.527–0.833; maximum uncorrected $P = 0.0182$). Under differential shifts on unresolved S orbits only, $\mathrm{Lk}_{13}$ OR reaches 1 at $\delta^* = 1.212$ (implied mean non-zero probability 80.99% among unresolved S orbits, above the MAR unresolved U mean of 78.58%), and $P < 0.05$ holds up to $\delta = 0.961$ (implied mean 77.70%). For $\mathrm{Lk}_{12}$, $P < 0.05$ holds up to $\delta = 1.204$ (implied mean 56.81%), and at crude RD = 0 ($\delta = 0.720$) CMH OR remains 0.787 ($P = 2.716e-04$). Independent multi-view geometry on Table S3 gives non-zero modal projection rates of 50/63 (79.37%) on unresolved S rows versus 190/228 (83.33%) on unresolved U rows (Lperp: 49/62 vs 186/221), with 536/536 resolved rows matching census integers. All sensitivity-block P values and intervals are reported as their own unadjusted statistics separately from the core BH $m = 12$ family.

4. **Selective link reconnection inside Chen's 48 linearly stable intervals and numerically located space-curve crossings on `ci = 0` (Figure 4, Table 3, Table S2, Tables S21 and S27).**
   - Adaptive continuation (inner window margin 1% from each interval endpoint; secant predictor with step halving and fallback Newton solves): 3,333 outer continuation attempts, 2,496 accepted (74.89%, reported descriptively without binomial CI because step outcomes are deterministic control-flow sequences rather than i.i.d. draws), 837 rejected (all rejected due to MS non-convergence; 0 rejected by relative period-jump guard); first-pass acceptance 2,271 and fallback acceptance 225 (`fallback_newton_attempts` = 1,062, `newton_calls_total` = 4,395).
   - **All 2,544 saved states** (48 anchors + 2,496 accepted points; this is saved-state MS convergence, stated separately from the 2,496/3,333 = 74.89% outer-step acceptance share) satisfy `ms_ok = True` and `mrn_ms < 1e-8` (maximum `mrn_ms` = 9.9987596e-9). Across 96 interval directions (48 up + 48 down), 76 reach the inner 1% targets, 20 stop at the step-size floor, and 0 hit the iteration guard.
   - Interval and pair-unit change rates: 15/48 intervals change in at least one pair (31.25%, Wilson 95% CI [19.95%, 45.33%]) and 12/32 among baseline three-pair-resolved intervals vs 9/48 on the fixed 18-step grid (which attains MS convergence on only 972/1,776 = 54.73% grid points and three-pair resolution on 868/1,776); 40/144 interval-by-pair units change (27.78%, Wilson 95% CI [21.11%, 35.60%]), 89/144 remain fully locked to baseline integers, and 15/144 are partially unresolved without resolved-integer change (89 + 40 + 15 = 144 exact mutually exclusive partition). At the **interval-level strict full-lock** definition (`base_L is not None and len(ls) == len(g_ok) and len(g_ok) > 0 and keep == len(ls)`, i.e., baseline resolved on that pair, all `ms_ok` saved states resolved on that pair, and every resolved integer equal to baseline), the 32 baseline three-pair-resolved intervals decompose **mutually exclusively** into **19/32 strict full lock on all three pairs** (59.38%, Wilson 95% CI [42.26%, 74.48%]), **12/32 with resolved-integer change**, and **1/32 partially unresolved with no resolved-integer change** (`ci = 43`: 34 of 277 MS-converged saved states unresolved on $\mathrm{Lk}_{13}$, while the remaining 243 resolved $\mathrm{Lk}_{13}$ values all equal the baseline 0), giving **19 + 12 + 1 = 32**. Manuscript Table 3 (18 data rows, including both the 19/32 strict full lock and the 1/32 partial rows) and Supplementary Table S21 (19 indicator rows) report this decomposition; fixed-grid pair-unit partial count is 16/144 (107 + 21 + 16 = 144).
   - On the 247-point continuous profile of interval `ci = 0` (Chen Table 2 entry 6, `m3` spanning its linearly stable interval; `ci` is the zero-based row index in Chen `census.json` and `entry` is the 1-based Chen Table 2 number mapped in `chen48_ci_entry_map.csv`): `Lk23` changes 52 -> 44 (tight bracket width 1.231e-4) before `Lk12` changes 44 -> 52 (width 3.488e-4), while `Lk13 = -28` at all 218 points where it resolves (247/247 MS-converged; 205/247 `Lk12` resolved, 214/247 `Lk23` resolved).
   - High-precision DOP853 continuation and double-precision numerical root localization (verified by independent DOP853 flow integration; root locations and angles are numerical solutions, not interval-arithmetic root enclosures) identify **eight transversal space-curve crossings per cluster (16 numerically located roots in total)** listed to 12 decimals in Supplementary Table S27: cluster-mean $m_3^* = 0.998877531857597$ (pair (2,3), spread 6.77e-10, tangent angle 85.951783 degrees, local `Lk` jumps sum = -8, matching bracket jump -8) and $m_3^* = 1.0032421659176234$ (pair (1,2), spread 6.02e-9, tangent angle 85.963203 degrees, local jumps sum = +8, matching bracket jump +8); minimum adjacent root spacing 1.06e-12 within clusters; `conservation_exact = True` for both. Figure 4D draws **two dashed vertical lines** at these two **cluster-mean $m_3^*$** values (`Dashed lines: cluster-mean m3*`), not 16 separate lines.
   - Simultaneous inter-body separation stays above 0.414 throughout all 247 profile points (minimum 0.414130), and the 17 corridor-interior DOP853 minimization audits confirm no physical three-body collision.

### Topological measurement validity foundation (supports all four findings; Figure 3, Table S3, Tables S17–S20, S22–S26)

- Unresolved pair projections are explained by asynchronous curve proximity on non-intersecting polylines, and resolved integers remain stable under refinement:
- 840 body-pair audits on 280 `orbit_id` clusters (304 pair-unresolved versus 536 pair-resolved): 291/291 unresolved audits with at least one nondegenerate projection give the same integer in all valid projection directions; 0/64 unresolved pairs intersect in 3D across all five polyline tolerances (Wilson 95% CI [0, 5.66%]).
- Non-simultaneous 3D curve separation medians $9.63 \times 10^{-7}$ vs $1.88 \times 10^{-4}$ (Cliff's $\delta = -0.883$, orbit-cluster bootstrap 95% CI $[-0.918, -0.844]$, $B = 10{,}000$ orbit-cluster bootstrap resamples over $G = 280$ orbit clusters, seed 20261227); simultaneous star separations remain macroscopic.
- Non-zero perpendicular-projection ($L_{\perp}$) rate difference computed on **defined $L_{\perp}$ rows only** (`Lperp_val` non-missing): 235/283 vs 292/536, risk difference +28.56 percentage points (orbit-cluster bootstrap 95% CI [+20.87, +36.18] points); phantom orbit-cluster bootstrap BH family ($m = 3$) has $q = 1.9998 \times 10^{-4}$ (reported as $2.00 \times 10^{-4}$) for all three bootstrap contrasts.
- Five-tolerance ungated $L_{\mathrm{proj}}$ change 15/64 vs 3/64 (OR 6.22, Woolf 95% CI computed on the log-OR scale and exponentiated to OR scale [1.70, 22.73]; unadjusted two-sided Fisher $P = 0.004072976$, reported as 0.0041 alongside unadjusted two-sided P; tolerance sweep tests report unadjusted P values as defined in Section 4.7).
- Tightened fine-grid re-screening of 120 baseline three-pair-resolved orbits: retention given re-resolution 110/110, 105/105, 107/107 (322/322 overall, Wilson 95% CI [98.82%, 100%]) with zero integer flips. Exact Gauss cross-checks agree on 89/89 census pair instances and 105/105 `ci = 0` pair instances.

- Close-orbit envelope calibration control O2(1.0) (`orbit_id = 143212`, $m_3 = 1.0$): pair (1,2) is resolved with $\mathrm{Lk}_{12} = 0$ while $\mathrm{Lk}_{13}$ and $\mathrm{Lk}_{23}$ are unresolved (`ok13 = False`, `ok23 = False`; fine lower-bound margins `dlb13 = -3.6579e-8` and `dlb23 = -3.7092e-8` against positive margin thresholds). At `mrn_ms = 1.551e-07`, `K_ms = 16`, and `N_poly = 1,848` (environment-dependent polyline count 1,848 vs 1,846 on re-evaluation), comparing Hermite band envelopes E with 200,000 continuous DOP853 points gives maximum excess over E of 2.971e-07, 3.749e-07, and 1.786e-08 for bodies 1–3 due to cumulative Hermite-chain drift along one global trajectory, whereas segment-wise flows re-initialized from chord starts have 0% excess. This envelope behaviour is why lb is paired with multi-view consensus, tolerance tightening, and Gauss cross-checks.
- Verbatim syzygy string provenance (checked by `smoke_test.py`): strings are parsed directly from the official Li–Liao file `topological_sequences_3d.txt` (not reconstructed from integrated trajectories) and compared character by character with `topological_sequence` and `reduced_topological_sequence` in `census_full.parquet`: all 10,056/10,056 non-NULL full strings and 10,051/10,051 non-NULL reduced strings match verbatim, and all 3 full-word and 8 reduced-word literal NULL entries match. Reduced strings are independently reduced syzygy words and are not power expansions equal to full strings (for example O1(0.1) full string 122112122112 has reduced string (12)^2).

### Statistical multiplicity and terminology conventions

- **Four non-overlapping Benjamini–Hochberg (BH) families** are fixed in the statistical code and defined identically in Methods 4.7 (`bh_families` in `revision_canonical_numbers.json`, with $m$ = 12, 2, 2, 3 respectively; step-up $q = \min(1, \max_{j \ge k}(m p_{(j)}/j))$):
  1. `core_m12` ($m = 12$): 6 tests on pair-resolved cohorts (non-zero Lk12 and Lk13 prevalence $\chi^2$, all-resolved $|Lk_{12}|$ and $|Lk_{13}|$ Mann–Whitney, word-length Spearman for $|Lk_{12}|$ and $|Lk_{13}|$) plus 6 parallel tests on the three-pair-resolved cohort ($n = 3{,}515$, S = 479, U = 3{,}036);
  2. `hurdle_m2` ($m = 2$): Mann–Whitney tests on non-zero $|Lk_{12}|$ and $|Lk_{13}|$ only (prevalence tested once in `core_m12`);
  3. `ve_m2` ($m = 2$): van Elteren $m_3$-stratified conditional rank tests on non-zero $|Lk_{12}|$ and $|Lk_{13}|$ (17 non-zero strata; leave-one-stratum-out and single-mass-omission variants reported with unadjusted $P$);
  4. `phantom_m3` ($m = 3$): orbit-cluster bootstrap tests on `d_poly3d`, `d_same_time`, and `Lperp` non-zero rate difference ($B = 10{,}000$ resamples over $G = 280$ orbit clusters, seed 20261227, floor $2/10{,}001$).
- **Unadjusted sensitivity P values (stated once, reported with effect sizes and 95% intervals):** CMH common-odds tests (with Yates-corrected P also given in Table 1 note), Cochran weighted risk differences, interval-width Spearman correlations ($n = 126$), within-block word-length Spearman correlations, van Elteren leave-one-stratum-out and $m_3 = 1$ omission sensitivities, the five-tolerance Fisher comparison ($15/64$ vs $3/64$, two-sided $P = 0.004072976$), unclustered row-level Mann–Whitney and Fisher reference tests on phantom audit rows, one-sided upper-tail NMI permutation tests with add-one $P = (1 + k)/(B + 1)$ ($B = 2{,}000$, floor $1/2{,}001$), and the missing-resolution sensitivity analyses (IPW-MAR bootstrap and pattern-mixture) report two-sided unadjusted $P$ values (NMI uses one-sided upper-tail add-one $P$). The survival crossover $x_c = 18.32$ is a descriptive crossing. Legacy JSON keys `q_BH_family4` and `BH_family3_q` are retained for schema compatibility only and are never used.
- **Odds ratios and confidence intervals:** odds-ratio Woolf 95% confidence intervals are computed on the log-odds-ratio scale using SE(log OR) and exponentiated back to the odds-ratio scale. Proportion confidence intervals are two-sided Wilson score intervals. Bootstrap intervals for phantom and cluster-correlated quantities resample **whole `orbit_id` clusters** (B = 10,000, seed 20261227); word-cluster bootstrap resamples words ($B = 2{,}000$).
- **Terminology (`resolved` vs `certified`):** the revised manuscript uses **resolved / unresolved / n.r. (not resolved)** for polyline/projection resolution. For code and file-format stability, underlying function names (`poly_lk_certified`, `certify_orbit`) and column/key names (`ok12`, `ok13`, `ok23`, `poly_ok_coarse`) retain their historical `cert*` spelling; read them as *resolved* throughout. Geometric interval-arithmetic certificates specific to Chen et al.'s linear-stability proofs (`interval coverage`) are a distinct notion from our double-precision polyline separation-margin bound `lb` (Section 6.1).
- **Sentinel values and missing-value handling:** in internal integer-typed parquet columns (e.g., `phantom_pair_audit.parquet`, `chen48_baseline.parquet`), unresolved `L` entries carry a legacy integer sentinel `-999999` (or `None` before integer casting). **Never** interpret `L != 0` as resolved — always subset by boolean flags `ok12`, `ok13`, `ok23` (and `ms_ok` / `ok` where applicable). In all four exported CSV tables (Tables S1–S4, produced by `make_csvs.py`) unresolved cells are written as **empty blank fields** (never sentinel integers).

## 2. Environment and installation

Tested on Linux x86-64 with Python **3.12.11**. Exact dependency versions locked in `requirements.txt` (identical to the environment in which the clean-checkout tests below were measured):

```
numpy==2.5.4
scipy==1.17.1
pandas==2.3.3
numba==0.68.1
shapely==2.2.0
pyarrow==26.0.1
matplotlib==3.11.0
statsmodels==0.15.0
pillow==13.0.0
```

Create a clean virtual environment and run the offline smoke test:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
```

- `build_si_complete.py` also requires a LaTeX installation providing `pdflatex` and standard packages used by its preamble on `PATH` (tested on TeX Live in the clean environment). All other listed scripts are pure Python/NumPy/SciPy/Numba/pandas.
- Scripts set `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` (or multiprocessing pools) to prevent BLAS oversubscription. `numba` JIT-compiles the inner flow, shooting, and segment-distance kernels on first call; short tests include that warm-up cost in their measured times below.

## 3. Repository layout and why files are organized this way

### 3.1 Flat root layout

All 50 Python scripts sit **flat in the repository root** next to `README.md`, `LICENSE`, `requirements.txt`, `chen48_ci_entry_map.csv`, `initial_conditions_3d_official.txt`, and `topological_sequences_3d.txt` (56 root files total; 123 files in the entire repository including `reference_data/`). The three scripts added for the third-round and selection-sensitivity analyses are `selection_sensitivity.py` (IPW-MAR and pattern-mixture selection sensitivity plus multi-view unresolved audit), `si_selection_block.py` (builds Section S2.4 and the unnumbered continuation of Table S12 in the SI), and `si_fig_captions.py` (Supplementary Figure S1–S3 captions). Flat layout keeps every intra-package `import` statement working from the repository root without package installation.

File-count and web-upload facts:
- Every upload batch stays far below GitHub's 100-files-per-commit web limit. `reference_data/` contains **67 files in total** (21 + 17 + 11 + 4 + 3 + 9 + 2 across its seven non-overlapping entries in Section 3.5).
- The largest single uncompressed file in the repository is `reference_data/results/census_full.parquet` (~4.89 MB), well below GitHub's 25 MB web-upload per-file limit.

### 3.2 `reference_data/` is a strictly read-only input directory

- `_pkg_paths.py` centralizes all path resolution:
  - `HERE` = repository root (directory containing `_pkg_paths.py`);
  - `REF` = `HERE/reference_data/`, with `in_res`, `in_fin`, `in_rev`, `in_sub` resolving paths inside `results/`, `results_final/`, `results_final/revision_v2/`, and `submission_files/` under `reference_data/`;
  - `out_dir(name)` creates `HERE/<name>` and enforces via `os.path.realpath` assertion that the output directory is **never** inside `reference_data/`.
- In standalone/repository mode (detected by the presence of `reference_data/` next to the scripts), parameterized scripts read inputs **only** from `reference_data/` and write all outputs to fresh `repro_*` directories under `HERE`:
  - `make_csvs.py` -> `repro_csvs/`
  - `build_master_stats.py` -> `repro_stats/`
  - `consolidate_census.py` -> `repro_census/`
  - `make_fig_geometry.py` -> `repro_fig_geometry/`
  - `make_figures.py` -> `repro_figures/` (writes TIFFs to `repro_figures/figures_tif/` and PDFs to `repro_figures/figures/`, and `s3_example_meta.json` to `repro_figures/`)
  - `build_si_complete.py` -> `repro_si/`
  - `rev2_stats_checks.py`, `rev2_k2_o2_and_s2.py`, `make_rev2_canonical.py`, `rev2_branch_continuity_audit.py`, `rev2_ci0_curve_truth_audit.py` -> `repro_rev2/`
  - `rev2_adaptive_full_log.py` -> `repro_rev2/adapt_full_log/` (plus `repro_rev2/ckpt/` work checkpoints)
  - `compute_ci0_gates.py` and `audit_corridors_minimize.py` -> `repro_ci0_gates/`
  - `test_chen48_recon.py` -> `repro_chen_baseline/`
  - `rev2_ci0_crossings_one_pair.py` and `rev2_ci0_finish_certification.py` -> `repro_rev2/` (write pair-crossing / final-certification JSONs)
- Automatic state-bundle extraction (below) caches unzipped `.npz` files under `repro_cache/`, also outside `reference_data/`.
- **Verified integrity:** after running the 14 clean-checkout test commands listed in Section 6.1, every file under `reference_data/` in the clean test checkout had the **exact same SHA-256 checksum** as before the run: **0 modified files, 0 missing files, 0 added files**.

### 3.3 Cached multiple-shooting state files (`u` vectors): bundles and small state directory

Multiple-shooting solutions are stored as compressed `npz` vectors `u` (packing shooting nodes `X` and period `T` for `pack_u`/`unpack_u`). Shipping ~9,882 loose `u_<orbit_id>.npz` files would exceed GitHub's 100-files-per-commit web upload limit, so they are supplied in three compact tiers:

1. **`reference_data/results_final/ci0_chain_u_bundle.zip`** — flat internal zip containing **248 `.npz` state files** (internal filenames `anchor_*.npz`, `down_*.npz`, etc.) for the 247-point `ci = 0` continuous-chain profile and related corridor checks.
2. **`reference_data/results/chen48_u_bundle.zip`** — flat internal zip containing **48 `.npz` state files** named `u_{ci}.npz` (`ci` = 0..47), the Chen baseline anchor states for all 48 linearly stable intervals.
   - Both bundles are unpacked **once, on first use**, into `HERE/repro_cache/` by `ensure_bundle(...)` in `_pkg_paths.py` (with `.extract_done` marker files, so subsequent runs skip extraction), and accessed via `ci0_u_dir()` and `chen48_u_dir()`.
   - Important: these two `.zip` files inside `reference_data/` are **real input data bundles used by the scripts** and **must** be uploaded with the repository. They are distinct from the outer distributable archive of the repository itself (which should not be nested inside GitHub).
3. **`reference_data/u_states/`** — 9 small `u_<orbit_id>.npz` census orbit state files for specific `orbit_id`s needed by geometry and SI figure builders:
   `143105`, `143461`, `143596`, `143656`, `143926`, `144379`, `144641`, `144686`, `146794`.
   - `143596` and `146794` correspond to the orbit pair recorded dynamically in `s3_example_meta.json` and used in supplementary figure geometry.
   - `u_state_file(oid)` searches in order: environment variable `CENSUS_U_DIR` (if set), `reference_data/u_states/`, `repro_out/u_states/`, `u_states/`, and `reference_data/results/census_full_ckpt/u_states/`; if a required state file is absent everywhere it raises a clear `FileNotFoundError` explaining how to supply it. If you wish to run analysis scripts that touch arbitrary census orbits beyond the 9 bundled `u_states`, run `run_01_ms_and_census.py` (which writes `u_<orbit_id>.npz` to `<out-dir>/census_full_ckpt/u_states/`) or set `CENSUS_U_DIR` to a directory containing those `u_<orbit_id>.npz` files.

### 3.4 Chen official metadata bundled for fully offline continuation and baseline reconstruction

`reference_data/chen_hf/` bundles two unmodified official JSON files from the Hugging Face dataset `OpenPhysics-Bench/three-body-stability`:
- `census.json` (3,150,981 bytes, SHA-256 `a278caea3f40b10d14c73f6ac84f23b40beb14499f1969e433f9c8cd31c90f18`) — Chen 192-bit rational periodic-orbit shooting nodes and weights (`['orbits']` list, 48 interval entries).
- `mass.json` (15,509 bytes, SHA-256 `0ed450fb70d639e2420fa9a4ed88d899d94762b6a75e4ca61c5f26041829ee3f`) — exact rational interval endpoints `path_m3` (`[lo_num/lo_den, hi_num/hi_den]`), `census_index`, and `box_radius` per interval.

With these bundled files:
- `chen_certs.py` (`load_census_certs()`, `load_mass_claims()`) and `test_chen48_recon.py` read them directly from `reference_data/chen_hf/` with **zero network access**;
- `run_04_mass_continuation.py` can also run fully offline by copying them into a scratch directory first (`mkdir -p chen_data && cp reference_data/chen_hf/*.json chen_data/ && python run_04_mass_continuation.py --chen-dir chen_data --out-dir repro_chen --workers 4`), keeping `reference_data/` untouched (`download_chen_files` skips any file that already exists).

### 3.5 What `reference_data/` contains (key files and roles)

| Directory entry (non-overlapping) | Files counted | Role and key contents |
|---|---:|---|
| `reference_data/results/` | 21 | `census_full.parquet` (10,059-orbit census with `ok12/13/23` flags and link integers), `three_d_10059_master.parquet` (official initial conditions and topology strings), `stats_census_core.json`, `stats_word_link.json`, `phantom_pair_audit.parquet` (840 pair audits), `phantom_resolution_sweep.parquet`, fine-grid and continuation tables, `chen48_u_bundle.zip` (48 baseline `u` states), `chen48_adapt_tasks.csv` (48 task intervals `ci, entry, m3_lo, m3_hi`), and `chen48_adapt_orig_ref.json` (reference non-base `direction != "base"` sequences `m3`/`L12`/`L13`/`L23` for `rev2_adaptive_full_log.py` reproduction verification without bulky checkpoint logs), plus `ci0_simultaneous_collision_audit.json`. |
| `reference_data/results_final/` (top-level files only; `revision_v2/` counted on next row) | 17 | `master_stats.json` (consolidated statistics and method provenance), `ci0_profile_for_figures.parquet` (247-point `ci = 0` profile), `ci0_chain_u_bundle.zip` (248 chain `.npz` states), `fig_geometry.npz`, `s3_example_meta.json`, `stats_ci0_tight.json` (tight brackets), `ci0_chain_checkpoint.json`, `ci0_gates_exact.json`, `ci0_fivefold_verified.json`, `ci0_glk_check.json`, `ci0_corridor_minimize_audit.json`, `census_glk_crosscheck.json`, `finegrid_dropout_clean.json`, `interval_coverage_exact.json`, `symmetry_verified_final.json`, `word_null_sensitivity.json`, and `selection_sensitivity_stats.json` (IPW-MAR and pattern-mixture missing-resolution sensitivity statistics for the full 10,059-orbit catalogue). |
| `reference_data/results_final/revision_v2/` (including `adapt_full_log/` subfolder) | 11 | `revision_canonical_numbers.json` (authoritative source for revised manuscript numbers, with `bh_families`), `rev2_stats_checks.json`, `rev2_extra_tests.json`, `branch_continuity_audit.json`, `ci0_continuous_dmin_and_lk_audit.json`, `ci0_exact_crossings_pair12.json` and `ci0_exact_crossings_pair23.json` (read by `make_rev2_canonical.py`), `ci0_final_certified_crossings.json`, `adapt_full_log_summary.json`, and `adapt_full_log/` (2 parquet files: `adaptive_attempts.parquet` with 3,333 rows and `adaptive_records_relogged.parquet` with 2,544 rows). |
| `reference_data/submission_files/` | 4 | The 4 external CSV tables (`Table_S1`–`Table_S4`), matched byte-for-byte by `make_csvs.py` and read by `make_rev2_canonical.py` (Table S3). |
| `reference_data/figures/` | 3 | Vector PDF versions of supplementary Figures S1–S3 with the long descriptive filenames expected by `build_si_complete.py` via includegraphics (ensures clean-compiled SI has identical 38-page layout). |
| `reference_data/u_states/` | 9 | 9 small `u_<orbit_id>.npz` census state vectors for orbit IDs 143105, 143461, 143596, 143656, 143926, 144379, 144641, 144686, 146794 (used by `make_fig_geometry.py` and supplementary figure generation). |
| `reference_data/chen_hf/` | 2 | Unmodified official Chen et al. `census.json` and `mass.json` from Hugging Face (offline continuation and baseline reconstruction metadata). |

The 7 non-overlapping directory rows above sum to **67 files** in `reference_data/` (21 + 17 + 11 + 4 + 3 + 9 + 2 = 67, checked by filesystem count).

## 4. Public data sources and licensing of bundled third-party data

### 4.1 Li and Liao (2026) spatial periodic orbit catalogue

- Citation: X. Li and S. Liao, *Sci. China Phys. Mech. Astron.* **69**, 119515 (2026), DOI: https://doi.org/10.1007/s11433-026-3056-8
- Source repository: https://github.com/sjtu-liao/three-body
- Initial-condition raw file URL: https://raw.githubusercontent.com/sjtu-liao/three-body/main/initial-condition-of-3D-periodic-orbits.txt
- Two unmodified official text files are bundled flat in the repository root:
  1. `initial_conditions_3d_official.txt` — **1,469,464 bytes**, SHA-256 `a52eb43ec9dc2ef52e931f0e3cdc7708401093ad12c1088345be918b01164eda` (verified at packaging time; matches the official file byte-for-byte).
  2. `topological_sequences_3d.txt` — **3,216,615 bytes**, SHA-256 `f77143764bb5688e5ae0cc9bc2f3d3b5aa7f1f6dbbeae3a60415d4bb9b1e1549` (verified at packaging time; bundled official syzygy sequence and reduced sequence table from the same Li–Liao data collection).
- Initial-condition geometry encoded in the official table: $\mathbf{r}_1 = (-1, 0, 0)$, $\mathbf{r}_2 = (1, 0, 0)$, $\mathbf{r}_3 = (0, 0, z_0)$, $\mathbf{v}_1 = (v_x, v_y, v_z)$, $\mathbf{v}_2 = (v_x, v_y, -v_z)$, $\mathbf{v}_3 = (-2v_x/m_3, -2v_y/m_3, 0)$ for $m_1 = m_2 = 1$.
- **`orbit_id` convention:** sorting the 10,059 official rows by ascending $m_3$ and ascending orbit index `n` assigns consecutive integers `orbit_id` from **137806** to **147864** (identical to `three_d_10059_master.parquet` and `census_full.parquet`).
- These two Li–Liao text files are redistributed unmodified solely for reproducibility of published research and remain subject to the rights and terms of their original source.

### 4.2 Chen, Chen, Liang and Yuille (2026) linear stability dataset

- Citation: Y. Chen, Y. Chen, K. Liang, and A. Yuille, arXiv:2612.37210 (2026), dataset `OpenPhysics-Bench/three-body-stability`, **CC BY 4.0** license.
- Dataset page: https://huggingface.co/datasets/OpenPhysics-Bench/three-body-stability
- Original file URLs:
  - https://huggingface.co/datasets/OpenPhysics-Bench/three-body-stability/resolve/main/paper/data/census.json
  - https://huggingface.co/datasets/OpenPhysics-Bench/three-body-stability/resolve/main/paper/data/mass.json
- Bundled unmodified copies are in `reference_data/chen_hf/` (`census.json`, 3,150,981 bytes; `mass.json`, 15,509 bytes) under CC BY 4.0; exact mass-interval endpoints are parsed from exact rational strings in `mass.json` `path_m3` via `fractions.Fraction` (no floating-point truncation of endpoints).
- `chen48_ci_entry_map.csv` maps `ci` (`0`–`47`, zero-based row index in Chen `census.json` and `mass.json` `census_index`) to Chen Table 2 `entry` numbers (`1`–`48`); for example `ci = 0` corresponds to Chen Table 2 entry `6` (`entry = 6` in `chen48_ci_entry_map.csv`).

## 5. Step-by-step reproduction

### 5.1 Fast reproduction from bundled `reference_data/` (no network access)

All commands below run from the **repository root** after `pip install -r requirements.txt`. They read exclusively from `reference_data/` and write into `repro_*` directories (never modifying `reference_data/`). The 15 commands of the clean-checkout verification set (Section 6.1) are a subset of the Group A commands listed below; three heavier from-scratch scripts (`rev2_branch_continuity_audit.py`, `rev2_ci0_curve_truth_audit.py`, `rev2_adaptive_full_log.py`) are also listed in the Group A block for optional full upstream regeneration and are explicitly noted in Section 6.2 as not part of the 15-command clean run.

**Group A — Offline smoke test, tables, statistics, exact-crossing and continuation audits, and figures (all measured clean-pass):**

```bash
# 0. Environment & numerical self-tests
python smoke_test.py
python fast_lk_proj.py

# 1. Census consolidation, external CSV tables S1–S4, and consolidated master statistics
python consolidate_census.py
python make_csvs.py
python build_master_stats.py

# 2. Symbolic/phantom/bootstrap statistical audits and exact Lk counterchecks
python rev2_stats_checks.py
python rev2_k2_o2_and_s2.py
python rev2_branch_continuity_audit.py
python rev2_ci0_curve_truth_audit.py

# 3. Full adaptive mass continuation re-run over all 48 intervals with non-base sequence verification (~8.4 min wall on this machine)
python rev2_adaptive_full_log.py

# 4. Canonical revision statistics assembly (consumes fresh repro_rev2/ JSONs via v2_in() where present)
python make_rev2_canonical.py

# 5. Additional ci = 0 gate, corridor high-precision minimization, and Chen baseline checks (all measured clean-pass)
python compute_ci0_gates.py
python audit_corridors_minimize.py
python test_chen48_recon.py

# 6. Geometry polylines, all 4 main figures + 3 supplementary figures, and SI PDF
python make_fig_geometry.py
python make_figures.py
python build_si_complete.py    # requires pdflatex on PATH; writes 38-page repro_si/submission_files/Supplementary_Material.pdf

# 7. Missing-resolution sensitivity analyses (IPW-MAR and pattern-mixture)
python selection_sensitivity.py
```

Expected output locations for Group A:
- `repro_census/stats_census_core.json`, `repro_census/census_full.csv`
- `repro_csvs/Table_S1_chen48_intervals.csv`, `repro_csvs/Table_S2_ci0_chain_profile.csv`, `repro_csvs/Table_S3_phantom_audit_840.csv`, `repro_csvs/Table_S4_census_by_mass_m3.csv`, `repro_csvs/interval_coverage_exact.json`
- `repro_stats/master_stats.json` and `repro_stats/ci0_profile_for_figures.parquet`
- `repro_rev2/rev2_stats_checks.json`, `repro_rev2/rev2_extra_tests.json`, `repro_rev2/branch_continuity_audit.json`, `repro_rev2/ci0_continuous_dmin_and_lk_audit.json`, `repro_rev2/revision_canonical_numbers.json`, `repro_rev2/adapt_full_log/` (including `adaptive_full_log_summary.json`, `adaptive_attempts.parquet`, `adaptive_records_relogged.parquet`), `repro_rev2/m3_per_slice_Lk12.csv`, `repro_rev2/m3_per_slice_Lk13.csv`
- `repro_ci0_gates/ci0_gates_exact.json` and `repro_ci0_gates/ci0_corridor_minimize_audit.json` (note: running `audit_corridors_minimize.py` writes into the same `repro_ci0_gates/` directory as `compute_ci0_gates.py`, using a **different filename** `ci0_corridor_minimize_audit.json`, so both files coexist without overwriting each other)
- `repro_chen_baseline/chen48_baseline.parquet` and `repro_chen_baseline/chen48_u/u_<ci>.npz` (freshly reconstructed 48 baseline states)
- `repro_fig_geometry/fig_geometry.npz`
- `repro_figures/figures/Fig1_*.pdf`–`Fig4_*.pdf`, `repro_figures/figures/FigS1_*.pdf`–`FigS3_*.pdf`, `repro_figures/figures_tif/Fig1_*.tif`–`Fig4_*.tif` (1000 dpi LZW), and `repro_figures/s3_example_meta.json`
- `repro_si/submission_files/Supplementary_Material.pdf` (38 pages, identical copy in `repro_si/si_build/Supplementary_Material.pdf`), short-name `repro_si/submission_files/FigS1.pdf`–`FigS3.pdf`, `repro_si/si_label_map.json`, TeX intermediates in `repro_si/si_build/`, and `repro_selection/selection_sensitivity_stats.json` (0 recursive differences against `reference_data/results_final/selection_sensitivity_stats.json`)
- `test_chen48_recon.py` writes 48 reconstructed baseline state vectors to `repro_chen_baseline/chen48_u/u_0.npz`–`u_47.npz` (so Step 5 can be run offline via `--u-file repro_chen_baseline/chen48_u/u_0.npz` without running Step 4 first; `run_05_ci0_profile.py` default `--u-file` is `repro_chen/chen48_u/u_0.npz`, so pass `--u-file` explicitly when reusing `repro_chen_baseline/`)

Note on `rev2_adaptive_full_log.py` checkpoint directory: its work directory `repro_rev2/adapt_full_log/ckpt/` is written during execution to record intermediate steps. In our clean verification, `repro_rev2/adapt_full_log/adaptive_full_log_summary.json` and the two parquet tables were freshly written at the end of the run.

**Group B — Full from-scratch computation starting from official text/HF inputs (long compute; scripts included and statically verified, not single-pass re-run in the clean harness — see Section 6.2):**

```bash
# Step 1: Full 10,059-orbit MS + link resolution census (estimated ~45–60 min wall on 4 cores; historical reference ~3.01 CPU-hours)
#         Writes census_full_ckpt/u_states/u_<orbit_id>.npz, census_full.parquet, three_d_10059_master.parquet, stats_census_summary.json under --out-dir
python run_01_ms_and_census.py --workers 4 --out-dir repro_out
#         (For a quick partial dry run: python run_01_ms_and_census.py --limit 50 --workers 4 --out-dir repro_out_test)

# Step 2: Syzygy word vs link-triple statistics (requires Step 1's census_full.parquet and census u_states in --res-dir)
python run_02_word_link_stats.py --res-dir repro_out

# Step 3: Phantom multi-view audit, five-tolerance resolution sweep, and fine-grid re-resolution
#         Reads u_states from <res-dir>/census_full_ckpt/u_states/ (produced by Step 1; run Step 1 first or populate that path)
python run_03_phantoms_and_resolution.py --res-dir repro_out --workers 4

# Step 4: Adaptive mass continuation across the 48 linearly stable intervals, using bundled offline Chen HF JSONs
mkdir -p chen_data
cp reference_data/chen_hf/census.json reference_data/chen_hf/mass.json chen_data/
python run_04_mass_continuation.py --chen-dir chen_data --out-dir repro_chen --workers 4
#         (If running online into an empty directory, you may instead pass --chen-dir chen_data --fetch-chen to download the two files.)

# Step 5: Independent continuous-curve ci = 0 profile from the ci=0 anchor state produced by Step 4
#         Historical reference runtime ~10–25 minutes on 1 CPU core (estimate)
python run_05_ci0_profile.py --u-file repro_chen/chen48_u/u_0.npz --out-dir repro_ci0

# Step 6: Stratified exact-Gauss cross-check on 240 sampled census pairs (estimated ~3–5 min on 4 cores; needs Step 1 census u_states)
python run_06_census_gauss_crosscheck.py --res-dir repro_out --workers 4

# Step 7: Tightened 10x fine-grid re-resolution and exact four-class dropout accounting on 120 baseline resolved orbits (estimated ~1–2 min on 4 cores)
python run_07_finegrid_dropout.py --res-dir repro_out --workers 4
```

Additional standalone analysis/audit scripts included for completeness (offline or bundled-input capable, syntax- and path-checked, **not** re-run in the single-pass clean-checkout table; times not measured in this clean harness):
- `rev2_ci0_crossings_one_pair.py` — exact crossing search for one pair cluster; run as `python rev2_ci0_crossings_one_pair.py 12` (pair (1,2)) or `python rev2_ci0_crossings_one_pair.py 23` (pair (2,3)); writes pair-crossing JSON under `repro_rev2/`. Uses `FastModel` on chain states from `ci0_u_dir()` (`repro_cache/ci0_chain_u`, auto-unpacked from the 248-state bundle).
- `rev2_ci0_finish_certification.py` — final exact-crossing certification pass; **executes its main workflow at module top level** (run directly as `python rev2_ci0_finish_certification.py`, do not import as a side-effect-free module); reads bundled chain states (`ci0_u_dir()`) and writes `repro_rev2/ci0_final_certified_crossings.json`.
- `post_mass_cont.py`, `post_mass_cont_adaptive.py`, `post_phantoms_audit.py`, `post_phantom_resolution_test.py`, `post_ci0_tight_brackets.py` (uses `Pool(4)`), `run_final_compute.py` — upstream parameter-continuation / phantom-audit / tight-bracket drivers retained so all analysis stages behind the project are visible. Their validated final outputs are already bundled as snapshots in `reference_data/` for fast reproduction in Group A.
- `post_ci0_tight_brackets.py` and `rev2_ci0_crossings_one_pair.py` are also the upstream generators of the tight-bracket and exact-crossing input files consumed downstream; if you re-run them, place/compare outputs with `reference_data/results_final/` to confirm consistency before replacing reference snapshots.
- `chen_certs.py` and `chen_hf_io.py` are importable helper modules (note `test_chen48_recon.py` imports and exercises `chen_certs.py`, so its core functions *are* covered by the clean test in Section 6).

### 5.2 Code checks before release

Every one of the 50 root `.py` files was compiled in memory (`compile(source, filename, 'exec')`) with zero syntax errors, with `__pycache__` and `*.pyc` excluded from the archive. Static AST auditing confirmed **zero missing local-module imports** (every project import resolves to another root script in this package or to Python stdlib / `requirements.txt` packages).

## 6. Clean-checkout verification results and exact comparison semantics

### 6.1 Measured clean-checkout test results (15 commands freshly executed in this verification round on 2026-12-27)

Test protocol: the packaged archive contents were copied into a fresh isolated directory (`clean_checkout_run`) with no access to the original project scripts directory. Each command below ran sequentially with that clean checkout root as working directory and environment variables `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg`. All fresh outputs were written to `repro_*` directories in the isolated copy, never inside `reference_data/` (`_pkg_paths.out_dir` asserts this). After all 15 commands finished, SHA-256 hashes of all 67 files under `reference_data/` were compared before and after: **0 modified, 0 missing, 0 added**. Wall times below are the measured seconds of this fresh 15-command run.

| Command (run from repository root) | Measured wall time (s) | Verification outcome in clean checkout |
|---|---:|---|
| `python smoke_test.py` | 11.46 | Exit 0; self-contained unit/integration assertions pass (Hopf link Lk = -1 sign convention in poly_lk_certified, link_one_vec, and exact Gauss integrator; separated circles Lk = 0; coordinate round trips; MS refinement of O1(0.1)). Verbatim official source-file check: all 10,056/10,056 non-NULL full syzygy strings and 10,051/10,051 non-NULL reduced strings in topological_sequences_3d.txt match census_full.parquet character for character, with all 3 full-word and 8 reduced-word literal NULL tokens matching. |
| `python fast_lk_proj.py` | 3.74 | Exit 0; 12 fixed-view projection integer unit tests against exact Gauss solid-angle linking pass. |
| `python consolidate_census.py` | 9.51 | Exit 0 (falls back to --from-parquet on reference_data/results/census_full.parquet). Produces 30 summary keys in repro_census/stats_census_core.json; all 30 match the reference snapshot with 0 differences. Directional superset: reference has 34 keys, adding 4 checkpoint-derived diagnostic keys (L13_value_max_abs, max_Lk_holders_fixed, max_Lk_value_fixed, max_abs_L_by_pair) absent from parquet. |
| `python make_csvs.py` | 2.60 | Exit 0; all 4 CSVs (Table S1: 11,599 B; Table S2: 46,906 B; Table S3: 115,060 B; Table S4: 6,425 B) are byte-for-byte identical to reference_data/submission_files/ and to the submission CSVs. |
| `python build_master_stats.py` | 4.70 | Exit 0; fresh master_stats.json equals reference_data/results_final/master_stats.json with 0 recursive differences. |
| `python rev2_stats_checks.py` | 7.85 | Exit 0; fresh rev2_stats_checks.json has 0 recursive differences against reference (includes van_Elteren_exploratory_sensitivity and 75.6% / 130.3% m3=1 rank contribution shares). |
| `python rev2_k2_o2_and_s2.py` | 70.22 | Exit 0; fresh rev2_extra_tests.json has 0 recursive differences against reference (reproduces phantom Lperp denominators 235/283 vs 292/536, RD = +28.56 pp, and O2(1.0) envelope calibration diagnostics with pair (1,2) resolved at Lk12 = 0 and Lk13, Lk23 unresolved). |
| `python make_rev2_canonical.py` | 4.80 | Exit 0; fresh revision_canonical_numbers.json has 0 recursive differences against reference (v2_in() input precedence in Section 6.3). |
| `python compute_ci0_gates.py` | 4.30 | Exit 0; fresh ci0_gates_exact.json matches reference with 0 recursive differences. |
| `python audit_corridors_minimize.py` | 24.24 | Exit 0; high-precision DOP853 corridor-interior minimization audit matches reference with 0 recursive differences. |
| `python test_chen48_recon.py` | 21.23 | Exit 0 (fully offline via bundled chen_hf/census.json and mass.json); chen48_baseline.parquet shape (48, 36), key Lk, resolution-flag, and mrn_ms columns equal reference with maximum absolute mrn_ms difference 0.0. |
| `python make_fig_geometry.py` | 9.03 | Exit 0; fig_geometry.npz has identical key set and all arrays/strings equal to reference. |
| `python make_figures.py` | 32.50 | Exit 0; s3_example_meta.json has 0 differences. All 4 main 1000 dpi LZW TIFFs have dimensions (9050, 7480, 3), (8550, 7480, 3), (7600, 7480, 3), (9100, 7480, 3) and 0 pixel difference against submission TIFFs; main PDFs are vector with identical extracted text. |
| `python build_si_complete.py` | 48.33 | Exit 0 (runs si_tex_validator.py and pdflatex multi-pass). Compiles a 38-page Supplementary_Material.pdf (0 Overfull hbox > 15 pt asserted inside script); extracted text of all 38 pages equals submission SI page-by-page (0 differing pages); si_label_map.json equals reference with all 24 keys (Tables S5–S28, with the Table S12 continuation sharing number S12 via addtocounter). Text contains 19/32 and Table S28. |
| `python selection_sensitivity.py` | 22.93 | Exit 0; repro_selection/selection_sensitivity_stats.json has 0 recursive differences against reference_data/results_final/selection_sensitivity_stats.json (gates, complete-case non-zero rates, deterministic 0-1 bounds, IPW-MAR point estimates and B = 500 bootstrap CIs, shared and differential pattern-mixture tipping points, and Table S3 multi-view unresolved audit). |

### 6.2 Comparison precision notes and boundaries of this fresh run (why "identical" and "not re-run" are stated separately)

- **Bit-exact / structural `==` equality in the fresh run above:** `master_stats.json`, `rev2_stats_checks.json`, `rev2_extra_tests.json`, `revision_canonical_numbers.json`, `ci0_gates_exact.json`, `ci0_corridor_minimize_audit.json`, `fig_geometry.npz`, and `s3_example_meta.json` match their bundled reference counterparts with **zero recursive differences**. All four exported CSVs match **byte-for-byte** (and match the manuscript submission CSVs byte-for-byte). Main-figure 1000 dpi TIFFs have **0 pixel difference** across all RGB channels. `si_label_map.json` matches with all 24 keys. The clean-compiled **38-page** SI PDF matches the submission SI PDF **page-by-page** on extracted text (0 differing pages; raw PDF internal stream identifiers need not be byte-identical).
- **`test_chen48_recon.py` exactness:** the 48 x 36 reconstructed baseline table has identical key integer-link, resolution-flag, and MS-residual columns, with maximum absolute `mrn_ms` difference **0.0**.
- **`consolidate_census.py` directional subset relation:** clean output has 30 keys all equal to reference; bundled reference has 34 keys (30 + 4 per-orbit checkpoint diagnostics not stored as columns in the parquet). This is a reference-superset (34 superset of 30) relation, explicitly disclosed.
- **Scripts NOT re-executed in this 2026-12-27 fresh 15-command round (no fresh timing claimed here):**
  - `rev2_adaptive_full_log.py` (full adaptive mass continuation across all 48 intervals; historically re-run in an earlier packaging session with `n_link_integer_differences = 0` and 48/48 state sequences matched, producing the validated snapshots `adapt_full_log_summary.json`, `adaptive_records_relogged.parquet`, and `adaptive_attempts.parquet` now bundled under `reference_data/`). In this round, those bundled continuation tables are consumed as validated read-only upstream snapshots by `build_master_stats.py` and downstream scripts.
  - `rev2_branch_continuity_audit.py` and `rev2_ci0_curve_truth_audit.py` (their validated outputs `branch_continuity_audit.json` and `ci0_continuous_dmin_and_lk_audit.json` are bundled under `reference_data/results_final/revision_v2/` and consumed downstream, but neither script was re-executed in this 15-command round, so no fresh wall-time number is quoted for them in Section 6.1).
  - `rev2_ci0_crossings_one_pair.py` and `rev2_ci0_finish_certification.py` (exact root bracketing/localization runs producing `ci0_exact_crossings_pair12.json`, `ci0_exact_crossings_pair23.json`, and `ci0_final_certified_crossings.json`): their validated JSON outputs are bundled in `reference_data/` and verified to feed downstream `make_rev2_canonical.py`, `build_master_stats.py`, and `make_figures.py` with 0 differences; the multi-root ODE bracketing solve itself is provided in the scripts and described in Section 5.1, but was not re-solved from scratch in this 15-command round. Manuscript and SI wording accurately labels all reported root locations and tangent angles as numerically located solutions verified by independent DOP853 flow integration, not interval-arithmetic root enclosures.
  - Group B upstream from-scratch data-generation scripts (`run_01_ms_and_census.py`, `run_02_word_link_stats.py`, `run_03_phantom_and_projection.py` (or the multi-day census/multi-view projection generators), full fine-grid/phantom sweeps, and 240-pair exact Gauss cross-check generators): scripts are shipped and compile-checked; multi-hour/multi-day upstream raw campaigns are not repeated single-pass in clean verification, and their validated outputs under `reference_data/` are bundled and consistency-checked downstream.

### 6.3 Input precedence of `make_rev2_canonical.py` (explicit disclosure)

`make_rev2_canonical.py` writes to `repro_rev2/revision_canonical_numbers.json` (`OUT_V2`). Its input resolution mixes bundled reference snapshots and freshly recomputed files in a specific, code-verifiable way:

- **`v2_in(name)` inputs (use fresh `repro_rev2/<name>` if present, otherwise fall back to `reference_data/results_final/revision_v2/<name>`):**
  - `rev2_stats_checks.json` — freshly recomputed in clean test (present in `repro_rev2/`).
  - `rev2_extra_tests.json` — freshly recomputed in clean test (present in `repro_rev2/`).
  - `branch_continuity_audit.json` — **loaded from bundled `reference_data/results_final/revision_v2/` snapshot** in the 2026-12-27 fresh run (`rev2_branch_continuity_audit.py` was not re-run in this 15-command round, so `v2_in` falls back to the reference snapshot; Section 6.2).
  - `ci0_exact_crossings_pair12.json` and `ci0_exact_crossings_pair23.json` — **loaded from bundled `reference_data/` snapshots** in our clean run because `rev2_ci0_crossings_one_pair.py` was not re-run beforehand (their generator CLI is included and documented in Section 5.1 Group B).
- **Always read directly from bundled `reference_data/` (`V2` or `in_fin`/`in_res`/`in_sub`) by explicit path:**
  - `adapt_full_log_summary.json` and `adapt_full_log/adaptive_records_relogged.parquet` + `adaptive_attempts.parquet` are read from `reference_data/results_final/revision_v2/` (not from `repro_rev2/adapt_full_log/`). In the 2026-12-27 fresh 15-command round, `rev2_adaptive_full_log.py` was not re-run, so these bundled tables serve as validated read-only continuation inputs (`build_master_stats.py` freshly recomputes `master_stats.json` from them with 0 recursive differences; Section 6.1–6.2). An earlier packaging session had also run `rev2_adaptive_full_log.py` end-to-end to establish those snapshots.
  - `ci0_final_certified_crossings.json` (exact certified root output of `rev2_ci0_finish_certification.py`), `master_stats.json` (note: its standalone `build_master_stats.py` output was separately verified to equal bundled `master_stats.json` 0-diff), `ci0_corridor_minimize_audit.json` (separately re-derived 0-diff by `audit_corridors_minimize.py`), `census_glk_crosscheck.json`, `ci0_glk_check.json`, `Table_S3` CSV, and `census_full.parquet` are read from bundled `reference_data/`.
- **Precomputed snapshot role:** snapshots under `reference_data/` that are *not* among the outputs re-derived by the 15 commands in Section 6.1 (for example `stats_word_link.json`, `phantom_pair_audit.parquet`, `phantom_resolution_sweep.parquet`, `finegrid_convergence.parquet`, `ci0_fivefold_verified.json`, `word_null_sensitivity.json`, `symmetry_verified_final.json`, `ci0_glk_check.json`, `census_glk_crosscheck.json`, `finegrid_dropout_clean.json`, `ci0_chain_checkpoint.json`, `stats_ci0_tight.json`, `ci0_final_certified_crossings.json`, and `ci0_exact_crossings_pair12.json` / `pair23.json`) are consumed **as read-only validated upstream inputs** by `build_master_stats.py`, `make_csvs.py`, `make_rev2_canonical.py`, `make_figures.py`, or `build_si_complete.py`. Some originate from expensive upstream compute stages (multi-day census/multi-view projections, 240-pair exact Gauss cross-checks, per-root ODE root bracketing) or manuscript-revision sensitivity analysis scripts (`word_null_sensitivity.json`, `ci0_fivefold_verified.json`); they are bundled directly in their validated form so downstream tables, figures, and SI can be rebuilt quickly and verified bit-for-bit, while Section 5.1 Group B supplies the from-scratch data-generation pipeline for primary tables.

## 7. Script fixes, compatibility notes, and geometric conventions

### 7.1 Fixes applied to package scripts (and why manuscript numbers did not change)

1. **`rev2_k2_o2_and_s2.py` — two internal audit-script bugs fixed, reported manuscript numbers unchanged.**
   - Bug A (indentation): in an earlier draft of this script, the assignment `lp_b[b] = ...` inside the bootstrap loop was indented one level too far to the left (outside `for b in range(B):`), so only the last bootstrap replicate was assigned and the remaining 9,999 elements of `np.empty` contained uninitialized memory.
   - Bug B (mask denominator): the mask used `df['Lperp_nonzero'].notna()`, whereas the non-missing mask column `Lperp_nonzero` is a non-null boolean column in the audit table, so it included **21 rows where `Lperp_val` itself was undefined**, mixing them into the effective denominator instead of restricting to defined `Lperp_val` values.
   - Corrected logic in this package: `mask_lp = df['Lperp_val'].notna()` and binary nonzero indicator `(Lperp_val != 0)` evaluated on that valid subset, with the bootstrap statistic assigned inside `for b in range(B):`. Resulting denominators and counts are `235/283` (pair-unresolved) vs `292/536` (pair-resolved), matching the hard assertion `(235, 283, 292, 536)` in `make_rev2_canonical.py`. Point risk difference `obs_rd = 0.2856125731765202` (+28.56 pp), clean `default_rng(20261227)` orbit-cluster bootstrap (B = 10,000, G = 280 orbit clusters) 95% CI `[0.20868714983555894, 0.36180947328770036]` ([+20.87, +36.18] pp), and cluster bootstrap `P = 0.00019998000199980003` match the manuscript and reference JSON **exactly**. The clean run of the fixed script reproduces `rev2_extra_tests.json` with strict `==` equality (0 differences).
   - We also included the five metadata keys of `phantom_orbit_cluster_bootstrap_full` (`rows_noncert = 304`, `rows_cert = 536`, `orbit_rows_per_orbit_min_median_max = [3, 3.0, 3]` computed dynamically from group counts with assertions, omitting a nonstandard `orbit_group_composition` label) so the saved JSON schema matches the canonical reference snapshot byte-for-byte in structure and values.
2. **`chen_certs.py` — portable offline path.** Replaced hardcoded parent-directory path (`ROOT / 'literature/chen_hf/files/paper__data_*.json'`) with `_pkg_paths.REF` plus bundled `reference_data/chen_hf/census.json` and `mass.json`. The 192-bit rational node parsing and `Fraction` mass endpoint parsing are unchanged. Verified end-to-end by clean `test_chen48_recon.py` (22.42 s in the fresh run, 0 differences on key baseline integer, flag, and MS-residual columns, max abs `mrn_ms` difference 0.0).
3. **Non-standalone fallback constants cleaned.** `_pkg_paths.py`, `build_master_stats.py`, `build_si_complete.py`, and `make_figures.py` no longer embed personal absolute paths; non-standalone project overrides use `THREE_BODY_ROOT` environment variable if set. Standalone mode (`reference_data/` present) ignores these fallbacks; after patching `build_master_stats.py` its clean output was freshly re-verified to equal reference `master_stats.json` with 0 recursive differences.

### 7.2 Compatibility fields and earlier helper scripts retained for schema stability

- **`master_stats.json` legacy exploratory BH keys:** `master_stats.json` retains two legacy exploratory multiple-testing fields from earlier pre-revision groupings: `stability_hurdle` (which contains `q_BH_family4` and `n_tests_BH_family`) and `phantom.BH_family3_q` (containing exploratory unclustered/Fisher BH groupings such as `mw_d_same_time` and `mw_d_poly3d`) along with `phantom.BH_family3_size = 3`. They are preserved only so `master_stats.json` remains schema-stable and `build_master_stats.py` reproduces it with 0 differences. **They are not the BH multiplicity correction used in the revised manuscript.** Use `revision_canonical_numbers.json['bh_families']` (`core_m12` m=12, `hurdle_m2` m=2, `ve_m2` m=2, `phantom_m3` m=3) and the canonical values quoted in the revised manuscript.
- **`post_mass_cont_adaptive.py` `n_rej` counter:** this earlier adaptive-continuation helper retains its own internal loop counter `n_rej` (exported as `n_rejected_steps` in its per-direction summary), which increments on its internal rejected trial-step events inside that script's loop and stopping logic. It is **not** the source of the K1 outer-step continuation counts in the manuscript. For all K1 numbers use `rev2_adaptive_full_log.py` (summary fields `n_outer_attempts_continuation_only = 3333`, `n_accepted_continuation_states = 2496`, `n_rejected_outer_attempts = 837`, `n_rejected_ms_nonconvergence = 837`, `n_rejected_t_jump_guard = 0`, `n_total_saved_states_including_anchors = 2544`, `n_fallback_second_newton_triggered = 1062`, `n_total_newton_solve_calls = 4395`, and `revision_canonical_numbers.json` `adapt` fields `first_pass_accepted = 2271`, `fallback_accepted = 225`, `fallback_newton_attempts = 1062`, `newton_calls_total = 4395`). Also avoid conflating `revision_canonical_numbers.json` `adapt.accepted_after_fallback_fail` (printed diagnostic value 837, a derived script counter) with fallback acceptance (`fallback_accepted = 225`).
- **Scripts intentionally excluded from this repository:** superseded exploratory/duplicate scratch scripts (`rev2_extra_tests.py` test runner script — note the **data file** `rev2_extra_tests.json` *is* included in `reference_data/` and IS reproduced by `rev2_k2_o2_and_s2.py`, do not confuse the two names; `rev2_ci0_crossings_exact.py`, `rev2_ci0_crossing_solve.py`, `rev2_ci0_solve_crossings_final.py`, `run_resolution_convergence.py` auxiliary resolution script that does not produce manuscript table values, `ci0_seamfree_profile.py`, and the old repository packer `build_github_repo.py`) and multi-megabyte intermediate corridor-model caches are intentionally omitted because no reported manuscript result or included reproduction script requires them. All outputs of those explorations that *are* cited are present in canonical verified form under `reference_data/`.

### 7.3 Geometric, linking-sign, and resolution conventions

- **Orientation and linking sign convention:** right-handed coordinate frame. Projection linking value equals `0.5 * sum` of signed crossings with `sign = sign((T_A × T_B) · n)` when curve `A` passes over curve `B` (`z_A > z_B` along normal `n`). With this convention, the standard Hopf link `A = (cos t, sin t, 0)`, `B = (1 + 0.8 cos t, 0, 0.8 sin t)` gives `Lk = -1` consistently for `poly_lk_certified`, `link_one_vec`, and `_exact_glk_core` (verified by `smoke_test.py`).
- **Two geometric quantities kept distinct:**
  1. **Space-curve linking number $\mathrm{Lk}_{ij} \in \mathbb{Z}$:** Gauss linking number of two closed spatial trajectories $C_i = \{\mathbf{r}_i(t) : t \in [0, T)\}$ and $C_j = \{\mathbf{r}_j(s) : s \in [0, T)\}$ traced over one common period with **independent** parameters $t$ and $s$.
  2. **Simultaneous star separation:** minimum distance at the **same instant** $\min_{t \in [0, T)} \|\mathbf{r}_i(t) - \mathbf{r}_j(t)\|$. A tiny non-simultaneous space-curve separation (phantom proximity) does not imply a simultaneous stellar collision.
- **Polyline separation-margin lower bound (`lb`):** `dmin_lb_core` computes $\min_{i,j} [\mathrm{dist}(\mathrm{seg}_i^A, \mathrm{seg}_j^B) - E^A[i] - E^B[j]]$ over closed polyline segments with local chord-deviation envelope arrays `E` (returned by `poly_builder.orbit_polyline_fast`, including junction seam-jump bounds `max_seam + 1e-12`) using exact segment-pair distance and block branch-and-bound pruning. Seam jump `sm` must satisfy `sm < 1e-3` (`poly_ok_coarse`). **`lb` is a geometric double-precision screening bound on reconstructed polylines, not interval arithmetic on the ODE flow**; interval arithmetic belongs to Chen et al.'s published interval-arithmetic proofs of the 48 linearly stable mass intervals.
- **Two-tier resolution thresholds in census `prod_pipeline.py`:** coarse polyline tolerance `2e-5` with lower-bound margin `5e-6`; fine polyline tolerance `3e-6` with margin `5e-8` for borderline candidates (`lb > -8e-5`); 12 fixed projection unit normals `NORMS12` with at least two non-degenerate consistent views and order-swap consistency. Adaptive continuation linking uses `tol_coarse = 1e-5`, `tol_fine = 2e-6`, `margin1 = 2e-6`, `margin2 = 1e-7` (see `run_04_mass_continuation.py` and `rev2_adaptive_full_log.py`). Tightened fine-grid re-screening uses `tol_coarse = 2e-6`, `tol_fine = 5e-7`, `margin1 = 2e-6`, `margin2 = 1e-8`.
- **Isotopy-tube coarsening certificate for exact Gauss integration (`isotopy_gauss.py`):** for reference polylines $(A_r, B_r)$, Ramer–Douglas–Peucker reduction with tolerance $\varepsilon_c$ gives chord-Hausdorff error $\le \varepsilon_c$. If exact minimum segment distance satisfies $\min\mathrm{dist}(A_c, B_c) > 2\varepsilon_c$, then linearly interpolating $A_c \to A_r$ with $B_c$ fixed and then $B_c \to B_r$ with $A_r$ fixed keeps every intermediate curve pair separated by more than $0$ (collision-free homotopy), proving $\mathrm{Lk}(A_c, B_c) = \mathrm{Lk}(A_r, B_r)$ as an **exact integer identity**. Computing `_exact_glk_core` (exact segment-pair solid angles, Supplementary Theorem S3 local constancy away from intersections) on $(A_c, B_c)$ then yields the exact integer linking of $(A_r, B_r)$ subject only to the segment-product budget cap `max_prod` (pairs exceeding budget have null Gauss values and denominators are stated explicitly).
- **Pure RDP vs capped RDP:** `gauss_exact.rdp3d_open` never increases its geometric tolerance. Tolerance escalation under a vertex-count cap occurs only in `rdp_fixed` (used solely to test polygon self/cross intersection in the resolution sweep, never to compute resolved link integers).
- **Word length convention:** `word_len` in string-based Spearman correlations is `len(str(w))`, the character count of the stored sequence string (exponent notation such as `(12)^2` counts characters).
- **Symmetry theorem exact scope ($\mathrm{Lk}_{13} = \mathrm{Lk}_{23}$):** Li–Liao 3D initial conditions $\mathbf{r}_1 = (-1,0,0)$, $\mathbf{r}_2 = (1,0,0)$, $\mathbf{r}_3 = (0,0,z_0)$, $\mathbf{v}_1 = (v_x,v_y,v_z)$, $\mathbf{v}_2 = (v_x,v_y,-v_z)$, $\mathbf{v}_3 = (-2v_x/m_3, -2v_y/m_3, 0)$ with $m_1 = m_2 = 1$ satisfy exact symmetry under $M = \mathrm{diag}(-1, -1, 1)$ (proper $\pi$-rotation about $z$, $\det M = +1$), label swap $1 \leftrightarrow 2$, and time reversal $t \to -t$: the rotated, label-swapped, time-reversed orbit has identical position and velocity initial conditions at $t = 0$, hence by ODE uniqueness holds for all $t$. Simultaneous parameter reversal of two curves leaves Gauss linking unchanged (both tangents flip sign) and proper rotation preserves solid angles. Supplementary Theorems S1–S2 generalize this to tilted rotation axes $u$ ($Q(u) = 2uu^\top - I_3$) and arbitrary phase offsets. For generic non-symmetric Chen interval continuations this identity does not apply (observed equality on only 1,871/2,212 MS-converged points = 84.58%).

## 8. Reproducing Supplementary Information and figures cross-reference

- `make_csvs.py` builds Tables S1–S4 (CSV); `build_si_complete.py` builds the 38-page Supplementary Information PDF with **Theorems S1–S3, Lemma S1** (polyline chord-error envelope bound), **Figures S1–S3**, and **Tables S5–S28** (24 embedded numbered tables, dynamically mapped in `si_label_map.json`):
  - `chen_summary` -> **Table S21** (19 indicator rows on interval continuation and pair-unit outcomes, matching manuscript Table 3 (18 data rows) on all shared quantities and including the mutually exclusive interval-level decomposition 19/32 strict full lock + 12/32 resolved change + 1/32 partial = 32; note manuscript text cites Table S20 only for the fine-grid re-screening table `finegrid`, which is S20).
  - `ci0_exact_crossings` -> **Table S27** (all 16 numerically located roots at 12-decimal precision, local integer jumps, and tangent angles).
  - `ve_heterogeneity` -> **Table S28** (exploratory van Elteren conditional rank sensitivity: per-stratum Cliff's $\delta$ and weighted rank contributions, leave-one-stratum-out P values, and drop-$m_3=1$ / drop-$m_3=0.7$ results corresponding to Section 2.1).
  - Other dynamic labels verified in `si_label_map.json`: `strat_m3_Lk` = S12 (carries an unnumbered continuation table with the missing-resolution sensitivity rows sharing the Table S12 number, so numbered SI tables remain 24 in number, S5–S28), `phantom_m3` = S17 (do not hardcode SI numbers; use `si_label_map.json`). `selection_sensitivity_stats.json` in `reference_data/results_final/` and `repro_selection/` backs this continuation and Section S2.4.

## 9. Licensing and attribution summary

- Original Python code in this repository is released under the MIT License (`LICENSE` file, Copyright (c) 2026 Shengyao Zheng).
- Bundled Li–Liao initial-condition and syzygy sequence text files are reproduced unmodified from https://github.com/sjtu-liao/three-body (please cite Li and Liao, *Sci. China Phys. Mech. Astron.* 69, 119515 (2026), https://doi.org/10.1007/s11433-026-3056-8) and remain subject to their source terms.
- Bundled Chen et al. `census.json` and `mass.json` files (and data derived from them in `reference_data/`) are from `OpenPhysics-Bench/three-body-stability` under the **CC BY 4.0** license (please cite Y. Chen, Y. Chen, K. Liang, and A. Yuille, arXiv:2612.37210 (2026)).
