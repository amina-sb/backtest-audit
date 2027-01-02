# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `calibrated_block_length(..., ar_order=...)`: the pseudo world can be an
  AR(p) of any order up to `min(10 log10(T), T / 5)`, or of the order chosen
  by AIC (`"aic"`), with its largest root capped at 0.97 and the model
  Sharpe ratio from the exact stationary variance.
  `BlockLengthCalibration.ar_order` gives the order. The default stays the
  AR(1): on 5-bar overlaps AIC narrows the intervals (1.21 -> 1.05 times the
  plug-in width at `T = 120`) but under-covers them (93.3%), and it loses
  1.6-2.4 points on 20-bar overlaps (docs/design.md, section 2).
- `--ar-order` in `benchmarks/calibrated_block_length.py`.
- `calibrated_block_length(..., bias_correct=True)`: the AR(1) coefficient
  of the pseudo world is corrected for its small-sample bias,
  `(T r + 1) / (T - 4)` in place of the lag-one autocorrelation `r`, and
  `BlockLengthCalibration.bias_corrected` records it. Opt-in: on the
  coverage benchmark it gains 0.3-0.7 points on persistent returns at
  `T = 120`, within Monte Carlo error, for intervals 2-8% wider.
- `--bias-correct` in `benchmarks/calibrated_block_length.py`,
  `benchmarks/ar1_bias.py` (the estimator's bias, simulated) and
  `benchmarks/calibration_stability.py` (how the chosen block length varies
  with the calibration seed; smoothing the coverage curve was measured and
  dropped, docs/design.md, section 2).

### Changed

- The AR(1) pseudo world is fitted by Yule-Walker (the lag-one sample
  autocorrelation) instead of least squares; calibrated coverage moves by at
  most 0.7 points on the benchmark rows.
- `BlockLengthCalibration.ar_coefficient` is replaced by `ar_coefficients`,
  a tuple of `a_1 .. a_p`.

## [0.11.0] - 2026-12-31

Block length of the studentized Sharpe-ratio interval calibrated for coverage.

### Added

- `calibrated_block_length(returns, ...)`: the block length of the
  studentized interval chosen by calibration (Ledoit & Wolf 2008, Algorithm
  3.1) on pseudo series from an AR(1) fitted to the returns, with the
  coverage of every candidate. `sharpe_confidence_interval(...,
  method="studentized", block_length="calibrated")` uses it.
- `interval="calibrated"` in `audit_overfitting` / `audit_backtest` and
  `--interval calibrated`; `SharpeInterval.block_length_choice` and `.label`
  say which rule chose the block length, in the reports and the JSON.
- `benchmarks/calibrated_block_length.py`: coverage of the plug-in and
  calibrated intervals; on 120 bars of 20-bar overlapping returns 81% -> 93%
  (docs/design.md, section 2).

### Changed

- The studentized interval evaluates each resample from the sums of the
  centred returns and their squares over its blocks, `O(T / b)` instead of
  `O(T)` per resample, with the same draws: 0.85 s -> 0.05 s for 5,000
  resamples at `T = 10,080`.

### Fixed

- A studentized resample made of one block repeated has no `t*`; it gave an
  arbitrary huge value from round-off and is now counted as infinite.
- `sharpe_confidence_interval(..., method="studentized")` with a block as
  long as the series: every resample was a rotation of the series, so `t*`
  was a ratio of round-off errors and the interval's width changed with the
  seed. It now raises; lengths above the series are no longer clipped to it.

## [0.10.0] - 2026-12-29

Capacity when each asset's volatility and volume are only estimates.

### Added

- `capacity_uncertainty(positions, returns, model, volatility_error=...,
  volume_error=...)`: break-even, P&L-maximising capacity, capacity at a
  target Sharpe ratio and the Sharpe ratio at a capital under independent,
  mean-one lognormal errors in each asset's `sigma` and `V`. Every draw is
  exact (per-asset impact moments, no re-run), with or without decay.
  `CapacityUncertainty.interval()`, `.summary()`, `.effective_assets` and
  `.break_even_approximation()` for wide universes.
- `benchmarks/capacity_uncertainty.py`: with 50% volume errors the median
  break-even capital is 17% below nominal at any universe size; the 5-95%
  band narrows from 0.30-3.00 times nominal on one asset to 0.78-0.88 on 500
  (docs/design.md, section 8).
- `audit_backtest(..., volatility_error=..., volume_error=...)` and
  `--volatility-error` / `--volume-error`: a `market_data_error` check in the
  capacity section warns when the deployed capital is above the
  P&L-maximising capital in more than 5% of the draws
  (`ReportThresholds.capacity_confidence`); `capacity_uncertainty` in the
  JSON report (`CapacityUncertainty.to_dict()`). Off by default.

## [0.9.0] - 2026-12-29

Market impact that decays over time instead of vanishing by the next bar,
exponentially or as a power law, and the capacity curve in the JSON report.

### Added

- `SlippageModel(..., impact_half_life=h)`: the price displacement of a
  trade decays by half every `h` bars instead of vanishing by the next bar,
  so a trade is executed against what earlier trades in the asset left
  (exponential propagator, Obizhaeva & Wang 2013). `SlippageModel.decay`
  gives the share left after one bar. The cost still scales like
  `K ** beta`, so the capacity curve, break-even capital and
  `with_impact_coef` stay exact.
- `--impact-half-life BARS` on the command line.
- `SlippageModel(..., impact_decay_exponent=gamma)`: power-law decay, a
  trade's displacement weighs `(1 + lag) ** -gamma` `lag` bars later
  (Bouchaud et al. 2004; Gatheral 2010). Computed by FFT convolution in
  `O(N T log T)`; exclusive with `impact_half_life`. `--impact-decay-exponent
  GAMMA` on the command line, `CapacityCurve.impact_decay_exponent`, and in
  the JSON report.
- `benchmarks/transient_impact.py --kernel power`: at `gamma = 0.5` the
  flipping strategies gain 1.6-2.0 times the one-bar capacity and the
  position builder keeps 0.43 of it (docs/design.md, section 8).
- `CapacityCurve.impact_half_life` and `CapacityCurve.impact_model`, a
  one-line description of the impact model; the report lists it among its
  assumptions.
- `CapacityCurve.to_dict()`, embedded as `capacity` in `AuditReport.to_dict()`
  and so in `--format json`: the capital grid, both capacities and the impact
  parameters. Before, the JSON had only the graded capacity checks.
- `benchmarks/transient_impact.py`: capacity by half-life for three trading
  styles. Strategies whose trades flip sign gain 1.1-3.3 times the one-bar
  capacity; one that builds positions over about ten bars keeps 0.23-0.45 of
  it (docs/design.md, section 8).

### Fixed

- `capacity_curve` reports an infinite break-even capital when the mean
  impact cost is negative, which decaying concave impact allows (Gatheral
  2010), instead of raising a negative number to the power `1 / beta` (a
  `TypeError` at `beta = 0.3`, a wrong finite capital at `beta = 0.5`).

## [0.8.0] - 2026-12-28

The Newey-West bandwidth for every HAC error in the audit, and constant CSCV
halves rejected in both backends.

### Added

- `newey_west_bandwidth`: Newey & West's (1994) nonparametric bandwidth for
  the QS kernel, from truncated autocovariance sums instead of an AR(1). The
  default pilot is `floor(12 (T / 100)^(2/9))` lags; their QS pilot
  (`pilot_lags=floor(4 (T / 100)^(2/25))`) reproduces `arch`'s
  `bandwidth_method="newey-west"` and is too short for 20-bar overlapping
  returns (0.72 of the simulated error at `T = 1,000`).
- `long_run_variance(..., bandwidth="newey_west")` and
  `sharpe_hac_standard_error(..., bandwidth=...)` (a number, `"andrews"`, the
  default, or `"newey_west"`). At a per-period Sharpe ratio of 0.5 on
  GARCH(1, 1) returns the Newey-West error is 0.85 of the simulated one at
  `T = 5,000`, the Andrews error 0.69 (`benchmarks/hac_bandwidth.py`,
  docs/design.md, section 2).
- `hac_bandwidth=` in `audit_overfitting`, `audit_backtest` and
  `CPCVAudit.from_paths`, and `--hac-bandwidth` on the command line: the
  bandwidth rule of every HAC error in the audit (the bootstrap max-T keeps
  the Andrews rule). Recorded in the JSON report and named in the checks.
  The PSR against the true Sharpe ratio exceeds 0.95 on 8.6% of GARCH paths
  with it, 13.2% with the Andrews rule (per-period Sharpe ratio 0.5,
  `T = 5,000`; `benchmarks/psr_size.py`, docs/design.md, section 5).

### Fixed

- CSCV rejects a configuration that is constant at a non-zero value in one
  half of a split (a fixed rate on half of the blocks), in both backends. Its
  variance from the block sums was round-off, so the split could return a
  Sharpe ratio near `1e7` instead of the zero-variance error. Decided once
  from per-block minima and maxima: some split is constant exactly when a
  configuration has `S / 2` blocks constant at one value (docs/design.md,
  section 3, "Constant halves").

### Changed

- The compiled kernel takes optional block minima and maxima
  (`BlockStats::min`, `max`) and checks for constant halves before the split
  loop. The per-split counters for flat blocks are gone, so an input with a
  single flat block no longer runs 12-14% slower at `S = 20`.

## [0.7.0] - 2026-12-25

pandas accessors, an opt-in correction of the CPCV ensemble PSR, capacity
under other impact coefficients, and seeded simulations that no longer depend
on the LAPACK build.

### Added

- pandas accessors (`import backtest_audit.accessor`): `s.audit` with `sharpe`,
  `psr` (`standard_error="iid"|"hac"`), `min_track_record_length` and
  `sharpe_interval`; `df.audit` with the same per configuration as labelled
  Series, `haircut` as a labelled table (max-T methods get the column
  correlation), `pbo` and `overfitting(selected=label)`. `periods_per_year` is
  inferred from a `DatetimeIndex` (`infer_periods_per_year`), which copes with
  trading calendars; NaN raises and names the columns (docs/design.md,
  section 12).
- `[pandas]` install extra.
- Opt-in correction of the CPCV ensemble PSR for training data shared between
  splits: `audit_backtest(cpcv_correction="nadeau_bengio")` takes the larger of
  the uncorrected error and the i.i.d. error times
  `CPCVPaths.nadeau_bengio_factor()` (Nadeau & Bengio 2003, with split means
  rebuilt by `CPCVPaths.split_mean_returns()`). Null pass rate 5.6-6.2% ->
  2.7-3.8% on fitted models, 10.1% -> 7.9% on one that only learns a direction
  (`benchmarks/cpcv_correction.py`, docs/design.md, section 11). Shown in the
  check detail, the CPCV table, the assumptions and the JSON (`correction`,
  `correction_factor`).
- Capacity under other impact coefficients: `CapacityCurve.with_impact_coef(Y)`
  rescales a curve exactly from its moments, and
  `CapacityCurve.impact_sensitivity()` tabulates break-even, P&L-maximising
  and target-Sharpe capacity and the net Sharpe ratio at a capital for `Y` in
  0.5-1.5 (`ImpactSensitivity`). `CapacityCurve.impact_coef` records the
  model's coefficient.
- `impact_coefficient` check in the report card's capacity section: warns when
  the deployed capital is above the P&L-maximising capital with the impact
  coefficient `ReportThresholds.impact_margin` (1.5) times the model's. The
  HTML capacity chart shades the curve between `Y / 1.5` and `1.5 Y`
  (docs/design.md, sections 8 and 9).

### Changed

- docs/design.md: known limitations moved to section 13.
- The capacity section can now warn on a strategy that previously passed, if
  its deployed capital is between 1/2.25 of the P&L-maximising capital and
  that capital (square-root impact).

### Fixed

- Seeded simulations (max-T p-values, the effective number of trials) gave
  different results with different LAPACK builds when the trials'
  correlation matrix had a repeated eigenvalue, e.g. equicorrelated trials:
  the eigenvector basis of that eigenvalue is not unique. Positive-definite
  matrices are now factorised by Cholesky, whose factor is unique; this was
  the macOS arm64 wheel test failure (docs/design.md, section 2).

## [0.6.0] - 2026-12-23

Combinatorial purged cross-validation for fitted models, and its paths graded in
the report card and the command line.

### Added

- `CombinatorialPurgedCV`: combinatorial purged cross-validation (Lopez de Prado
  2018, ch. 7 and 12). `splits(T, label_end=None)` gives the `C(N, k)` train/test
  splits with training rows purged where their label spans (`horizon=` or
  `label_end=`) overlap a test block and an `embargo=` after each block;
  `paths(T, test_returns)` recombines the test returns into `C(N - 1, k - 1)`
  backtest paths (`CPCVPaths`: path returns, Sharpe ratios, spread, share of
  losing paths). Also a scikit-learn splitter (`split`, `get_n_splits`).
- `benchmarks/cpcv_leakage.py`: with 20-bar labels, a model that leaks only
  through overlapping labels earns a per-bar Sharpe ratio of 0.048 from noise
  under plain combinatorial CV and -0.001 purged (docs/design.md, section 11).
- CPCV section in the report card: `audit_backtest(cpcv_paths=...)` grades the
  PSR of the equal-weight path ensemble (`cpcv_psr`) and the share of losing
  paths (`cpcv_losing_paths`: pass at none, fail above 30%); thresholds on
  `ReportThresholds`, result on `AuditReport.cpcv` (`CPCVAudit`) and in the
  JSON. `CPCVPaths.from_returns` builds paths from a saved `(T, n_paths)`
  matrix, `CPCVPaths.mean_returns` gives the ensemble.
- CPCV section in the Markdown and HTML reports: ensemble and path Sharpe ratios,
  losing count, CPCV thresholds in the footer, and in the HTML a histogram of
  the annualised path Sharpe ratios with zero and the ensemble marked.
- `--cpcv-paths FILE` on the command line, one column per path.
- `benchmarks/cpcv_grades.py`: grade frequencies on null, weak-edge and leaky
  models; the null pass rate is 7%, because cross-validated scores are
  correlated through shared training data (docs/design.md, section 11).

### Changed

- docs/design.md: known limitations moved to section 12.

## [0.5.0] - 2026-12-23

Lead-lag alignment of configurations that trade the same signal at different
delays, in the long-run correlation, the audit and the command line.

### Added

- `lead_lag_offsets`: the delay of each configuration relative to the others it
  copies, from each pair's largest cross-correlation over lags `-L..L` (tested at 1%,
  Bonferroni over the lags) and a maximum spanning tree over the related pairs.
- `long_run_correlation(..., max_lag=L)` and
  `effective_number_of_trials(..., correlation="long_run", max_lag=L)`: shift the
  columns by those offsets before the kernel estimate, so copies up to `L` bars apart
  have a long-run correlation near 1. Ten signals traded at delays 0, 5, ..., 20 count
  as 12.2 trials instead of 47.1 and the max-T family-wise error rises from 1.4% to
  4.1% at a 5% target; independent and overlapping families are unchanged
  (docs/design.md, section 2, "Lagged configurations").
- `EffectiveTrials.max_lag`, also in `to_dict()` and the summary.
- `trial_max_lag` in `audit_overfitting` and `audit_backtest`, and `--trial-max-lag`
  on the command line: the max-T haircuts (and, on the command line,
  `--effective-trials`) use the aligned long-run correlation. Needs
  `trial_correlation="long_run"`; recorded as `OverfittingAudit.trial_max_lag`, in the
  JSON report and in the haircut check's label. The report's effective-trials row and
  assumptions say when trials were aligned.

### Fixed

- `mypy` failed on `pbo.py` with the NumPy 2.5 stubs (float64 vs float in the
  degradation fit).

## [0.4.0] - 2026-12-22

Runner-up configurations and dependent returns in the family-wise haircut, the
long-run correlation of the trials, and charts in the HTML report.

### Added

- Step-down max-T (Westfall & Young 1993, algorithm 2.8):
  `maxt_adjusted_pvalues(..., step_down=True)`, `method="maxt_stepdown"` in
  `haircut_sharpe_ratios`, `haircut_method="maxt_stepdown"` in `audit_overfitting` and
  `audit_backtest`, and `--haircut-method maxt_stepdown`. The best configuration gets
  the single-step value; runner-ups get smaller adjusted p-values at the same
  family-wise error rate, which changes the audit when `selected` is not the best.
- `benchmarks/maxt_stepdown.py`: family-wise error and power of Holm, max-T and
  step-down max-T on families with several real edges (docs/design.md, section 4).
- The HTML report charts the annualised Sharpe ratio against extra execution
  delay, one-way cost and capital (log axis) as inline SVG, still with no
  scripts or external files. Cost and capacity curves are exact, not joined
  table rows; the assumed cost, deployed capital and break-even are marked.
  Markdown output is unchanged (docs/design.md, section 9, "Charts").
- The overfitting section of the HTML report charts the out-of-sample rank of the
  in-sample winner over the CSCV splits, with the share at or below the median (the
  PBO) shaded.
- Bootstrap max-T (Romano & Wolf 2005): `bootstrap_maxt_adjusted_pvalues` and
  `bootstrap_haircut_sharpe_ratios` take the null distribution of the configurations'
  HAC-studentized Sharpe ratios from circular-block resamples of the return matrix,
  single-step or step-down, for overlapping returns, volatility clustering and fat
  tails. `haircut_method="bootstrap_maxt"` / `"bootstrap_maxt_stepdown"` in
  `audit_overfitting` and `audit_backtest`, and the same values for
  `--haircut-method`.
- `benchmarks/bootstrap_maxt_fwer.py`: family-wise error of Holm, the Gaussian max-T
  and the bootstrap max-T on overlapping, GARCH and lead-lag families
  (docs/design.md, section 4, "Bootstrap max-T").
- `long_run_correlation`: the long-run (HAC) correlation of several return series,
  which is the null correlation of their Sharpe ratios when configurations are
  autocorrelated or related at a lag (one signal held for different periods or traded
  at several delays). Same QS estimator as `long_run_variance`, evaluated for all pairs
  in the frequency domain; `multivariate_bandwidth` chooses one bandwidth from every
  element of the matrix (Andrews 1991; Newey & West 1994), so lagged copies of white
  noise are seen.
- `effective_number_of_trials(..., correlation="long_run")`,
  `audit_overfitting(..., trial_correlation="long_run")` for the Gaussian max-T
  haircuts, the same in `audit_backtest`, and `--trial-correlation long_run`. The
  per-bar correlation stays the default.
- `benchmarks/long_run_correlation.py`: effective number of trials and max-T
  family-wise error with both correlations (docs/design.md, section 2, "Long-run
  correlation").

## [0.3.0] - 2026-12-18

Correlated configurations: the deflated Sharpe ratio and the family-wise haircut use
the correlation of the trials; the PBO grade recognises a shared edge.

### Changed

- `DeflatedSharpeResult.n_trials` is a float, so that it can hold an effective number
  of trials.

- The PBO check of `audit_overfitting` grades a PBO at or above `pbo_fail` as `warn`
  instead of `fail` when the in-sample winner lost money in at most 5% of the
  out-of-sample halves (`Thresholds.pbo_shared_edge_loss`; `None` restores the old
  grading). Families of configurations with a shared edge failed the check on about
  half of their paths at random. The bundled example's overfitting section is now
  `warn` and the command exits with status 0 on it.

### Added

- `OverfittingAudit.to_dict()` includes `pbo_prob_oos_loss`; the report footer states
  the shared-edge exception.
- `audit_overfitting(..., interval="percentile" | "studentized", seed=0)` and the same
  arguments on `audit_backtest`: a 95% block-bootstrap interval of the selected Sharpe
  ratio (`OverfittingAudit.sharpe_interval`), shown in every report format and not
  graded. `--interval` and `--seed` on the command line.
- `AuditReport.to_dict()` (and `-f json`) includes the overfitting audit's numbers under
  `overfitting`, not only its grades.
- `benchmarks/pbo_oos_loss.py`: PBO, OOS loss probability and grades by family of
  configurations (docs/design.md, section 3).
- `effective_number_of_trials` (`backtest_audit.trials`): the expected maximum Sharpe
  ratio of correlated unskilled trials, simulated from the correlation matrix of their
  returns, and the number of independent trials with the same expected maximum.
  `deflated_sharpe_ratio_from_trials` and `audit_overfitting` accept the result as
  `n_trials`; `--effective-trials` on the command line. The report card shows the
  effective count. `benchmarks/effective_trials.py` measures null and power rejection
  rates (docs/design.md, section 2, "Correlated trials").
- `deflated_sharpe_ratio_effective` and `expected_max_normal` as building blocks.
- `maxt_adjusted_pvalues` (`backtest_audit.haircut`): single-step max-T adjusted
  p-values (Westfall & Young 1993) for jointly normal statistics with a known
  correlation, simulated with an importance sampler in the tail.
  `haircut_sharpe_ratios(..., method="maxt", correlation=C)`,
  `audit_overfitting(haircut_method="maxt")` and `--haircut-method maxt` use it, so
  correlated configurations are no longer haircut as independent tests.
  `benchmarks/maxt_fwer.py` measures family-wise error and power against Bonferroni,
  Holm and BHY (docs/design.md, section 4, "Correlated tests: max-T").
- `OverfittingAudit.to_dict()` includes `haircut_method`.

### Fixed

- The `n_trials` documentation of `deflated_sharpe_ratio_from_trials`, `audit_overfitting`
  and `--n-trials` suggested passing a smaller count for correlated configurations. Paired
  with the cross-sectional Sharpe-ratio variance this is anti-conservative: with two
  groups of 50 configurations it rejected a true null 13-17% of the time at 95%.

## [0.2.0] - 2026-12-17

Compiled CSCV kernel (stage E) and Sharpe-ratio inference under serial dependence.

### Added

- `benchmarks/bench_cscv.py`: wall-time grid for `probability_of_backtest_overfitting`
  over `S` and `N`; baseline and current timings are in docs/design.md, section 3.
  `--backends numpy cpp` times both backends side by side.
- C++20 CSCV kernel for the Sharpe-ratio metric (`cpp/`), bound with nanobind as
  `backtest_audit._cscv`, with a GoogleTest suite and CMake presets for debug and
  ASan + UBSan builds. 2-4 times faster than the NumPy path, same results.
- `probability_of_backtest_overfitting(..., backend="auto" | "cpp" | "numpy")` and
  `PBOResult.backend`. `"auto"` uses the compiled kernel when it was built.
- CI builds and tests the C++ core with GCC and Clang, with and without sanitizers,
  checks clang-format, and runs the Python suite on an install without the extension.
- `probability_of_backtest_overfitting(..., tie_tolerance=1e-9)`: performance values
  within the tolerance count as tied, in the IS selection and the OOS rank, in both
  backends. `benchmarks/bench_cscv.py --tie-tolerance` times it against exact
  comparisons.
- `n_jobs` for `probability_of_backtest_overfitting`, `audit_overfitting` and
  `audit_backtest`, and `-j/--jobs` for the CLI: the compiled kernel splits the CSCV
  splits across threads, with results identical bit for bit to one thread. 1.6-1.9
  times faster on two cores for 100 or more configurations. Default 1.
- `tsan` CMake preset (ThreadSanitizer), run in CI; `bench_cscv.py --jobs`.
- Wheels built and tested in CI with cibuildwheel (Linux x86_64 and aarch64, macOS arm64,
  Windows x86_64; CPython 3.10-3.13), and an sdist that CI installs and tests.
- `pytest --require-kernel`: fail, instead of skipping the compiled-backend tests, when
  the C++ extension was not built.
- `backtest_audit.bootstrap`: `optimal_block_length` (Politis & White 2004, with the
  2009 correction), `stationary_bootstrap_indices` (Politis & Romano 1994) and
  `sharpe_confidence_interval`, a stationary-bootstrap percentile interval and
  standard error for the Sharpe ratio, reported against the i.i.d. standard error
  (`SharpeInterval.standard_error_ratio`).
- `sharpe_confidence_interval(..., method="studentized")`: the Ledoit & Wolf (2008)
  studentized circular-block-bootstrap interval, closer to nominal coverage than the
  percentile interval on short or persistent series (93% against 86.5% at 95% on
  120 bars of AR(1) returns with coefficient 0.5). `SharpeInterval.method`.
- `backtest_audit.hac`: `long_run_variance` (quadratic-spectral kernel, Andrews 1991
  bandwidth, optional Andrews & Monahan 1992 prewhitening) and
  `sharpe_hac_standard_error`, the delta-method HAC standard error of the Sharpe ratio.
- `circular_block_bootstrap_indices` and `optimal_block_length(..., kind="circular")`.
- `audit_overfitting` compares the i.i.d. Sharpe standard error behind PSR, DSR and
  MinTRL with the HAC one (`OverfittingAudit.sharpe_se_iid`, `sharpe_se_hac`,
  `se_ratio`), reports `dsr_hac` and `min_track_record_length_hac`, and adds a
  `serial_dependence` check that warns when the ratio exceeds
  `Thresholds.se_ratio_warn` (1.2). The report card shows the HAC numbers.
- `probabilistic_sharpe_ratio(..., standard_error=)` and
  `deflated_sharpe_ratio(..., standard_error=)` use a given standard error instead
  of the i.i.d. formula.
- `haircut_sharpe_ratios(..., standard_errors=)` and `sharpe_pvalues(..., standard_errors=)`:
  per-strategy standard errors in place of `1 / sqrt(T)`.
- `audit_overfitting(..., standard_error="hac")`, `audit_backtest(..., standard_error=)`
  and `--standard-error hac`: grade PSR, DSR, MinTRL and the haircut with HAC standard
  errors. The default stays `"iid"`.
- `benchmarks/se_ratio.py`: distribution of the standard-error ratio for i.i.d. and
  autocorrelated returns (docs/design.md, section 5).

### Fixed

- The compiled CSCV kernel now rejects every split where a configuration has only
  zero returns in one half, as the NumPy path does. It used to miss some of them,
  because its swapped-in sums need not cancel to exactly zero, and returned a Sharpe
  ratio made of round-off instead.

### Changed

- `probability_of_backtest_overfitting` computes only the selected configuration's
  OOS rank instead of ranking every OOS row: 2.0-2.6 times faster for 100 or more
  configurations, same results.
- The compiled CSCV kernel visits the splits in revolving-door order and updates
  the in-sample sums with one block swap per split instead of re-adding half the
  blocks, rebuilding them every 64 splits to bound round-off. 1.1-1.3 times faster;
  results and their order are unchanged.
- The compiled CSCV kernel selects and ranks trials on `sign(SR) SR^2 / (n - 1)`,
  computed without a square root, and takes square roots only for the two reported
  Sharpe ratios per split: 1.4-1.6 times faster for 100 or more configurations.
  Selections can differ from the NumPy path only where two Sharpe ratios agree to a
  few ulps (docs/design.md, section 3).
- CSCV results no longer depend on round-off when the trial matrix contains copies of a
  configuration at different leverage: such copies tie, as an identical copy always
  did, so selections and PBO are the same in both backends (with `T = 1,000`, `N = 6`,
  a 1.5x copy gave PBO 0.718 / 0.714 in C++ / NumPy, now 0.773 in both, as for an
  exact duplicate). The kernel is 5-10% slower for it. Pass `tie_tolerance=0` for the
  previous exact comparisons.
- The NumPy CSCV path computes the block sums once per run instead of once per chunk
  of 1,024 splits (1.2-1.4 times faster at `S = 20`).
- The package builds with scikit-build-core and CMake instead of hatchling. Installing
  needs a C++20 compiler unless `-Ccmake.define.BACKTEST_AUDIT_BUILD_PYTHON=OFF` is
  passed.

## [0.1.0] - 2026-12-10

First release: the MVP (stages A-D of the roadmap).

### Added

- Project skeleton: `src/` layout, `pyproject.toml`, MIT license, GitHub Actions CI with
  tests on Python 3.10-3.13, `ruff` lint and format checks and strict `mypy`.
- `backtest_audit.stats`: per-period Sharpe ratio, return moments (skewness and
  non-excess kurtosis), annualisation helpers and input validation.
- `backtest_audit.sharpe`: Sharpe-ratio standard error under skew and fat tails,
  probabilistic Sharpe ratio (PSR), minimum track record length (MinTRL),
  expected maximum Sharpe ratio of N trials and the deflated Sharpe ratio (DSR),
  including `deflated_sharpe_ratio_from_trials` for a `(T, N)` matrix of trial returns.
- `backtest_audit.pbo`: probability of backtest overfitting via combinatorially
  symmetric cross-validation, with a vectorised Sharpe-ratio path, custom metrics,
  per-split logits, OOS loss probability and IS-to-OOS degradation fit.
- `backtest_audit.haircut`: Harvey & Liu multiple-testing Sharpe-ratio haircuts with
  Bonferroni, Sidak, Holm, Benjamini-Hochberg and Benjamini-Hochberg-Yekutieli
  p-value adjustments, including accounting for tests whose results are missing.
- `audit_overfitting()`: one graded audit (pass / warn / fail) combining DSR, PBO,
  multiple-testing haircut and minimum track record length, with configurable
  `Thresholds`, a text `summary()` and JSON-friendly `to_dict()`.
- `backtest_audit.leakage.future_perturbation_test`: black-box look-ahead detection
  for signal pipelines (NumPy or pandas). Perturbs data after cut-offs in both
  directions and reports the earliest affected row and the leak horizon.
- `signal_delay_profile`: Sharpe ratio of a finished signal re-timed with -1 to
  `max_delay` bars of execution delay (single or multi-asset), with warnings for
  implausible Sharpe ratios and edges that collapse after one extra bar.
- `backtest_audit.survivorship.survivorship_hints`: entries, exits, gaps and universe
  size over time for a `(T, N)` asset panel, warning when a long history with many
  assets never loses a member.
- `backtest_audit.costs.turnover`: traded fraction of capital per bar from position
  weights (both legs of a rebalance, entry from cash).
- `cost_sensitivity`: net Sharpe ratio and mean return across one-way costs in bps,
  computed exactly from the moments of gross P&L and turnover, with break-even cost,
  annual turnover, holding period and `CostSensitivity.at()` for any cost.
- `backtest_audit.slippage.SlippageModel`: per-rebalance cost from commission, half the
  quoted spread and square-root (or linear) market impact, with market data per asset,
  per bar or as a panel; `.cost()` and `.participation()`.
- `capacity_curve`: exact net Sharpe ratio, mean return and cost drag as a function of
  capital, with break-even capital, P&L-maximising capital, peak participation and
  `CapacityCurve.capacity(target_sharpe)`.
- `backtest_audit.report.audit_backtest`: graded report card that runs every check its
  inputs allow (overfitting, execution timing, survivorship, costs against an assumed cost,
  capacity at a deployed capital) and returns an `AuditReport` with `summary()`,
  `section()`, and strict-JSON `to_dict()`; thresholds in `ReportThresholds`.
- `AuditReport.to_markdown()` and `AuditReport.to_html()`: Markdown and self-contained
  HTML (inline CSS, no scripts) renderings of the report with the supporting tables.
- `backtest-audit` command (also `python -m backtest_audit`): runs `audit_backtest` on
  CSV or Parquet files and writes text, Markdown, HTML or JSON; exit status 1 when the
  grade reaches `--fail-on`, 2 for bad input.
- `backtest_audit.readers.read_table`: numeric tables from CSV (standard library only) or
  Parquet (new `parquet` extra), with row-label detection and strict row alignment.
- `docs/design.md`: formulas, design decisions and known limitations of every check.
- `examples/`: a synthetic cross-sectional momentum research project (24 look-backs,
  12 stocks with a listing and two delistings) with its generator, run end to end by
  the README and the test suite.
- Returns may be NaN (asset not listed) wherever no position is held into the bar, in
  `cost_sensitivity`, `capacity_curve`, `signal_delay_profile`, `audit_backtest` and the
  CLI. A NaN return on a held position is an error that names the bar and asset (#3).
- The PBO check and the report's overfitting table show how often the in-sample winner
  loses money out of sample, next to PBO.

[Unreleased]: https://github.com/amina-sb/backtest-audit/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/amina-sb/backtest-audit/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/amina-sb/backtest-audit/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/amina-sb/backtest-audit/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/amina-sb/backtest-audit/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/amina-sb/backtest-audit/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/amina-sb/backtest-audit/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/amina-sb/backtest-audit/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/amina-sb/backtest-audit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/amina-sb/backtest-audit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/amina-sb/backtest-audit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/amina-sb/backtest-audit/releases/tag/v0.1.0
