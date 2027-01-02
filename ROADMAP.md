# Roadmap

`backtest-audit` answers one question before capital is committed:
*how much of this backtest should I believe?* The MVP was built in four stages.

Status legend: `[x]` done, `[ ]` planned.

**Released:** 0.1.0 completes the MVP (stages A-D); 0.2.0 adds the compiled
CSCV kernel (stage E) and Sharpe-ratio inference under serial dependence; 0.3.0
handles correlated configurations (effective number of trials, max-T haircut,
shared-edge PBO grade); 0.4.0 adds the step-down and bootstrap max-T, the
long-run correlation of the trials and charts in the HTML report; 0.5.0 aligns
configurations that trade the same signal at different delays; 0.6.0 adds
combinatorial purged cross-validation and grades its paths; 0.7.0 adds pandas
accessors, the Nadeau-Bengio correction of the CPCV PSR and capacity under
other impact coefficients; 0.8.0 adds the Newey-West bandwidth for the HAC
errors of the audit; 0.9.0 adds market impact that decays over time; 0.10.0
adds capacity under per-asset errors in volatility and volume; 0.11.0
calibrates the block length of the studentized interval.

**Next up:** the ideas below.

**Pending:** the release tags v0.1.0 to v0.11.0 and their GitHub releases. The
scheduled runs cannot push tags (the push is refused), so the CHANGELOG
compare links stay broken until the tags are created by hand on the
`Release x.y.z` commits.

## Stage A - Overfitting auditor (done)

Given the returns of every strategy variant that was tried:

- [x] Project skeleton, CI, Sharpe-ratio / moment helpers (`backtest_audit.stats`)
- [x] Probabilistic Sharpe ratio (PSR) - Bailey & Lopez de Prado (2012)
- [x] Minimum track record length (MinTRL) - Bailey & Lopez de Prado (2012)
- [x] Expected maximum Sharpe ratio under the null + deflated Sharpe ratio (DSR) -
      Bailey & Lopez de Prado (2014)
- [x] Probability of backtest overfitting via CSCV (PBO) - Bailey, Borwein,
      Lopez de Prado & Zhu (2017)
- [x] Multiple-testing Sharpe haircuts (Bonferroni, Sidak, Holm, BH, BHY) - Harvey & Liu (2015)
- [x] `audit_overfitting()` one-call graded summary of the above

## Stage B - Look-ahead / leakage checks (done)

- [x] Shift test: re-time the signal with extra execution delay and flag edges
      that collapse after one bar (`signal_delay_profile`)
- [x] Future-perturbation test: perturb data after time t and check that signals
      at time <= t do not change (`future_perturbation_test`)
- [x] Survivorship hints (universe that never shrinks, no delisted assets) -
      `survivorship_hints`

## Stage C - Transaction-cost & slippage sensitivity (done)

- [x] Turnover estimation from positions (`turnover`)
- [x] Sharpe / return as a function of per-trade cost (bps) and break-even cost
      (`cost_sensitivity`)
- [x] Slippage models: fixed bps, half-spread, square-root / linear market
      impact from volume participation (`SlippageModel`)
- [x] Capacity: net Sharpe ratio as a function of capital, break-even and
      P&L-maximising capital, capacity at a target Sharpe (`capacity_curve`)

## Stage D - Report card + CLI (done)

- [x] `AuditReport` aggregating stages A-C with pass/warn/fail grades
      (`audit_backtest`)
- [x] Markdown and self-contained HTML renderers
- [x] `backtest-audit` CLI reading CSV/Parquet returns
- [x] End-to-end example on bundled synthetic data in the README (`examples/`)

## Stage E - C++ core (done)

- [x] Profile CSCV and record baseline timings for `S` in {12, 16, 20} and `N` up to 1,000
      (`benchmarks/bench_cscv.py`, docs/design.md section 3)
- [x] Remove the full-row OOS ranking found by the profile (2.0-2.6x on the NumPy path)
- [x] Compute the block sums once per run in the NumPy path (1.2-1.4x at `S = 20`)
- [x] C++20 core for the CSCV split loop, built with scikit-build-core + CMake and bound
      with nanobind; the NumPy path stays as the fallback and the reference
- [x] C++ unit tests (GoogleTest via FetchContent, ASan + UBSan preset) and Python tests
      that compare both paths; CI for GCC, Clang and the pure-Python install
- [x] Measured timings for both backends (2-4x, docs/design.md section 3)
- [x] Revolving-door enumeration of the IS half-sets: `O(N)` instead of `O(S N / 2)`
      per split for the IS sums, output order kept by ranking each combination,
      periodic rebuild against round-off (1.1-1.3x; square roots now dominate)
- [x] Select and rank on `sign(m) m^2 / v` so only the two reported Sharpe ratios
      need a square root (1.4-1.6x); parity with NumPy defined and tested: exact and
      power-of-two ties stay ties, other orders agree outside last-bit near-ties
- [x] Treat Sharpe ratios within an absolute tolerance (`tie_tolerance`, `1e-9`) as
      tied in both paths, so copies of a trial at different leverage share a rank
      instead of being ordered by round-off; bounds and timings in docs/design.md,
      section 3, "Tie tolerance"
- [x] Threads over disjoint ranges of splits: each thread unranks its start in
      revolving-door order; ranges begin on rebuild boundaries, so results are
      bit-identical to one thread (`n_jobs`, `--jobs`; 1.6-1.9x on two cores);
      ThreadSanitizer preset in CI
- [x] Exact zero-variance check for halves of flat (all-zero) blocks in the kernel,
      which swapped sums could miss
- [x] Wheels in CI (cibuildwheel): Linux x86_64 / aarch64, macOS arm64, Windows x86_64,
      CPython 3.10-3.13, each tested with `--require-kernel`; sdist installed and tested

## Serial dependence (post-MVP, done)

- [x] Stationary bootstrap (Politis & Romano 1994) with the Politis-White block length
      (`optimal_block_length`, `stationary_bootstrap_indices`)
- [x] Percentile confidence interval and bootstrap standard error of the Sharpe ratio,
      next to the i.i.d. standard error (`sharpe_confidence_interval`)
- [x] HAC standard error of the Sharpe ratio: quadratic-spectral kernel with Andrews'
      bandwidth on the delta-method influence series; prewhitening opt-in after it
      overstated the error of overlapping returns by 30-45% (`sharpe_hac_standard_error`)
- [x] Studentized circular-block interval (Ledoit & Wolf 2008) for better small-sample
      coverage (`method="studentized"`); coverage tables in docs/design.md, section 2
- [x] Report the standard-error ratio in `audit_overfitting` / the report card and warn
      when PSR and MinTRL rely on an i.i.d. error that is too small (`serial_dependence`
      check, DSR and MinTRL recomputed with the HAC error; docs/design.md, section 5)
- [x] Opt-in HAC grading: `audit_overfitting(..., standard_error="hac")` grades PSR,
      DSR, MinTRL and the haircut with the HAC error instead of the i.i.d. one
      (`--standard-error hac`)
- [x] Release 0.2.0 (compiled kernel, serial dependence)

## 0.3.0 (done)

- [x] Grade PBO together with the OOS loss probability of the IS winner: a failing
      PBO is `warn` when the winner loses money in at most 5% of OOS halves, so a
      family with a shared edge is not graded like a fluke (docs/design.md, section 3)
- [x] Bootstrap interval of the selected Sharpe ratio in the report card and the CLI
      (`interval=`, `--interval percentile|studentized`, `--seed`); reported, not graded
- [x] Overfitting numbers in the report's JSON
- [x] Effective number of trials for correlated configurations: the DSR benchmark
      simulated from the trials' correlation matrix (`effective_number_of_trials`,
      `--effective-trials`); clustering was prototyped and rejected because even the
      exact number of groups is anti-conservative (docs/design.md, section 2)
- [x] Family-wise haircut for correlated configurations: simulated single-step max-T
      (`haircut_method="maxt"`, `--haircut-method maxt`), importance sampling in the
      tail; holds 5% family-wise error where Bonferroni falls to 0-1% on correlated
      families (docs/design.md, section 4)
- [x] Release 0.3.0 (correlated configurations)

## 0.4.0 (done)

- [x] Step-down max-T (Westfall & Young 1993) for more power on the second-best and
      later configurations (`haircut_method="maxt_stepdown"`); measured gain on the
      weakest real group from 0.6 to 11 points, depending on how much of the family
      is rejected first (docs/design.md, section 4)
- [x] Inline SVG charts in the HTML report: Sharpe ratio against delay, cost and
      capital, exact curves with assumed cost, deployed capital and break-even
      marked (docs/design.md, section 9)
- [x] Distribution of the IS winner's OOS rank in the overfitting section, in bars
      of whole ranks so the shaded share equals the PBO (docs/design.md, section 9)
- [x] Bootstrap max-T (Romano & Wolf 2005), single-step and step-down, from
      circular-block resamples of the return matrix with HAC-studentized statistics
      (`bootstrap_haircut_sharpe_ratios`, `haircut_method="bootstrap_maxt"`); holds
      6.4% family-wise error on overlapping returns where the i.i.d. max-T rejects on
      92% of null paths (docs/design.md, section 4)
- [x] Long-run correlation of the trials (`long_run_correlation`, QS kernel with one
      bandwidth chosen from every element of the matrix) for the effective number of
      trials and the Gaussian max-T (`correlation="long_run"`,
      `--trial-correlation long_run`); a signal held for 1-5 bars counts as one test
      (FWER 2.8% -> 4.9%), lagged copies partly (1.1% -> 2.5%); docs/design.md, section 2
- [x] Release 0.4.0 (runner-up and bootstrap max-T, long-run correlation, charts)

## 0.5.0 (done)

- [x] Align lagged configurations before the long-run correlation
      (`lead_lag_offsets`, `max_lag=`): one offset per column from the largest
      cross-correlations, applied as a phase shift so the matrix stays a kernel
      estimate; copies 0-20 bars apart count as 12.2 trials instead of 47.1 (10
      exact), max-T FWER 1.4% -> 4.1% (docs/design.md, section 2)
- [x] `max_lag` in the audit, report and CLI (`trial_max_lag=`, `--trial-max-lag`);
      a lagged family's real edge fails the max-T haircut unaligned (p = 0.088) and
      passes aligned (p = 0.029); docs/design.md, section 5
- [x] Release 0.5.0 (lead-lag alignment)

## 0.6.0 (done)

- [x] Combinatorial purged cross-validation (`CombinatorialPurgedCV`): purged and
      embargoed splits, recombination into backtest paths, scikit-learn splitter;
      purging removes a per-bar Sharpe ratio of 0.048 faked by 20-bar labels on
      noise (docs/design.md, section 11)
- [x] CPCV paths in the report card: PSR of the path ensemble and share of losing
      paths, graded (`audit_backtest(cpcv_paths=...)`); null pass rate measured
      at 7% (docs/design.md, section 11)
- [x] CPCV section in the Markdown and HTML reports (path table, histogram of the
      path Sharpe ratios) and `--cpcv-paths` on the command line
- [x] Release 0.6.0 (CPCV splitter and graded paths)

## 0.7.0 (done)

- [x] pandas accessors `df.audit` / `s.audit` with labelled results and
      `periods_per_year` inferred from a `DatetimeIndex`, trading calendars
      included (docs/design.md, section 12)
- [x] Opt-in Nadeau-Bengio correction of the CPCV ensemble PSR
      (`cpcv_correction="nadeau_bengio"`): null pass rate 6% -> 3-4% on fitted
      models, at about 10 points of power (docs/design.md, section 11)
- [x] Capacity sensitivity to the impact coefficient: exact rescaling of the
      capacity curve (`with_impact_coef`, `impact_sensitivity`), every capacity
      scales like `Y ** (-1 / beta)`; report-card check at 1.5 times the model's
      `Y` and a shaded band in the HTML chart (docs/design.md, sections 8-9)
- [x] Wheels CI was red on macOS arm64: the step-down max-T closed-form test
      sat 3-4 Monte Carlo standard deviations low there (the 0.0148 noted
      earlier was a truncated 0.0163 in the log). Not a bias (40
      seeds agree with the closed form on macOS too): Accelerate returns a
      different eigenvector basis for the repeated eigenvalue of
      equicorrelated trials, so the same seed drew different vectors.
      Positive-definite correlation matrices are now factorised by Cholesky
      (unique factor), and the closed-form tests average four seeds
      (docs/design.md, section 2)
- [x] Release 0.7.0 (pandas accessors, CPCV correction, impact sensitivity)

## After 0.7.0

- [x] Reject CSCV halves constant at a non-zero value in both backends,
      decided once before the split loop from per-block minima and maxima;
      the per-split flat-block counters are gone (docs/design.md, section 3,
      "Constant halves")
- [x] Newey-West bandwidth for the HAC error (`bandwidth="newey_west"`,
      `newey_west_bandwidth`), checked against `arch`; with a pilot of
      `12 (T / 100)^(2/9)` lags it lifts the error on GARCH returns at a
      per-period Sharpe ratio of 0.5 from 0.69 to 0.85 of the simulated one
      (`T = 5,000`) and keeps the Andrews accuracy on overlapping returns
      (docs/design.md, section 2)
- [x] `hac_bandwidth=` in `audit_overfitting` / `audit_backtest` and
      `--hac-bandwidth`, so the report card can grade with the Newey-West
      error; PSR size on GARCH returns at a per-period Sharpe ratio of 0.5
      13.2% -> 8.6% (`T = 5,000`, docs/design.md, section 5)
- [x] Release 0.8.0 (Newey-West bandwidth in the audit, constant halves)

## After 0.8.0

- [x] Exponentially decaying market impact (`impact_half_life=`,
      `--impact-half-life`): each trade executed against what earlier trades
      left; capacity stays exact. Decay is not conservative: flipping
      strategies gain capacity, one that builds positions over ten bars keeps
      0.23-0.45 of it (docs/design.md, section 8)
- [x] Infinite break-even capital when decaying concave impact pays the
      strategy on average, instead of a power of a negative number
- [x] Record `impact_half_life` in `CapacityCurve`, the report's assumptions and
      the JSON report, which now carries the whole capacity curve (#11)
- [x] Power-law propagator `(1 + lag) ** -gamma` by FFT convolution
      (`impact_decay_exponent=`, `--impact-decay-exponent`), the kernel
      Gatheral (2010) allows with concave impact; at `gamma = 0.5` flipping
      strategies gain 1.6-2.0x the one-bar capacity, a position builder keeps
      0.43 of it (docs/design.md, section 8)
- [x] Release 0.9.0 (decaying impact, impact model in the JSON report)

## After 0.9.0

- [x] Capacity under per-asset errors in `sigma` and `V`
      (`capacity_uncertainty`): exact draws from per-asset impact moments;
      mean-one volume errors lower capacity by `exp(-(1 + beta) s_V^2 / 2)`
      at any universe size, the spread shrinks like `1 / sqrt(N_eff)` (#12,
      docs/design.md section 8)
- [x] Report card and CLI: `market_data_error` check of the deployed capital
      across draws (`volatility_error=`, `volume_error=`,
      `--volatility-error`, `--volume-error`), summary in the JSON report
      (docs/design.md section 9)
- [x] Release 0.10.0 (capacity under per-asset market-data errors)

## After 0.10.0

- [x] Calibrated block length for the studentized interval
      (`calibrated_block_length`, `block_length="calibrated"`,
      `interval="calibrated"`, `--interval calibrated`): Ledoit & Wolf's
      Algorithm 3.1 on AR(1) pseudo series; 20-bar overlaps at `T = 120`
      81% -> 93% coverage, little change where the plug-in length is
      already right (docs/design.md, section 2)
- [x] Studentized resamples from circular block sums, `O(T / b)` per
      resample: 16x faster at `T = 10,080`, same draws
- [x] Reject a studentized block as long as the series, and count
      resamples of one repeated block as `|t*| = inf` (both were ratios of
      round-off errors)
- [x] Release 0.11.0 (calibrated block length)

## After 0.11.0

- [x] AR(p) pseudo world for the calibration (`ar_order=`, Yule-Walker,
      order by AIC, roots capped at 0.97): measured on the coverage
      benchmark, AIC narrows intervals on 5-bar overlaps but under-covers
      them by as much as the AR(1) over-covers, and loses on 20-bar
      overlaps, so the AR(1) stays the default (#13, docs/design.md,
      section 2)
- [x] Smoothing the calibrated coverage curve before picking: measured and
      dropped. An isotonic fit changes the choice in up to 44% of
      calibrations without making it steadier, because 59-85% of the
      seed-to-seed error shifts every candidate alike
      (`benchmarks/calibration_stability.py`, #14, docs/design.md, section 2)
- [x] Bias-corrected AR(1) pseudo world (`bias_correct=True`,
      `(T r + 1) / (T - 4)`): +0.3-0.7 points on persistent returns at
      `T = 120`, within Monte Carlo error, so it stays opt-in
      (docs/design.md, section 2)

## Ideas (post-MVP)

- Configurations related at several lags at once (holding periods): one offset
  per column cannot line them up; measure whether a per-component bandwidth helps
- Close the rest of the GARCH gap (0.85 of the simulated error with the
  Newey-West bandwidth at `T = 5,000`): e.g. a separate bandwidth for the mean
  and variance terms of the influence series
- CPCV correction that also sees models which only learn a direction (sign of
  the training mean passes 7.9% of null samples with the Nadeau-Bengio factor)
  and overshoots less on fitted ones (docs/design.md, section 11)
- A pseudo world for the calibration that fits no parametric model (a
  stationary bootstrap of the returns); correcting the AR(1) for its bias
  did not close the shortfall on AR returns (93% at `T = 120`)
