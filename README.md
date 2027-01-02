# backtest-audit

Audit quantitative backtests before you trust them.

A backtest that looks great is usually the best of many attempts. If you tried
200 parameter combinations and kept the winner, its Sharpe ratio is biased
upward - sometimes entirely. `backtest-audit` turns the published statistics
for this problem into a small, tested Python library:

- **Overfitting** - how likely is it that the selected strategy is a fluke of
  the search? (deflated Sharpe ratio, probability of backtest overfitting,
  minimum track record length, multiple-testing haircuts, and a one-call
  graded audit)
- **Look-ahead leakage** - does the signal secretly use information from the
  future, or come from a survivor-only universe? (future-perturbation test,
  signal-delay profile, survivorship hints, combinatorial purged
  cross-validation for fitted models)
- **Cost sensitivity and capacity** - does the edge survive realistic trading
  costs, and at what size? (turnover, Sharpe ratio as a function of cost,
  break-even cost, spread and square-root market impact, capacity curve)
- **Report card** - every applicable check in one call, graded and rendered as
  Markdown, self-contained HTML or JSON, from Python or the `backtest-audit`
  command.

> Status: 0.11.0. The API may change before 1.0. See
> [ROADMAP.md](ROADMAP.md) for what is next and [CHANGELOG.md](CHANGELOG.md)
> for what changed.

## Install

```bash
pip install "backtest-audit @ git+https://github.com/amina-sb/backtest-audit"
```

Requires Python 3.10+, NumPy and SciPy; add `[pandas]` after the package
name for the `df.audit` accessor, or `[parquet]` to read Parquet files. Installing builds a small C++20 extension that
speeds up the PBO (tested with GCC 13 and Clang 18). Without a compiler, skip
it and everything runs on NumPy:

```bash
pip install "backtest-audit @ git+https://github.com/amina-sb/backtest-audit" \
  -Ccmake.define.BACKTEST_AUDIT_BUILD_PYTHON=OFF
```

To work on the code or run the bundled example:

```bash
git clone https://github.com/amina-sb/backtest-audit.git
cd backtest-audit
pip install -e ".[dev]"
```

## Quickstart

You tried 100 variants of a strategy and kept the best one. Is it real?

```python
import numpy as np
from backtest_audit import (
    deflated_sharpe_ratio_from_trials,
    min_track_record_length,
    probabilistic_sharpe_ratio,
)

# 100 variants with NO real edge, 4 years of daily returns (one column each)
rng = np.random.default_rng(7)
trials = rng.normal(0.0, 0.01, size=(1_000, 100))

res = deflated_sharpe_ratio_from_trials(trials)  # selects the best column
naive = probabilistic_sharpe_ratio(res.sharpe, res.n_obs, skew=res.skew, kurtosis=res.kurtosis)

print(f"best variant: daily SR={res.sharpe:.3f}")
print(f"PSR vs 0 (ignores the search): {naive:.3f}")
print(f"DSR (accounts for 100 trials): {res.dsr:.3f}  passed={res.passed()}")
print(f"track record needed for 95% confidence: "
      f"{min_track_record_length(res.sharpe, skew=res.skew, kurtosis=res.kurtosis):.0f} days")
```

```text
best variant: daily SR=0.083
PSR vs 0 (ignores the search): 0.996
DSR (accounts for 100 trials): 0.530  passed=False
track record needed for 95% confidence: 395 days
```

Taken alone, the winner looks significant (PSR 0.996). Once the 100 attempts
are accounted for, the deflated Sharpe ratio is a coin flip - exactly what you
expect from the best of 100 noise strategies.

### One-call audit

`audit_overfitting` runs every check above on the full matrix of trials and
grades the selected configuration (`pass` / `warn` / `fail`, thresholds
configurable via `Thresholds`):

```python
import numpy as np
from backtest_audit import audit_overfitting

rng = np.random.default_rng(1)
trials = rng.normal(0.0, 0.01, size=(2_000, 50))  # 8 years, 50 configurations
trials[:, 3] += 0.0015                            # configuration 3 has a real edge

audit = audit_overfitting(trials, periods_per_year=252)
print(audit.summary())
```

```text
Overfitting audit: PASS
  selected configuration : 3 of 50
  observations           : 2000
  Sharpe (annualised)    : 2.47
  PSR vs 0               : 1.000
  [PASS] deflated_sharpe_ratio: P(true SR > 0.0743, the expected best of 50 unskilled trials) = 1.000
  [PASS] probability_of_backtest_overfitting: IS winner ranked in the OOS bottom half in 0.0% of 12870 CSCV splits and lost money OOS in 0.0%
  [PASS] multiple_testing_haircut: BHY-adjusted p-value 0.0000; haircut SR 2.18 vs 2.47 annualised
  [PASS] min_track_record_length: 2000 observations vs minimum track record of 115
  [PASS] serial_dependence: HAC standard error is 1.01x the i.i.d. one used by PSR, DSR and MinTRL
```

Run the same call on the pure-noise matrix from the first example and the
grade is `FAIL`. `audit.to_dict()` returns a JSON-friendly version, and
`interval="studentized"` (or `"percentile"`, or `"calibrated"`) adds a
bootstrap interval of the selected Sharpe ratio to the result.

### Probability of backtest overfitting

The PBO asks a different question: if you split history into in-sample and
out-of-sample halves in every possible way, how often does the in-sample winner
land in the bottom half out-of-sample?

```python
import numpy as np
from backtest_audit import probability_of_backtest_overfitting

rng = np.random.default_rng(1)
noise = rng.normal(0.0, 0.01, size=(2_000, 50))   # 50 configurations, no edge
res = probability_of_backtest_overfitting(noise, n_splits=16)
print(f"noise only : PBO={res.pbo:.2f} over {res.n_combinations} splits")

edge = noise.copy()
edge[:, 3] += 0.0015                               # one configuration really works
res = probability_of_backtest_overfitting(edge, n_splits=16)
print(f"with edge  : PBO={res.pbo:.2f}, column 3 picked in "
      f"{res.selection_frequency[3]:.0%} of splits")
```

```text
noise only : PBO=0.59 over 12870 splits
with edge  : PBO=0.00, column 3 picked in 100% of splits
```

PBO says whether picking the in-sample winner helps, not whether the family
has an edge: configurations that all share one edge give a PBO around 0.5.
`res.prob_oos_loss` is how often the in-sample winner lost money
out-of-sample, and `audit_overfitting` grades a high PBO as `warn` rather than
`fail` when that is 5% or less (`Thresholds.pbo_shared_edge_loss`).

CSCV evaluates `C(S, S/2)` splits, 184,756 for `S = 20`. With the default
Sharpe-ratio metric they run in the compiled kernel when it was built
(`res.backend == "cpp"`), 4-8 times faster than the NumPy path on the machine
measured, with the same results; pass `backend="numpy"` to force the reference
implementation. `n_jobs=2` (or `-1` for every CPU) splits the work across
threads with bit-identical results; it is 1 by default so that audits run in
a process pool do not oversubscribe the machine. Sharpe ratios within `tie_tolerance` (default `1e-9`) count as
tied, so copies of a configuration at different leverage share a rank instead
of being ordered by round-off. Timings and the choice of tolerance are in
[docs/design.md](docs/design.md), section 3.

### Multiple-testing haircuts

Harvey & Liu's haircut turns each Sharpe ratio into a p-value, adjusts it for
the number of strategies tested, and maps it back to a Sharpe ratio:

```python
import numpy as np
from backtest_audit import haircut_sharpe_ratios

rng = np.random.default_rng(9)
trials = rng.normal(0.0, 0.01, size=(1_260, 100))  # 5 years, 100 strategies
trials[:, 0] += 0.0015                             # only strategy 0 is real
sharpes = trials.mean(0) / trials.std(0, ddof=1)

res = haircut_sharpe_ratios(sharpes, n_obs=1_260, method="bhy")
for i in np.argsort(-sharpes)[:3]:
    print(f"strategy {i:>2}: SR={sharpes[i]:.3f} -> haircut SR={res.haircut_sharpe[i]:.3f} "
          f"(adj. p={res.adjusted_p_value[i]:.3f})")
```

```text
strategy  0: SR=0.165 -> haircut SR=0.133 (adj. p=0.000)
strategy 42: SR=0.078 -> haircut SR=0.000 (adj. p=1.000)
strategy 67: SR=0.075 -> haircut SR=0.000 (adj. p=1.000)
```

The runner-up has a single-test p-value below 1%, yet after accounting for 100
tests it carries no evidence of skill; the real strategy keeps most of its Sharpe ratio.

### Correlated configurations

Twenty-five look-backs of one idea are not twenty-five independent trials.
`effective_number_of_trials` simulates the expected best Sharpe ratio of the
configurations under the null from the correlation of their returns, and the
DSR can be deflated against that instead of against `N` independent trials:

```python
import numpy as np
from backtest_audit import deflated_sharpe_ratio_from_trials, effective_number_of_trials

# 4 ideas, 25 variants of each (look-backs, thresholds): correlation 0.95 within
# an idea, independent across ideas. Only idea 0 works. 4 years of daily returns.
rng = np.random.default_rng(4)
idea = np.repeat(rng.standard_normal((1_000, 4)), 25, axis=1)
trials = 0.01 * (np.sqrt(0.95) * idea + np.sqrt(0.05) * rng.standard_normal((1_000, 100)))
trials[:, :25] += 0.0006

eff = effective_number_of_trials(trials)
print(eff.summary())
print(f"DSR, 100 independent trials: {deflated_sharpe_ratio_from_trials(trials).dsr:.3f}")
print(f"DSR, correlated trials     : {deflated_sharpe_ratio_from_trials(trials, n_trials=eff).dsr:.3f}")
```

```text
100 trials (mean correlation 0.22) behave like 8.5 independent trials: E[max] = 1.458 +/- 0.006 standard errors
DSR, 100 independent trials: 0.318
DSR, correlated trials     : 0.996
```

Do not pass a smaller integer `n_trials` instead: the default benchmark uses
the spread of the trials' Sharpe ratios, which already shrinks when they are
correlated, and a smaller count on top of that is anti-conservative.
`audit_overfitting(trials, n_trials=eff)` and `--effective-trials` on the
command line use the same benchmark. Rejection rates under the null and the
reasons clustering the configurations was not used are in
[docs/design.md](docs/design.md), section 2, "Correlated trials".

The same correlation matrix gives a family-wise haircut that does not count
the 25 variants of an idea as 25 independent tests. `method="maxt"` simulates
the probability that the best of the configurations' null t-statistics reaches
each observed one (same four ideas as above):

```python
import numpy as np
from backtest_audit import haircut_sharpe_ratios

rng = np.random.default_rng(4)
idea = np.repeat(rng.standard_normal((1_000, 4)), 25, axis=1)
trials = 0.01 * (np.sqrt(0.95) * idea + np.sqrt(0.05) * rng.standard_normal((1_000, 100)))
trials[:, :25] += 0.0006

sharpes = trials.mean(0) / trials.std(0, ddof=1)
best = int(np.argmax(sharpes))
corr = np.corrcoef(trials, rowvar=False)

bonf = haircut_sharpe_ratios(sharpes, n_obs=1_000, method="bonferroni")
maxt = haircut_sharpe_ratios(sharpes, n_obs=1_000, method="maxt", correlation=corr)
for name, res in (("bonferroni", bonf), ("maxt", maxt)):
    print(f"{name:<10}: adj. p={res.adjusted_p_value[best]:.3f}, "
          f"haircut SR={res.haircut_sharpe[best]:.3f} (from {sharpes[best]:.3f})")
```

```text
bonferroni: adj. p=0.004, haircut SR=0.091 (from 0.130)
maxt      : adj. p=0.001, haircut SR=0.106 (from 0.130)
```

Both control the family-wise error rate; max-T is never stricter than Sidak
and needs no adjustment at all for exact copies. `--haircut-method maxt` does
the same on the command line. Measured error rates are in
[docs/design.md](docs/design.md), section 4, "Correlated tests: max-T".

`method="maxt_stepdown"` is the step-down version (Westfall & Young 1993): once
the strongest configurations are rejected, the rest are compared only with each
other. The best configuration gets the same adjusted p-value; the runner-ups
get smaller ones, with the same family-wise guarantee:

```python
import numpy as np
from backtest_audit import haircut_sharpe_ratios

rng = np.random.default_rng(8)
idea = np.repeat(rng.standard_normal((1_000, 4)), 25, axis=1)
trials = 0.01 * (np.sqrt(0.95) * idea + np.sqrt(0.05) * rng.standard_normal((1_000, 100)))
trials[:, :25] += 0.0010  # idea 0: a strong edge
trials[:, 25:50] += 0.0005  # idea 1: a weaker one

sharpes = trials.mean(0) / trials.std(0, ddof=1)
corr = np.corrcoef(trials, rowvar=False)
for method in ("maxt", "maxt_stepdown"):
    res = haircut_sharpe_ratios(sharpes, n_obs=1_000, method=method, correlation=corr)
    rejected = (res.adjusted_p_value < 0.05).reshape(4, 25).sum(axis=1)
    print(f"{method:<13}: rejected per idea {rejected.tolist()}")
```

```text
maxt         : rejected per idea [23, 12, 0, 0]
maxt_stepdown: rejected per idea [24, 17, 0, 0]
```

In the audit this matters when `selected` (`--selected`) is not the best
configuration.

### Serial dependence

PSR, MinTRL and DSR assume i.i.d. returns. When positions overlap, returns are
autocorrelated and those numbers are overconfident. A block bootstrap with a
data-driven block length measures by how much:

```python
import numpy as np
from backtest_audit import probabilistic_sharpe_ratio, sharpe_confidence_interval

# A signal traded daily and held for five days: each day's return averages the
# last five trades, so consecutive returns overlap and are autocorrelated.
rng = np.random.default_rng(9)
trades = rng.normal(0.0002, 0.01, size=1_264)
daily = np.convolve(trades, np.ones(5) / 5, mode="valid")  # 1,260 days

ci = sharpe_confidence_interval(daily, seed=0)
psr = probabilistic_sharpe_ratio(ci.sharpe, len(daily))
print(f"SR={ci.sharpe:.3f}, PSR assuming i.i.d. returns={psr:.3f}")
print(f"bootstrap 95% CI=[{ci.lower:.3f}, {ci.upper:.3f}], block length {ci.block_length:.1f}")
print(f"bootstrap SE / i.i.d. SE = {ci.standard_error_ratio:.2f}")

st = sharpe_confidence_interval(daily, method="studentized", seed=0)
print(f"studentized 95% CI=[{st.lower:.3f}, {st.upper:.3f}], block length {st.block_length:.0f}")
print(f"HAC SE / i.i.d. SE = {st.standard_error_ratio:.2f}")
```

```text
SR=0.060, PSR assuming i.i.d. returns=0.983
bootstrap 95% CI=[-0.043, 0.163], block length 19.4
bootstrap SE / i.i.d. SE = 1.87
studentized 95% CI=[-0.050, 0.170], block length 21
HAC SE / i.i.d. SE = 2.01
```

Averaging five overlapping trades multiplies the variance of the mean by about 5,
so the true standard error is about 2.2 times the i.i.d. one. The i.i.d. PSR
calls this strategy skilled; both bootstrap intervals include zero.
`audit_overfitting` catches the same problem: its `serial_dependence` check warns
when the HAC standard error exceeds the i.i.d. one by more than 20% and reports
the DSR and minimum track record recomputed with it. With
`audit_overfitting(trials, standard_error="hac")` every check is graded with the
HAC error instead.

The default percentile interval is simple and fast. The studentized interval
(Ledoit & Wolf 2008) resamples the t-statistic instead, using a HAC standard error
(`sharpe_hac_standard_error`); it is symmetric around the Sharpe ratio and keeps
closer to its nominal coverage on short or persistent series: 93% against 86.5%
for the percentile interval on 120 bars of AR(1) returns with coefficient 0.5.
Its bandwidth comes from an AR(1) fitted to the series, which misses slowly
decaying volatility clustering; for strategies with a large per-period Sharpe
ratio (intraday bars) and at least 1,000 bars,
`sharpe_hac_standard_error(returns, bandwidth="newey_west")` sees about half of
what it misses (docs/design.md, section 2). `audit_overfitting(...,
hac_bandwidth="newey_west")` and `--hac-bandwidth newey_west` use it for every HAC
error in the audit.

The studentized interval's block length is a plug-in rule too, and on short,
persistent series it is often too short. `block_length="calibrated"` chooses
it the way Ledoit & Wolf do: simulate series from an AR(1) fitted to the
returns, build the interval on each with every candidate block length, and
keep the one whose intervals cover the simulated Sharpe ratio closest to 95%
of the time:

```python
import numpy as np
from backtest_audit import calibrated_block_length, sharpe_confidence_interval

# One year of a signal held for 20 days: 20-bar overlapping returns.
rng = np.random.default_rng(3)
trades = rng.normal(0.0005, 0.01, size=269)
year = np.convolve(trades, np.ones(20) / 20, mode="valid")  # 250 days

cal = calibrated_block_length(year, seed=0)
print(f"pseudo world: AR({cal.ar_order}) with phi={cal.ar_coefficients[0]:.2f}")
print("coverage by block length:", ", ".join(
    f"{b}: {c:.0%}" for b, c in zip(cal.block_lengths, cal.coverage)))

for rule in (None, "calibrated"):
    ci = sharpe_confidence_interval(year, method="studentized", block_length=rule, seed=0)
    print(f"{ci.block_length_choice:<10}: block length {ci.block_length:.0f}, "
          f"95% CI=[{ci.lower:.3f}, {ci.upper:.3f}]")
```

```text
pseudo world: AR(1) with phi=0.94
coverage by block length: 1: 80%, 2: 80%, 3: 81%, 4: 81%, 6: 82%, 8: 83%, 12: 84%, 16: 84%, 24: 86%, 32: 86%, 48: 90%
plug_in   : block length 23, 95% CI=[-0.132, 0.839]
calibrated: block length 48, 95% CI=[-0.349, 1.056]
```

Even blocks of 48 bars fall short of 95% here: 250 days of 20-day overlaps
hold about a dozen independent observations. On 120 bars of 20-bar overlaps
calibration lifts the coverage from 81% to 92%; on returns without much
dependence it changes little (docs/design.md, section 2). It costs a few
hundred intervals, about 1.4 s at `T = 250` and 4 s at `T = 1,000`, so it is
opt-in: `calibrated_block_length` returns the coverage of every candidate, and
`audit_overfitting(..., interval="calibrated")` and `--interval calibrated`
put the calibrated interval in the report card. `ar_order="aic"` fits a longer
autoregression, chosen by AIC, as the pseudo world: on short overlaps its
intervals are narrower, but they cover no closer to 95% than the AR(1)'s.
`bias_correct=True` undoes the small-sample bias of the AR(1) coefficient
before simulating; it widens the intervals on persistent returns a little
and covers within Monte Carlo error of the plain AR(1).

The max-T haircuts above assume normal t-statistics with the per-bar correlation
of the returns. Overlapping returns break both: the i.i.d. standard error is too
small and the Sharpe ratios are correlated through the long-run covariance.
`bootstrap_haircut_sharpe_ratios` resamples whole rows of the return matrix in
blocks instead (Romano & Wolf 2005), which keeps the cross-correlation, the serial
dependence and fat tails:

```python
import numpy as np
from backtest_audit import bootstrap_haircut_sharpe_ratios, haircut_sharpe_ratios

# 20 variants of a five-day holding-period signal, none with an edge
rng = np.random.default_rng(3)
trades = 0.01 * (0.7 * rng.standard_normal((1_264, 1)) + 0.7 * rng.standard_normal((1_264, 20)))
daily = np.cumsum(trades, axis=0)
daily = (daily[5:] - daily[:-5]) / 5  # 1,259 days of overlapping returns

sharpes = daily.mean(0) / daily.std(0, ddof=1)
best = int(np.argmax(np.abs(sharpes)))
corr = np.corrcoef(daily, rowvar=False)
gauss = haircut_sharpe_ratios(sharpes, n_obs=len(daily), method="maxt", correlation=corr)
boot = bootstrap_haircut_sharpe_ratios(daily, seed=0)
print(f"best SR={sharpes[best]:.3f}")
for name, res in (("max-T, i.i.d. errors", gauss), ("bootstrap max-T", boot)):
    print(f"{name:<20}: adj. p={res.adjusted_p_value[best]:.3f}, "
          f"haircut SR={res.haircut_sharpe[best]:.3f}")
```

```text
best SR=0.148
max-T, i.i.d. errors: adj. p=0.000, haircut SR=0.132
bootstrap max-T     : adj. p=0.397, haircut SR=0.064
```

`audit_overfitting(trials, haircut_method="bootstrap_maxt")` and
`--haircut-method bootstrap_maxt` use it in the audit (`bootstrap_maxt_stepdown`
for the step-down version). It costs `O(B T N / b)` for `B` resamples of blocks
of `b` bars, and p-values cannot go below `1 / (B + 1)`. Measured error rates
are in [docs/design.md](docs/design.md), section 4, "Bootstrap max-T".

The per-bar correlation misses configurations that are related at a lag: one
signal held for one to five days, or traded at several delays, gives columns
that are weakly correlated bar by bar but have almost the same Sharpe ratio.
`correlation="long_run"` uses the long-run correlation of the returns instead,
which is the correlation of the Sharpe ratios:

```python
import numpy as np
from backtest_audit import effective_number_of_trials

# 10 signals, each held for 1 to 5 days: 50 columns, but 10 ideas
rng = np.random.default_rng(5)
pnl = np.cumsum(0.01 * rng.standard_normal((1_005, 10)), axis=0)
trials = np.hstack([pnl[5:] - pnl[5 - h : -h] for h in range(1, 6)])

for kind in ("returns", "long_run"):
    print(effective_number_of_trials(trials, correlation=kind).summary())
```

```text
50 trials (mean correlation 0.06) behave like 28.9 independent trials: E[max] = 2.026 +/- 0.005 standard errors
50 trials (mean long-run correlation 0.07) behave like 14.4 independent trials: E[max] = 1.716 +/- 0.006 standard errors
```

`long_run_correlation(trials)` returns the matrix for `maxt_adjusted_pvalues`;
`audit_overfitting(..., haircut_method="maxt", trial_correlation="long_run")` and
`--trial-correlation long_run` use it in the audit. It is noisier than the
per-bar correlation on short series, so it is not the default; see
[docs/design.md](docs/design.md), section 2, "Long-run correlation".

The kernel still down-weights copies that are more than a few bars apart.
`max_lag` lines such configurations up first: `lead_lag_offsets` finds each
column's delay from the largest cross-correlations, and the kernel of every
pair is then centred on the lag between them.

```python
import numpy as np
from backtest_audit import effective_number_of_trials, lead_lag_offsets

# 10 signals, each traded 0, 5, 10 and 15 days late: 40 columns, 10 ideas
rng = np.random.default_rng(6)
signal_pnl = 0.01 * rng.standard_normal((1_015, 10))
trials = np.hstack([signal_pnl[15 - d : 1_015 - d] for d in (0, 5, 10, 15)])

print(effective_number_of_trials(trials, correlation="long_run").summary())
print(effective_number_of_trials(trials, correlation="long_run", max_lag=15).summary())
print(lead_lag_offsets(trials, max_lag=15)[::10])  # the four copies of signal 0
```

```text
40 trials (mean long-run correlation 0.01) behave like 38.7 independent trials: E[max] = 2.148 +/- 0.005 standard errors
40 trials (mean long-run correlation 0.09, aligned up to 15 bars) behave like 11.7 independent trials: E[max] = 1.615 +/- 0.006 standard errors
[ 0  5 10 15]
```

In the audit, `trial_max_lag` does the same for the max-T haircut:
`audit_overfitting(trials, haircut_method="maxt", trial_correlation="long_run",
trial_max_lag=15)`, or `--trial-correlation long_run --trial-max-lag 15` on the
command line, where it also reaches `--effective-trials`.

Measured family-wise error and the cost of the lag search are in
[docs/design.md](docs/design.md), section 2, "Lagged configurations".

### Look-ahead detection

`future_perturbation_test` treats your signal pipeline as a black box. It
perturbs the data *after* a cut-off and checks that the signal *up to* the
cut-off does not move - if it does, the pipeline reads the future. It works on
NumPy arrays and pandas Series/DataFrames and catches `shift(-1)`, centred
rolling windows, full-sample normalisation, `bfill` and similar bugs.

```python
import numpy as np
from backtest_audit import future_perturbation_test

rng = np.random.default_rng(0)
prices = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=500)))

def causal_zscore(p):
    """z-score of the price against its trailing 50-day window."""
    out = np.full(p.size, np.nan)
    for t in range(49, p.size):
        w = p[t - 49 : t + 1]
        out[t] = (p[t] - w.mean()) / w.std()
    return out

def leaky_zscore(p):
    """Same idea, but normalised with full-sample statistics."""
    return (p - p.mean()) / p.std()

print(future_perturbation_test(causal_zscore, prices).summary())
print(future_perturbation_test(leaky_zscore, prices).summary())
```

```text
No look-ahead detected: the signal up to each of 10 cut-offs was unchanged when later data was perturbed (2 perturbation(s) per cut-off).
LOOK-AHEAD DETECTED at 10 of 10 cut-offs. Example: perturbing rows after 50 changed 51 signal value(s) at or before it, the earliest at row 0 (max change 2.34). Leak horizon: 499 row(s).
```

The leak horizon tells you how far ahead the pipeline looks: 1 row for a
`shift(-1)`, about half the window for a centred rolling mean, and the whole
sample for full-sample statistics.

If you only have the finished signal and returns, `signal_delay_profile`
re-times the strategy with 0, 1, 2, ... bars of extra execution delay. Genuine
edges decay gradually; an edge that only exists at one exact alignment is a
red flag:

```python
import numpy as np
from backtest_audit import signal_delay_profile

rng = np.random.default_rng(1)
returns = rng.normal(0.0, 0.01, size=2_000)
# Bug: position at the close of bar t is the sign of bar t+1's return
leaky_signal = np.append(np.sign(returns[1:]), 0.0)

prof = signal_delay_profile(leaky_signal, returns)
for d, sr in zip(prof.delays, prof.sharpe_annualized):
    print(f"delay {d:+d}: annualised Sharpe {sr:6.2f}")
print(*prof.warnings, sep="\n")
```

```text
delay -1: annualised Sharpe  -0.21
delay +0: annualised Sharpe  20.93
delay +1: annualised Sharpe   0.07
delay +2: annualised Sharpe   0.06
delay +3: annualised Sharpe   0.34
delay +4: annualised Sharpe   0.19
delay +5: annualised Sharpe  -0.64
annualised Sharpe 20.93 at the standard timing exceeds 4.0; verify signals use only data available before each trade
edge collapses with one extra bar of delay (Sharpe 20.93 -> 0.07); typical of signals aligned with the return they predict
```

Delay `0` is the standard timing (decide at the close of bar `t`, earn bar
`t + 1`); delay `-1` is the same-bar timing that is only possible with
look-ahead. The warnings are heuristics that say "check the timing" - use
`future_perturbation_test` for proof.

### Cross-validating a model (CPCV)

When the strategy is a fitted model, its walk-forward backtest is one path and
one Sharpe ratio. `CombinatorialPurgedCV` cuts the rows into `N` groups, tests
on every choice of `k` of them and recombines the test predictions into
`C(N - 1, k - 1)` complete backtest paths. Training rows whose labels overlap a
test block are purged, and an embargo drops rows right after each block, so a
label like "the next 10-bar return" cannot leak from the test set into training.

```python
import numpy as np
from backtest_audit import CombinatorialPurgedCV, annualize_sharpe, audit_backtest

rng = np.random.default_rng(1)
n, h = 1_500, 10
x = np.zeros(n)  # a slow predictor known at the close of each bar
for t in range(1, n):
    x[t] = 0.95 * x[t - 1] + rng.normal()
r = 0.0002 * np.r_[0.0, x[:-1]] + rng.normal(0.0, 0.01, n)  # r[t + 1] leans on x[t]
features = np.column_stack([x, rng.normal(size=(n, 8))])  # plus eight useless columns

rows = np.arange(n - h)  # the last h rows have no complete label
label = np.array([r[i + 1 : i + 1 + h].sum() for i in rows])  # next h-bar return

cv = CombinatorialPurgedCV(n_groups=8, n_test_groups=2, horizon=h, embargo=5)
splits = cv.splits(rows.size)
test_returns = []
for s in splits:
    coef, *_ = np.linalg.lstsq(features[s.train], label[s.train], rcond=None)
    position = np.sign(features[s.test] @ coef)
    test_returns.append(position * r[s.test + 1])  # trade the next bar

print(
    f"{cv.n_splits} splits; first one purged {splits[0].n_purged} and "
    f"embargoed {splits[0].n_embargoed} training rows"
)
paths = cv.paths(rows.size, test_returns)
print(paths.summary())
print("annualised:", " ".join(f"{annualize_sharpe(sr):.2f}" for sr in np.sort(paths.sharpe)))
print(audit_backtest(cpcv_paths=paths).summary())
```

```text
28 splits; first one purged 10 and embargoed 5 training rows
7 CPCV paths: Sharpe ratio 0.011 +/- 0.017 (min -0.008, max 0.047), 14% of paths lose money
annualised: -0.13 0.03 0.06 0.10 0.21 0.25 0.74
Backtest audit: WARN
  Cross-validated model (CPCV) [WARN]
    [WARN] cpcv_psr: PSR vs 0 0.716 for the equal-weight ensemble of 7 paths (annualised Sharpe 0.24, i.i.d. standard error)
    [WARN] cpcv_losing_paths: 1 of 7 paths lose money; annualised path Sharpe ratios -0.13 to 0.74
```

The same model, on the same data, could have shown a walk-forward Sharpe ratio
anywhere from -0.13 to 0.74. The report card grades the paths: the PSR of their
equal-weight ensemble (each row averaged over the models that tested it, which
uses every row once and does not reward a lucky path), and the share of losing
paths, which fails above 30%. Here the edge is real but too weak to show in six
years of data. On a model with no edge the ensemble PSR passes in about 6-7%
of samples rather than 5%, because cross-validated scores share training data;
`audit_backtest(cpcv_paths=paths, cpcv_correction="nadeau_bengio")` widens the
error by how much the splits disagree, which takes that to 3-4% at some cost in
power (docs/design.md, section 11). The splitter also follows the scikit-learn
protocol, so `cv=CombinatorialPurgedCV(...)` works in `cross_validate` and
`GridSearchCV`. Without purging, overlapping labels fake an edge from pure
noise (about 0.8 annualised with 20-bar labels; docs/design.md, section 11).

### Survivorship hints

A universe built from today's index members silently drops every company that
was delisted or removed. `survivorship_hints` looks for the fingerprints in a
`(T, N)` price panel where NaN means "not in the universe":

```python
import numpy as np
from backtest_audit import survivorship_hints

rng = np.random.default_rng(0)
prices = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, size=(1_260, 40)), axis=0))
prices[:300, :8] = np.nan  # 8 stocks added along the way, none ever removed

print(survivorship_hints(prices).summary())
```

```text
Universe: 40 assets over 1260 periods (5.0 years); 8 entered, 0 exited, 0 with gaps.
  [WARN] 8 assets join the universe but none of the 40 ever leaves over 5.0 years - typical of a universe back-filled from current constituents. Include delisted and removed assets.
```

### Cost sensitivity

A gross Sharpe ratio says nothing about whether the strategy can pay for its
trading. `cost_sensitivity` takes the positions and asset returns and reports
the net Sharpe ratio across a grid of one-way costs (basis points of traded
notional), the turnover, the holding period and the break-even cost:

```python
import numpy as np
from backtest_audit import cost_sensitivity

# Returns with mild autocorrelation, traded on the sign of the last bar
rng = np.random.default_rng(3)
eps = rng.normal(0.0, 0.01, size=3_000)
returns = np.empty_like(eps)
returns[0] = eps[0]
for t in range(1, returns.size):
    returns[t] = 0.1 * returns[t - 1] + eps[t]
positions = np.sign(returns)  # decided at the close of t, earns t + 1

res = cost_sensitivity(positions, returns, costs_bps=[0, 2, 5, 10, 20])
print(res.summary())
```

```text
Cost sensitivity over 2999 periods: annual turnover 232.7x, holding period 2.2 bars, break-even cost 10.6 bps one-way.
  cost (bps)  Sharpe (ann.)  mean return (ann.)
         0.0           1.54              24.58%
         2.0           1.25              19.92%
         5.0           0.81              12.94%
        10.0           0.08               1.31%
        20.0          -1.35             -21.96%
```

A gross Sharpe ratio of 1.5 looks attractive, but the strategy turns over its
capital more than 200 times a year and is gone at about 10 bps per trade.
`res.at(cost_bps)` gives the exact net Sharpe ratio at any other cost.

### Capacity

A flat cost per trade is fine for small orders, but large orders move the price.
`SlippageModel` adds half the quoted spread and square-root market impact
(`impact_coef * volatility * sqrt(traded value / bar volume)` per unit traded),
and `capacity_curve` reports the net Sharpe ratio at each level of capital:

```python
import numpy as np
from backtest_audit import SlippageModel, capacity_curve, capacity_uncertainty

# 20 stocks, 6 years of daily data. A slow-moving forecast predicts next-day
# returns weakly (information coefficient 0.02).
rng = np.random.default_rng(7)
T, N = 1_500, 20
vol = rng.uniform(0.01, 0.03, size=N)  # daily volatility
adv = rng.lognormal(np.log(2e8), 0.8, size=N)  # traded value per day
forecast = np.empty((T, N))
forecast[0] = rng.normal(size=N)
for t in range(1, T):
    forecast[t] = 0.98 * forecast[t - 1] + 0.2 * rng.normal(size=N)
forecast /= forecast.std()
returns = rng.normal(size=(T, N)) * vol
returns[1:] += 0.02 * vol * forecast[:-1]

positions = forecast / vol
positions /= np.abs(positions).sum(axis=1, keepdims=True)  # gross exposure 1

model = SlippageModel(fixed_bps=0.5, spread=0.0005, volatility=vol, dollar_volume=adv)
curve = capacity_curve(positions, returns, model, capitals=[1e6, 1e7, 1e8, 1e9])
print(curve.summary())
print(f"capital at which the net Sharpe ratio falls to 1: {curve.capacity(1.0):,.0f}")
sensitivity = curve.impact_sensitivity(capital=1e7, target_sharpe=1.0)
uncertainty = capacity_uncertainty(
    positions, returns, model, volatility_error=0.25, volume_error=0.5,
    capital=1e7, target_sharpe=1.0, seed=0,
)
```

```text
Capacity over 1499 periods: gross Sharpe 1.49, break-even capital 95,423,856, P&L-maximising capital 42,410,603.
         capital  Sharpe (ann.)  mean return (ann.)  cost (ann.)  max participation
       1,000,000           1.18              10.76%        2.82%              0.43%
      10,000,000           0.89               8.10%        5.47%              4.33%
     100,000,000          -0.03              -0.28%       13.86%             43.27%
   1,000,000,000          -2.93             -26.81%       40.39%            432.73%
capital at which the net Sharpe ratio falls to 1: 5,594,567
```

The edge is real but small: it keeps a net Sharpe ratio of 1 up to about 5.6
million, and total dollar P&L peaks at about 42 million, where the Sharpe ratio
is already below 0.5. Participation above about 10% of a bar's volume is outside the range
the impact law was fitted on, so rows like the last two are an extrapolation
and the true cost is likely higher.

Every number above depends on the impact coefficient, which is rarely known
to better than a factor of two. Capacities scale like `Y ** (-1 / beta)`, so
`curve.impact_sensitivity()` recomputes them exactly for other values of `Y`;
`print(sensitivity.summary())` after the example shows

```text
Capacity against the impact coefficient Y (capacities scale like Y ** -2):
      Y      break-even  P&L-maximising  capacity at SR 1.00  Sharpe at 10,000,000
   0.50     381,695,424     169,642,411           22,378,268                  1.11
   0.75     169,642,411      75,396,627            9,945,897                  1.00
   1.00      95,423,856      42,410,603            5,594,567                  0.89
   1.25      61,071,268      27,142,786            3,580,523                  0.79
   1.50      42,410,603      18,849,157            2,486,474                  0.68
```

Between `Y = 0.5` and `1.5` the capacity at a Sharpe ratio of 1 runs from 2.5 to
22 million. The report card's capacity section repeats its grade with `Y` 1.5
times the model's (`ReportThresholds.impact_margin`) and warns if the deployed
capital is above the P&L-maximising capital there.

By default the impact of a trade is gone by the next bar. With
`SlippageModel(..., impact_half_life=5)` it decays by half every 5 bars, and
each trade is executed against what earlier trades left. In the example the
capacity at a Sharpe ratio of 1 rises to 6.4 million: the forecast's daily
changes are mostly noise, so its trades often reverse and buy back part of
their own impact. A strategy that builds positions over several bars loses
capacity instead (docs/design.md, section 8). Measured order flow fits a
power law better than an exponential: `impact_decay_exponent=0.5` leaves
`(1 + lag) ** -0.5` of a trade's displacement `lag` bars later, and in the
example gives 7.0 million. The curve keeps either parameter
(`curve.impact_half_life`, `curve.impact_decay_exponent`), and the report
lists the impact model among its assumptions.

`sigma` and `V` are estimates too. A scale error common to every asset acts
like a change in `Y`, but errors that differ across assets do not cancel:
`capacity_uncertainty` draws mean-one lognormal errors per asset and gives
every capacity exactly in each draw. With 25% errors on volatility and 50% on
volume, `print(uncertainty.summary())` shows

```text
Capacity under per-asset errors, 1000 draws (log sd 0.25 on volatility, 0.5 on volume).
Impact cost spread over 16.1 effective assets.
                                   nominal          median                     90% interval
  break-even capital            95,423,856      80,903,379      59,104,364 -    107,588,850
  P&L-maximising capital        42,410,603      35,957,057      26,268,606 -     47,817,267
  capacity at SR 1.00            5,594,567       4,743,170       3,465,148 -      6,307,793
  Sharpe at 10,000,000                0.89            0.86            0.78 -           0.92
```

The median is 15% below the nominal capacity even though every error has mean
one: impact is convex in `1 / V`, so unbiased volume estimates understate the
expected cost. On a wide universe the spread shrinks with the number of assets
the cost is spread over, the shift does not (docs/design.md, section 8).
`audit_backtest(..., volatility_error=0.25, volume_error=0.5)` (or
`--volatility-error 0.25 --volume-error 0.5`) adds a capacity check that warns
when the deployed capital is above the P&L-maximising capital in more than 5%
of the draws.

### pandas

`import backtest_audit.accessor` registers an `audit` accessor on DataFrames
(one column per configuration) and Series. Results per configuration come back
indexed by column label, `selected=` takes a label, and `periods_per_year` is
read off a `DatetimeIndex`, holidays and all. NaN raises instead of being
dropped, because a shorter series changes every statistic that depends on `T`:

```python
import numpy as np
import pandas as pd

import backtest_audit.accessor  # noqa: F401  registers .audit

rng = np.random.default_rng(4)
dates = pd.bdate_range("2019-01-01", "2024-12-31")
dates = dates[rng.random(dates.size) > 0.035]  # drop about 9 holidays a year
trials = pd.DataFrame(
    rng.normal(0.0, 0.01, size=(dates.size, 6)),
    index=dates,
    columns=[f"mom_{k}" for k in (5, 10, 20, 40, 60, 120)],
)
trials["mom_60"] += 0.0008  # one lookback with a real edge

print(trials.audit.periods_per_year())
print(trials.audit.sharpe(annualize=True).round(2).to_string())
print(trials.audit.haircut(method="holm")[["sharpe", "haircut", "adjusted_p_value"]].round(3))

audit = trials.audit.overfitting(selected="mom_60", n_splits=8)
print(audit.summary())
```

```text
252.0
mom_5      0.73
mom_10     0.70
mom_20    -0.05
mom_40    -0.04
mom_60     1.92
mom_120   -0.27
         sharpe  haircut  adjusted_p_value
mom_5     0.046    0.501             0.374
mom_10    0.044    0.482             0.374
mom_20   -0.003    1.000             1.000
mom_40   -0.002    1.000             1.000
mom_60    0.121    0.081             0.000
mom_120  -0.017    1.000             1.000
Overfitting audit: PASS
  selected configuration : 4 of 6
  observations           : 1507
  Sharpe (annualised)    : 1.92
  PSR vs 0               : 1.000
  [PASS] deflated_sharpe_ratio: P(true SR > 0.0664, the expected best of 6 unskilled trials) = 0.982
  [PASS] probability_of_backtest_overfitting: IS winner ranked in the OOS bottom half in 0.0% of 70 CSCV splits and lost money OOS in 0.0%
  [PASS] multiple_testing_haircut: BHY-adjusted p-value 0.0000; haircut SR 1.68 vs 1.92 annualised
  [PASS] min_track_record_length: 1507 observations vs minimum track record of 189
  [PASS] serial_dependence: HAC standard error is 1.05x the i.i.d. one used by PSR, DSR and MinTRL
```

Series get `sharpe`, `psr`, `min_track_record_length` and `sharpe_interval`;
DataFrames add `haircut`, `pbo` and `overfitting`, which forward their other
keyword arguments to the functions above.

## Report card

`audit_backtest` runs every check its inputs allow and grades each section:
the trial matrix enables the overfitting checks, the selected strategy's
positions and returns enable the timing and cost checks, a price panel enables
the survivorship hints, and a `SlippageModel` with the capital you intend to
deploy enables the capacity check. The paths of a cross-validated model
(`cpcv_paths=`, above) enable the CPCV checks. The overall grade is the worst section grade.

```python
import numpy as np
from backtest_audit import audit_backtest

# One asset with mild autocorrelation (as in the cost example)
rng = np.random.default_rng(3)
eps = rng.normal(0.0, 0.01, size=3_000)
returns = np.empty_like(eps)
returns[0] = eps[0]
for t in range(1, returns.size):
    returns[t] = 0.1 * returns[t - 1] + eps[t]

def momentum(k):
    """Sign of the last k returns' sum, decided at each close."""
    csum = np.cumsum(returns)
    return np.sign(csum - np.concatenate([np.zeros(k), csum[:-k]]))

# 40 look-backs were tried; every one of them goes into the audit
signals = [momentum(k) for k in range(1, 41)]
trials = np.column_stack([s[:-1] * returns[1:] for s in signals])
best = int(np.argmax(trials.mean(0) / trials.std(0)))

report = audit_backtest(
    trials=trials,
    positions=signals[best],
    returns=returns,
    cost_bps=5.0,
)
print(report.summary())
```

```text
Backtest audit: WARN
  Overfitting [PASS]
    [PASS] deflated_sharpe_ratio: P(true SR > 0.0483, the expected best of 40 unskilled trials) = 0.996
    [PASS] probability_of_backtest_overfitting: IS winner ranked in the OOS bottom half in 0.5% of 12870 CSCV splits and lost money OOS in 0.1%
    [PASS] multiple_testing_haircut: BHY-adjusted p-value 0.0000; haircut SR 1.24 vs 1.54 annualised
    [PASS] min_track_record_length: 2999 observations vs minimum track record of 292
  Execution timing [WARN]
    [WARN] signal_delay: edge collapses with one extra bar of delay (Sharpe 1.54 -> 0.25); typical of signals aligned with the return they predict
  Transaction costs [PASS]
    [PASS] break_even_cost: break-even 10.6 bps one-way vs 5.0 bps assumed (2.1x margin); annual turnover 232.7x
    [PASS] net_sharpe: annualised Sharpe 1.54 gross, 0.81 net of 5.0 bps
```

The search itself holds up, and the edge survives 5 bps with a 2x margin. The
timing warning is the heuristic doing its job: this edge comes from one-bar
autocorrelation, so it genuinely disappears with an extra bar of delay, and
the warning asks you to confirm the timing (for example with
`future_perturbation_test`) rather than claiming a leak. Timing and
survivorship checks never grade worse than `warn` for this reason.

`report.to_markdown()` and `report.to_html()` render the same content with the
tables behind each section; the HTML is a single file with inline CSS and no
scripts, and also charts, as inline SVG, the out-of-sample rank of the
in-sample winner over the CSCV splits, the Sharpe ratios of the CPCV paths and
the Sharpe ratio against execution delay, cost and capital, with the assumed cost, deployed capital and
break-even marked. `report.to_dict()` is strict JSON and carries the numbers
behind the grades: the overfitting audit, the CPCV ensemble and the capacity
curve with the impact model it assumed (`impact_coef`, `impact_exponent`,
`impact_half_life`, `impact_decay_exponent`). Thresholds live in
`ReportThresholds`.

### Command line

The `backtest-audit` command runs the same report on files. Each file is a CSV
(or Parquet, with `pip install -e ".[parquet]"`) table with one row per bar,
an optional first column of dates, and one column per asset or per trial:

```text
date,AAPL,MSFT,XOM
2021-01-04,0.0125,-0.0031,0.0207
2021-01-05,-0.0089,0.0004,0.0118
```

```bash
backtest-audit \
    --trials trials.csv --selected mom_20 \
    --positions weights.csv --returns returns.csv --cost-bps 5 \
    --capital 5e7 --volatility vol.csv --dollar-volume adv.csv --spread-bps 3 \
    --universe prices.csv \
    -o audit.html
```

Every option group is optional and enables the matching sections, as in
Python. `--selected` takes a column name or 0-based number; without it the
best in-sample trial is audited. Returns, volatility and dollar volume are
matched to the positions file by column name, and their dates must line up
row for row; the command refuses to align files with different rows rather
than guess. Volatility and dollar volume can be a single row of per-asset
values.

The format follows the `--output` extension (`.md`, `.html`, `.json`, else
text) or `--format`. The exit status is `1` when the overall grade reaches
`--fail-on` (`fail` by default, or `warn`/`never`) and `2` for bad input, so
the command can gate a research pipeline. `--jobs N` runs the PBO on `N`
threads. `--standard-error hac` grades the overfitting and CPCV sections with
HAC standard errors, for strategies with overlapping holding periods or other
autocorrelated returns; `--hac-bandwidth newey_west` chooses their bandwidth
with Newey & West's rule. `--interval percentile|studentized|calibrated` adds
a 95% block-bootstrap interval of the selected Sharpe ratio to the report
(reported, not graded; `--seed` fixes its resamples). `--effective-trials` deflates the
Sharpe ratio against the expected best of the correlated configurations.
`--cpcv-paths paths.csv` grades a cross-validated model from a table with one
column per path (`CPCVPaths.returns`). `backtest-audit --help` lists every
option.

### End-to-end example

[`examples/data`](examples/data) holds a complete synthetic research project
as CSV files, made by [`examples/make_example.py`](examples/make_example.py):
a daily-rebalanced, dollar-neutral cross-sectional momentum strategy on 12
stocks over four years, with 24 look-back windows tried (`mom_5` to
`mom_120`). The stocks share a market factor and a slowly varying drift that
momentum partly captures, so the family has a real edge. One stock lists during
the sample and two delist; their returns and prices are blank where they are
not listed. From the repository root:

```bash
backtest-audit \
    --trials examples/data/trials.csv \
    --positions examples/data/positions.csv --returns examples/data/returns.csv --cost-bps 5 \
    --capital 2e7 --volatility examples/data/volatility.csv \
    --dollar-volume examples/data/dollar_volume.csv --fee-bps 0.5 --spread-bps 4 \
    --universe examples/data/prices.csv
```

```text
Backtest audit: WARN
  Overfitting [WARN]
    [PASS] deflated_sharpe_ratio: P(true SR > 0.0263, the expected best of 24 unskilled trials) = 0.996
    [WARN] probability_of_backtest_overfitting: IS winner ranked in the OOS bottom half in 83.1% of 12870 CSCV splits and lost money OOS in 2.3%; the configurations share an edge, but picking the IS best adds nothing over picking any of them
    [PASS] multiple_testing_haircut: BHY-adjusted p-value 0.0240; haircut SR 1.13 vs 1.74 annualised
    [PASS] min_track_record_length: 1008 observations vs minimum track record of 230
    [PASS] serial_dependence: HAC standard error is 1.00x the i.i.d. one used by PSR, DSR and MinTRL
  Execution timing [PASS]
    [PASS] signal_delay: annualised Sharpe 1.75 at the standard timing, 1.22 with one extra bar of delay
  Universe survivorship [PASS]
    [PASS] survivorship: 12 assets over 4.0 years; 1 entered, 2 exited
  Transaction costs [PASS]
    [PASS] break_even_cost: break-even 26.9 bps one-way vs 5.0 bps assumed (5.4x margin); annual turnover 86.4x
    [PASS] net_sharpe: annualised Sharpe 1.75 gross, 1.43 net of 5.0 bps
  Capacity [WARN]
    [WARN] deployed_capital: 20,000,000 deployed vs break-even 25,454,825 and P&L-maximising 11,313,256; above the P&L-maximising capital: adding capital lowers dollar P&L; net Sharpe 0.18
    [WARN] impact_coefficient: with Y = 1.5 (1.5x the model's) break-even falls to 11,313,256 and the P&L-maximising capital to 5,028,114; deployed capital is above it
    [WARN] participation: peak single-bar participation 11.7% (impact law fitted up to about 10%)
```

Reading it top to bottom:

- The edge survives the search: the deflated Sharpe ratio and the BHY haircut
  both pass with 24 trials. PBO is high, but the in-sample winner lost money in
  only 2.3% of the out-of-sample halves, so the check warns instead of failing:
  the winner rarely stays the *best* look-back because the 24 windows are nearly
  interchangeable. Picking `mom_15` over its neighbours adds nothing - expect
  the family's typical Sharpe ratio (about 1.4 here), not the winner's 1.74.
  [docs/design.md](docs/design.md#3-probability-of-backtest-overfitting-pbopy)
  explains when PBO and the loss probability disagree.
- Timing, survivorship and linear costs are fine: the edge decays gradually with
  delay, the universe gains and loses members, and break-even is 27 bps.
- At 20 million the strategy is past its P&L-maximising size (about 11
  million) and trades up to 12% of a stock's daily volume, beyond the range the
  impact law was fitted on. If impact is 1.5 times the assumed coefficient, a
  plausible calibration error, the P&L-maximising size drops to about 5 million.

Add `-o audit.html` for the self-contained HTML report. The command exits with
status 0 here: the overall grade is `WARN`, below the default `--fail-on fail`
(`--fail-on warn` stops on warnings too). `tests/test_example.py` runs
this exact command and checks that the output above is current.

## Conventions

- Sharpe ratios are **per period and not annualised** (daily returns give a
  daily Sharpe ratio). The inference formulas are stated in these units; use
  `annualize_sharpe` only for display.
- Kurtosis is **non-excess** (Pearson): a normal distribution has kurtosis 3.
- Positions decided at the close of bar `t` earn the return of bar `t + 1`.
  Costs are one-way, in basis points of traded notional.

## API overview

| Function | Purpose |
| --- | --- |
| `sharpe_ratio(returns, risk_free=0.0)` | Per-period Sharpe ratio |
| `return_moments(returns)` | `T`, Sharpe ratio, skewness, kurtosis |
| `annualize_sharpe` / `deannualize_sharpe` | Unit conversion for reporting |
| `sharpe_standard_error(sr, T, skew, kurtosis)` | Standard error of the Sharpe ratio under non-normal returns |
| `probabilistic_sharpe_ratio(sr, T, benchmark=0, standard_error=None)` | P(true SR > benchmark) - PSR, optionally with a HAC or bootstrap standard error |
| `min_track_record_length(sr, benchmark=0, confidence=0.95)` | Observations needed for PSR >= confidence - MinTRL |
| `expected_max_sharpe(N, var)` | Expected best Sharpe ratio of N unskilled trials |
| `deflated_sharpe_ratio(sr, T, n_trials=N, sharpe_variance=var)` | PSR against the expected maximum - DSR |
| `deflated_sharpe_ratio_from_trials(returns_matrix, n_trials=None)` | DSR straight from a `(T, N)` matrix of trial returns; `n_trials` may be an `EffectiveTrials` result |
| `effective_number_of_trials(returns_matrix, n_draws=10_000, seed=0, correlation="returns", max_lag=0)` | Expected best Sharpe ratio of correlated unskilled trials and the equivalent number of independent ones; `correlation="long_run"` for lagged or autocorrelated configurations, `max_lag` to align copies several bars apart |
| `deflated_sharpe_ratio_effective(sr, T, trials)` / `expected_max_normal(n)` | Building blocks: DSR against that benchmark; expected maximum of `n` independent normals |
| `probability_of_backtest_overfitting(returns_matrix, n_splits=16, metric=None, backend="auto", tie_tolerance=1e-9, n_jobs=1)` | PBO via CSCV, with IS/OOS performance, logits and degradation fit |
| `audit_overfitting(returns_matrix, selected=None, n_trials=None, ...)` | Graded audit combining DSR, PBO, haircut and MinTRL, with a serial-dependence check; `standard_error="hac"` grades with HAC errors (`hac_bandwidth="newey_west"` for their bandwidth), `n_trials=effective_number_of_trials(...)` deflates against correlated trials |
| `future_perturbation_test(signal_fn, data, n_cutoffs=10, n_trials=2)` | Detect look-ahead in a signal pipeline and measure its horizon |
| `signal_delay_profile(signal, returns, max_delay=5)` | Sharpe ratio vs execution delay, with timing warnings |
| `CombinatorialPurgedCV(n_groups=6, n_test_groups=2, horizon=0, embargo=0)` | Purged and embargoed combinatorial splits (`.splits(T, label_end=None)`, scikit-learn `.split(X)`) and their recombination into backtest paths (`.paths(T, test_returns)`, or `CPCVPaths.from_returns(matrix)` for saved paths) |
| `survivorship_hints(panel, periods_per_year=252)` | Universe entries/exits, gaps and survivorship-bias warnings |
| `turnover(positions, initial=0.0)` | Traded fraction of capital per bar |
| `cost_sensitivity(positions, returns, costs_bps=...)` | Net Sharpe ratio vs one-way cost, turnover, holding period, break-even cost |
| `SlippageModel(fixed_bps, spread, volatility, dollar_volume, impact_half_life=None, impact_decay_exponent=None)` | Commission + half-spread + square-root impact, optionally decaying over bars (exponentially or as a power law); `.cost()` and `.participation()` per bar |
| `capacity_curve(positions, returns, model, capitals=...)` | Net Sharpe ratio vs capital, break-even and P&L-maximising capital, `.capacity(target_sharpe)`, `.impact_sensitivity()` across impact coefficients, `.to_dict()` |
| `capacity_uncertainty(positions, returns, model, volatility_error=0.0, volume_error=0.0, n_draws=1000, capital=None, target_sharpe=None, seed=None)` | Capacities under random per-asset errors in `sigma` and `V`, exact in each draw; `.interval(level)`, `.summary()`, `.break_even_approximation()` for wide universes |
| `audit_backtest(trials=..., cpcv_paths=..., cpcv_correction=None, positions=..., returns=..., universe=..., slippage=..., capital=..., volatility_error=0.0, volume_error=0.0)` | Graded report card across every applicable check; `.summary()`, `.to_markdown()`, `.to_html()`, `.to_dict()` |
| `df.audit` / `s.audit` (after `import backtest_audit.accessor`) | pandas accessors: labelled Sharpe ratios, PSR, MinTRL and haircuts per column, `pbo()`, `overfitting(selected=label)`; `periods_per_year` inferred by `infer_periods_per_year(index)` |
| `sharpe_confidence_interval(returns, confidence=0.95, n_boot=5000, block_length=None, method="percentile", seed=None)` | Block-bootstrap interval (percentile or studentized) and standard error of the Sharpe ratio, vs the i.i.d. standard error; `block_length="calibrated"` for the studentized one |
| `calibrated_block_length(returns, confidence=0.95, block_lengths=None, n_pseudo=200, n_boot=299, seed=None)` | Block length of the studentized interval calibrated for coverage on AR(1) pseudo series (Ledoit & Wolf 2008), with the coverage of every candidate |
| `sharpe_hac_standard_error(returns, prewhiten=False, bandwidth=None)` | HAC (quadratic-spectral kernel) standard error of the Sharpe ratio; `bandwidth="newey_west"` for persistent volatility at large per-period Sharpe ratios |
| `optimal_block_length(returns, kind="stationary")` / `stationary_bootstrap_indices(T, b, n_boot)` / `circular_block_bootstrap_indices(T, b, n_boot)` | Building blocks: Politis-White block length and resample indices |
| `long_run_variance(series, prewhiten=False, bandwidth=None)` / `newey_west_bandwidth(series, pilot_lags=None)` | Building blocks: kernel long-run variance with Andrews' (default) or Newey & West's bandwidth |
| `long_run_correlation(returns_matrix, bandwidth=None, max_lag=0)` / `multivariate_bandwidth(returns_matrix)` | Long-run (HAC) correlation of several return series, the null correlation of their Sharpe ratios, and its data-driven bandwidth |
| `lead_lag_offsets(returns_matrix, max_lag)` | Delay of each configuration relative to the others it copies, from the largest cross-correlations |
| `haircut_sharpe_ratios(sharpes, T, method="bhy", n_tests=None, standard_errors=None, correlation=None)` | Multiple-testing haircut Sharpe ratios (Bonferroni, Sidak, Holm, BH, BHY, single-step and step-down max-T), optionally with HAC errors |
| `adjust_pvalues(p, method, n_tests=None)` / `sharpe_pvalues(sharpes, T)` | Building blocks for the haircut |
| `maxt_adjusted_pvalues(t, correlation, two_sided=True, step_down=False, n_draws=10_000, seed=0)` | Family-wise max-T adjustment (single-step or step-down) for correlated, jointly normal statistics |
| `bootstrap_haircut_sharpe_ratios(returns_matrix, step_down=False, n_boot=2000, block_length=None, seed=0)` / `bootstrap_maxt_adjusted_pvalues(...)` | Max-T haircut with the null distribution from block-bootstrap resamples of the returns, for fat tails and serial dependence |

## References

The derivations, design decisions and known limitations behind each check are
in [docs/design.md](docs/design.md).


- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
  *Journal of Risk* 15(2).
- Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio
  Management* 40(5).
- Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2017). The
  Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Harvey, C. R. and Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1).
- Ledoit, O. and Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe
  Ratio. *Journal of Empirical Finance* 15(5).
- Andrews, D. W. K. (1991). Heteroskedasticity and Autocorrelation Consistent
  Covariance Matrix Estimation. *Econometrica* 59(3).
- Politis, D. N. and Romano, J. P. (1994). The Stationary Bootstrap. *Journal of the
  American Statistical Association* 89(428).
- Politis, D. N. and White, H. (2004). Automatic Block-Length Selection for the
  Dependent Bootstrap. *Econometric Reviews* 23(1); correction with Patton, A. (2009),
  *Econometric Reviews* 28(4).
- Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005). Direct Estimation of Equity
  Market Impact. *Risk* 18(7).
- Toth, B., Lemperiere, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and
  Bouchaud, J.-P. (2011). Anomalous Price Impact and the Critical Nature of Liquidity
  in Financial Markets. *Physical Review X* 1(2).
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Benjamini, Y. and Yekutieli, D. (2001). The Control of the False Discovery Rate in
  Multiple Testing under Dependency. *Annals of Statistics* 29(4).

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests examples && ruff format --check src tests examples
mypy
```

The C++ kernel has its own GoogleTest suite (fetched by CMake unless installed),
built and run through CMake presets; `sanitize` adds ASan and UBSan, `tsan`
ThreadSanitizer:

```bash
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
cmake --preset sanitize && cmake --build --preset sanitize && ctest --preset sanitize
cmake --preset tsan && cmake --build --preset tsan && ctest --preset tsan
clang-format --dry-run --Werror cpp/*/*.cpp cpp/include/backtest_audit/*.hpp
python benchmarks/bench_cscv.py --backends numpy cpp
```

After changing C++ code, rerun `pip install -e ".[dev]"` to rebuild the extension.

CI also builds wheels with [cibuildwheel](https://cibuildwheel.pypa.io/) for Linux
(x86_64, aarch64), macOS (arm64) and Windows (x86_64) on CPython 3.10-3.13 and runs
the test suite against each with `pytest --require-kernel`, which fails instead of
skipping when the compiled kernel is missing. The wheels are kept as workflow
artifacts; the package is not on PyPI yet. To build one locally:

```bash
pipx run cibuildwheel --platform linux   # needs Docker
```

## License

MIT - see [LICENSE](LICENSE).
