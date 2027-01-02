# Design notes

This document records why `backtest-audit` is built the way it is: the formulas
each module implements, the choices made where the literature leaves room, the
alternatives that were considered, and the known limitations. Module docstrings
say *what* a function does; this file says *why*.

## 1. Conventions

**Per-period Sharpe ratios.** Every function takes and returns Sharpe ratios in
the units of the input returns (daily returns give a daily Sharpe ratio). The
sampling theory of the Sharpe ratio (Lo 2002; Mertens 2002) is stated in terms
of the number of observations `T` at the data frequency, and the PSR, MinTRL
and DSR formulas are only correct in those units. Annualising first and then
plugging in `T` silently mixes units, which is one of the most common mistakes
when these formulas are copied into notebooks. `annualize_sharpe` exists only
for display, and the result objects carry an annualised copy where a human
will read it.

**Non-excess kurtosis.** The papers write the kurtosis as `gamma_4` with a normal
value of 3. SciPy defaults to excess kurtosis (normal = 0). Using the wrong one
shifts the Sharpe-ratio variance by `3/4 * SR^2`, which is small for daily
Sharpe ratios and large for annual ones, so the bug would be easy to miss. The
package uses Pearson (non-excess) kurtosis everywhere and says so in every
docstring that takes a `kurtosis` argument.

**Moment estimators.** `return_moments` uses the plain moment ratios
`m3 / m2^1.5` and `m4 / m2^2` (biased, population-style) for skewness and
kurtosis, and `ddof=1` for the Sharpe ratio itself. The asymptotic formulas
are insensitive to the `O(1/T)` difference between biased and unbiased
estimators, and the plain ratios match the published reference code, which
makes results comparable.

**Plain arrays in, frozen dataclasses out.** Inputs are anything `numpy.asarray`
accepts (pandas works without being a dependency). Results are frozen
dataclasses with a `summary()` for humans and, where relevant, a `to_dict()`
for JSON. pandas is a dev-only dependency used to test that DataFrames work.

## 2. Sharpe-ratio inference (`sharpe.py`)

### Standard error under non-normal returns

For i.i.d. returns with skewness `g3` and kurtosis `g4`, the estimated Sharpe
ratio is asymptotically normal with variance (Mertens 2002; Bailey & Lopez de
Prado 2012):

```
Var[SR_hat] ~ (1 - g3*SR + (g4 - 1)/4 * SR^2) / (T - 1)
```

With `g3 = 0`, `g4 = 3` this is Lo's `(1 + SR^2/2) / (T - 1)`. Negative skew and
fat tails - typical of short-volatility and carry strategies - inflate the
variance, which is exactly the case where a naive t-test is most misleading.

The variance factor can become non-positive for extreme combinations
(e.g. large positive skew with a high Sharpe ratio). The code raises instead of
returning a nonsensical probability: outside that region the asymptotic
approximation has broken down and no number would be trustworthy.

### PSR and MinTRL

The probabilistic Sharpe ratio is the probability that the true Sharpe ratio
exceeds a benchmark `SR*`:

```
PSR(SR*) = Phi( (SR - SR*) / sigma_SR ),   sigma_SR = sqrt(factor / (T - 1))
```

Setting `PSR = c` and solving for `T` gives the minimum track record length:

```
MinTRL = 1 + factor * ( Phi^-1(c) / (SR - SR*) )^2
```

`factor` is evaluated at the *observed* Sharpe ratio, as in the paper. MinTRL
returns `inf` when `SR <= SR*` rather than raising: "no track record is long
enough" is a meaningful answer for a report.

### Expected maximum Sharpe ratio and DSR

If `N` unskilled strategies have Sharpe ratios that are approximately
`N(0, V)` across trials, the expected maximum is approximated with the
extreme-value (Gumbel) limit of the maximum of normals (Bailey & Lopez de
Prado 2014, Proposition 1):

```
E[max SR] ~ sqrt(V) * ( (1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)) )
```

with `g` the Euler-Mascheroni constant. The deflated Sharpe ratio is the PSR
of the selected strategy against this benchmark: `DSR = PSR(E[max SR])`.

Choices:

- **`V` is estimated from the trials** (`ddof=1` variance of the per-trial
  Sharpe ratios) in `deflated_sharpe_ratio_from_trials`. This is what the paper
  does and needs no extra input, but it includes any genuine skill dispersion,
  which makes the test slightly conservative.
- **`N` defaults to the number of columns.** Highly correlated variants (e.g. a
  lookback of 20 vs 21 days) are not independent trials. Passing a smaller
  `n_trials` together with the cross-sectional `V` is *not* a fix: `V` already
  shrinks with the correlation, and the two corrections compound (next
  subsection). `effective_number_of_trials` replaces both numbers with one
  simulated benchmark instead.
- **Approximation vs simulation.** The expected maximum could be estimated by
  Monte Carlo instead. The closed form is accurate to a few percent for
  `N >= 10`, is deterministic and costs nothing; `tests/test_sharpe.py` checks it
  against simulated maxima.

### Correlated trials (`trials.py`)

Under the null every configuration has a true Sharpe ratio of zero. Then each
estimated Sharpe ratio is approximately `mean / sigma`, its influence function
is `r_t / sigma`, and the estimates are jointly normal:

```
SR_hat ~ N(0, C / (T - 1)),   C = correlation matrix of the trial returns
```

The variance factor `1 - g3 SR + (g4 - 1)/4 SR^2` of the i.i.d. standard error
is exactly 1 at `SR = 0`, so this holds for skewed and fat-tailed returns too.
The expected best of the trials is therefore

```
SR_0 = E[max_i Z_i] / sqrt(T - 1),   Z ~ N(0, C)
```

which needs no estimate of `V` and no count of trials. The effective number of
trials is the `n` whose independent maximum has the same expectation,
`E[max of n] = E[max_i Z_i]`, with `E[max of n] = int x n phi(x) Phi(x)^(n-1) dx`
evaluated by quadrature (so `n` is real; tabulated values in Harter 1961 are
reproduced in the tests). It is reported for reading, not used in the test:
the Gumbel approximation of the previous subsection is 8% low at `n = 2`, so
`deflated_sharpe_ratio_effective` uses the simulated maximum directly.

**Why the default is not simply too conservative.** Take one common factor,
`x_i = sqrt(rho) z + sqrt(1 - rho) e_i`. The maximum is
`sqrt(rho) z + sqrt(1 - rho) max e_i`, with expectation
`sqrt(1 - rho) E[max of N]`. The expected cross-sectional variance of the
estimates is `V_0 (1 - rho_bar)` for mean off-diagonal correlation `rho_bar`
(here `rho`), so the paper's `sqrt(V) E[max of N]` already gets this case
right, and a reduced `N` on top of it is anti-conservative. With independent
*groups* of correlated configurations it is the other way round: `rho_bar` is
small, `V` stays close to `V_0`, and `N` overcounts. A smaller count paired with
the same `V` fixes the second case and breaks the first; the simulation is right
in both.

**Simulation.** A positive-definite `C` is factorised by Cholesky, `C = L L^T`.
Other matrices are factorised as `U diag(lambda) U^T` with eigenvalues below
`1e-10 lambda_max` dropped, so more trials than observations, or exact copies,
need no special case. Cholesky comes first because its factor is unique: the
eigenvectors of a repeated eigenvalue are any orthonormal basis of their
eigenspace, and LAPACK builds return different ones. With equicorrelated
trials (`N - 1` equal eigenvalues), NumPy on macOS arm64 (Accelerate) and on
Linux (OpenBLAS) got different bases, so the same `seed` drew different,
equally valid vectors, and a test with a 3% tolerance on one seed failed on
macOS only: its values sat 3-4 standard deviations low there, where 300 random
bases of the same eigenspace put 1.0-1.3% of results outside 3%. Over 40
seeds the estimate agreed with the closed form on both platforms. With the
Cholesky factor a seed gives the same draws everywhere, up to round-off in
`L`; the eigendecomposition fallback keeps the problem for singular matrices
with repeated non-zero eigenvalues (several groups of exact copies). Draws come in antithetic pairs `(z, -z)`; the pair average
`(max z - min z) / 2` has a smaller variance than two independent maxima, and
copies of one configuration give exactly zero, i.e. one effective trial. The
default 10,000 draws give a Monte Carlo error of about 0.2% of `E[max]` for
100 independent trials (`expected_max_se` reports it). Cost: one
factorisation and an `(n_draws, N) x (N, N)` product, 0.7 s for `N = 1,000`
on two 2.3 GHz cores.

**Serial dependence.** With `standard_error="hac"` the audit multiplies the null
error `1 / sqrt(T - 1)` by the selected configuration's HAC-to-i.i.d. ratio:
autocorrelation widens every trial's Sharpe-ratio distribution, and with it the
expected maximum. By default the correlation matrix is that of the per-bar
returns; for autocorrelated or lagged returns the correlation of the Sharpe
ratios is that of the long-run covariance instead, which
`correlation="long_run"` estimates (next subsection).

**Measured.** `benchmarks/effective_trials.py`: 100 configurations of 1,000
daily returns in independent groups (correlation `rho` within a group, copies
scaled to different volatilities), 400 paths, share of paths with
`DSR >= 0.95` for the best configuration. Columns: `N` with the cross-sectional
variance (default); the true number of groups with the same variance; the true
number of groups with the variance of the groups' equal-weighted Sharpe ratios
(Lopez de Prado 2019, with a perfect clustering); the simulated benchmark.

| family | effective N | N | groups | groups, agg. | effective |
|---|---:|---:|---:|---:|---:|
| 100 independent | 99.1 | 0.0% | 0.0% | 0.0% | 0.0% |
| 1 group, rho = 0.5 | 16.2 | 0.8% | 60.0% | 60.0% | 1.2% |
| 2 groups of 50, rho = 0.9 | 5.8 | 0.2% | 16.5% | 13.0% | 2.8% |
| 5 groups of 20, rho = 0.9 | 14.2 | 0.0% | 3.8% | 2.5% | 1.2% |
| 10 groups of 10, rho = 0.5 | 67.1 | 0.2% | 3.0% | 2.5% | 0.2% |
| 4 groups of 25 copies | 4.0 | 0.0% | 1.0% | 0.5% | 2.8% |
| 5 groups of 20, rho = 0.9, SR 1.5 | 14.2 | 0.0% | 64.2% | 50.0% | 61.8% |
| 4 groups of 25 copies, SR 1.5 | 4.0 | 0.2% | 39.0% | 23.0% | 66.2% |

The first six rows are null families: a test at 95% should reject at most 5%.
Counting groups rejects 13-17% with two groups and 60% with one, where every
group count gives `n_trials = 1` and the DSR becomes the PSR. The DSR is
conservative even with the right benchmark (the selected Sharpe ratio is
compared with the *expected* maximum, using the full standard error of one
trial), so 0-3% is the expected range. The last two rows put an annual Sharpe
ratio of 1.5 in every configuration of one group: the default never detects it,
because the cross-sectional `V` then contains the skill dispersion as well;
the effective benchmark detects it on 62-66% of paths.

Alternatives considered:

- *Clustering the trials* (ONC, Lopez de Prado & Lewis 2019) and deflating with
  the number of clusters. A prototype with average-linkage clustering and the
  ONC silhouette score recovered the number of groups exactly for 2 to 20
  groups with correlation 0.5 to 0.95 inside a group, and the table shows that
  even the exact count is anti-conservative:
  the selected configuration is the best of its group, not the group's
  aggregate, so the selection inside a group is lost. On 100 independent
  trials the prototype also found about 45 clusters in pure noise. Clustering
  remains useful for describing a search; it is not used for the benchmark.
- *Eigenvalue-based effective numbers of tests* (Nyholt 2004; Li & Ji 2005).
  They are calibrated for family-wise error rates of Bonferroni-type
  corrections, not for the expected maximum, and give no `V` to pair with.
- *The one-factor closed form* `sqrt(1 - rho_bar) E[max of N]`. Exact only for
  equal correlations; the simulation costs little and covers any structure.

Limitations: the sample correlation of independent series is not exactly zero,
which lowers the effective count slightly (99.1 of 100 at 1,000 observations,
and less at shorter `T`). Pearson correlation is sensitive to outliers. The
benchmark answers the null question only: unlike the cross-sectional `V`, it
does not grow with skill dispersion among the configurations, which is why it
has more power. The haircut counts all `N` tests unless `haircut_method` is
`"maxt"` or `"maxt_stepdown"`, which simulate the family-wise adjustment from the
same correlation matrix (section 4, "Correlated tests: max-T" and "Step-down
max-T"); BHY controls the false discovery rate
under any dependence.

### Long-run correlation (`hac.py`)

Under the null the influence series of configuration `a`'s Sharpe ratio is
`(r_at - mu_a) / sigma_a` (previous subsection), so the asymptotic covariance of
the vector of Sharpe ratios is the long-run covariance of the standardised
returns,

```
Omega = sum_{k = -inf}^{inf} Gamma(k),   Gamma(k)_ab = Cov(x_a,t+k, x_b,t)
```

scaled to a unit diagonal. It equals the per-bar correlation `Gamma(0)` only
when the cross-autocovariances at every non-zero lag vanish relative to the
autocovariances. Two cases where they do not, both common in a strategy search:

- *Lagged copies.* A configuration whose returns are another's shifted by `l`
  bars has per-bar correlation about 0 with it but the same Sharpe ratio up to
  `l` observations at the ends; `Gamma(l)_ab = 1` and the long-run correlation
  is 1. The max-T and the effective number of trials then count both as one test.
- *Different holding periods of one signal.* The `h`-bar overlapping sum of bar
  returns has per-bar correlation `sqrt(1 / h)` with the 1-bar returns, while
  their Sharpe ratios estimate nearly the same quantity: the long-run
  correlation is 1, because the `h`-bar series' long-run variance is `h^2`
  times the bar variance and its long-run covariance with the bar series is `h`.

When every configuration has the same autocorrelation (all hold for 5 bars),
`Omega` is proportional to `Gamma(0)` and nothing changes.

**Estimator.** `long_run_correlation` uses the estimator of
`long_run_variance`, applied to all pairs: quadratic-spectral weights over all
lags, autocovariances divided by `T`, centred columns. Its diagonal equals
`long_run_variance` of each column at the same bandwidth (tested to `1e-12`).
Summing `T` lag matrices costs `O(T^2 N^2)`; instead the columns are
zero-padded to `2T`, so every lag up to `T - 1` appears once in the circular
cross-correlations, and

```
Omega = Re(F^H diag(K) F) / (2T * T)
```

with `F` the DFT of the columns and `K` the DFT of the circular lag weights: one
`(N, T) x (T, N)` complex product. A test checks it against the explicit lag
sum. The truncated weights have a slightly negative DFT at some frequencies
(down to `-0.06` for `b = 50`, `T = 1,000`), so positive semi-definiteness is not
guaranteed by construction; for any vector `v`, `v' Omega v` is the
`long_run_variance` of the series `X v`, which stayed positive on white noise,
random walks and sinusoids at the worst frequency, and the smallest eigenvalues
measured with more columns than rows were round-off (`-1e-11`). The max-T and
the simulation drop eigenvalues below `1e-10` of the largest in any case.

**Bandwidth.** One bandwidth serves all pairs. Andrews (1991) chooses it by
minimising a weighted MSE of all elements; the plug-in is
`1.3221 (alpha T)^(1/5)` with

```
alpha = 2 vec(S2)' W vec(S2) / tr(W (I + K_NN)(S0 kron S0))
```

for the spectral density at frequency zero `S0` and its generalised derivative
`S2 = sum_j j^2 Gamma(j)`. Andrews fits an AR(1) to each column and weights
only the diagonal. That misses exactly the lead-lag case: lagged copies of
white noise have no autocorrelation, the AR(1) plug-in returns a bandwidth near
0, and the estimate collapses to the per-bar correlation. `multivariate_bandwidth`
instead weights every element of the standardised matrix equally (`W = I`),
which reduces the formula to

```
alpha = 2 sum_ab S2_ab^2 / ((tr S0)^2 + sum_ab S0_ab^2)
```

and estimates `S0` and `S2` nonparametrically from autocovariances up to a
pilot lag `n = floor(4 (T / 100)^(2/25))` (Newey & West 1994; 4 lags at
`T = 1,000`, 5 at `T = 10,000`). The cross terms in `S2` see the lag. For copies
of a single series it is Newey & West's univariate `(s2 / s0)^2` (tested).

Measured bandwidths: 5.6 for 50 or 1,000 white-noise columns at `T = 1,000`,
6.9 at `T = 2,520`; 8.0 for 10 signals at 5 delays. On white noise the
bandwidth does not shrink to 0: the sampling error of `S2` is of order
`1 / sqrt(T)` in each of `N^2` elements, so `alpha T` stays of order one. The
cost is noise in the correlations, measured below. Cost of bandwidth plus
estimate: 0.01 s for `T = 1,000`, `N = 100`; 0.4 s for `N = 500`, `T = 2,520`;
0.5 s for `N = 1,000`, `T = 1,000` (two 2.1 GHz cores).

**Measured.** `benchmarks/long_run_correlation.py --paths 1000`: every true
Sharpe ratio zero; median effective number of trials, and the family-wise
error of the Gaussian max-T on HAC-studentized statistics at 5%.

| family | T | eff. N, per-bar | eff. N, long-run | FWER, per-bar | FWER, long-run |
|---|---:|---:|---:|---:|---:|
| 50 independent | 250 | 49.0 | 44.3 | 6.0% | 6.1% |
| 50 independent | 1,000 | 49.7 | 48.4 | 5.1% | 5.2% |
| 50 independent | 2,500 | 49.9 | 49.3 | 4.5% | 4.5% |
| lead-lag, 10 signals x 5 delays | 1,000 | 49.8 | 17.4 | 1.1% | 2.5% |
| holding periods 1-5, 10 signals | 1,000 | 28.7 | 14.3 | 2.8% | 4.9% |
| overlapping 5-bar, 20 at rho = 0.5 | 1,000 | 6.6 | 6.5 | 8.8% | 8.8% |

- *Independent.* The noise lowers the effective count by 10% at `T = 250` and
  3% at `T = 1,000`. In the DSR benchmark that is `E[max]` of 2.20 instead of
  2.24 standard errors at `T = 250`: slightly anti-conservative, and the reason
  the per-bar correlation stays the default. The max-T error is unchanged.
- *Holding periods.* Ten signals held for 1 to 5 bars are ten tests. The
  per-bar correlation counts 28.7 and the max-T is conservative (2.8%); the
  long-run correlation counts 14.3 and reaches the nominal 4.9%.
- *Lead-lag.* The count falls from 49.8 to 17.4 (10 would be exact) and the
  error rises from 1.1% to 2.5%. Still conservative: at bandwidth 8 the QS
  weight at lag 4 is 0.69, so copies 4 bars apart keep a long-run correlation
  of about 0.7 instead of 1.
- *Overlapping.* Every column has the same autocorrelation, so both matrices
  agree; the excess over 5% comes from the HAC t-statistics' tails, as in
  section 4, "Bootstrap max-T".

Alternatives considered:

- *Per-column AR(1) plug-in* (Andrews 1991), as `long_run_variance`
  uses: blind to lead-lag, see above.
- *VAR(1) plug-in.* Captures lagged relations, but needs `N^2` coefficients
  from `T` observations, which is not identified when configurations
  outnumber bars.
- *Fixed truncation lag* (Bartlett kernel up to `L` bars): simpler, but the
  user must know the longest lag between configurations; a data-driven choice
  degrades gracefully when there is none.
- *Clipping the spectral weights at zero* to force positive
  semi-definiteness: it changes the estimator away from the lag-window form
  that `long_run_variance` uses, for a problem that did not occur.

Limitations: one bandwidth for all pairs, so a single lagged pair among many
independent columns barely moves it; lags beyond about the bandwidth are
down-weighted (lead-lag row) unless the columns are aligned first (next
subsection); noisier than the per-bar correlation on short series; the null
influence `(r - mu) / sigma` ignores the `x^2` term of the full Sharpe-ratio
influence, which matters only for configurations with large per-period Sharpe
ratios.

### Lagged configurations (`hac.py`)

A kernel centred on lag 0 gives a copy `k` bars later the weight `k(k / b)`:
0.69 at `k = 4`, `b = 8`, and between -0.09 and 0 for `k` of 10 or more at
the bandwidths measured above. Copies 5-20 bars apart (a signal traded at several
execution delays, a rebalancing day searched over a week) are then counted as
separate tests almost in full: 47 effective trials for 10 signals at 5 delays
(table below). A longer bandwidth would reach them, but adds noise to every
pair.

**Shifted kernel.** For a pair whose relation sits at lag `s`, the estimate
`sum_i k((i - s) / b) Gamma(i)_ab` is consistent for the same `Omega_ab` (for
any fixed `s` the weights still tend to 1 at every lag as `b` grows) and puts
the full weight on the lag that carries the relation. Choosing `s` per pair and
filling the matrix element by element was prototyped first and rejected: the
result is not a kernel estimate of any one set of series, and it was indefinite
on every lagged family (smallest eigenvalue -0.2 to -0.75 for 50 columns). If `a`
and `b` are copies, their rows must be equal for the matrix to be positive
semi-definite, but their entries with a third column `c` were estimated at
different lags of `c` and differ by noise. Projecting onto the PSD cone then
pulled the copies' correlation from 0.99 to about 0.85, and the effective
number of trials for copies 0-20 bars apart was 22.6 instead of 10 (100 paths).

**Column alignment.** Instead every column gets one offset `d_a`, and the
kernel estimator is applied to the shifted series `y_a,t = x_a,t+d_a`. Since
`Cov(y_a,t+j, y_b,t) = Gamma(j + d_a - d_b)_ab`,

```
Omega^y_ab = sum_j k(j / b) Gamma^y(j)_ab = sum_i k((i - (d_a - d_b)) / b) Gamma(i)_ab
```

which is the shifted kernel with `s = d_a - d_b` for every pair at once. In the
frequency domain the shift is a phase factor, `F_a -> F_a exp(i omega d_a)`, so
`Omega^y = Re(G^H diag(K) G)` with the same kernel weights `K` as before: the
matrix has exactly the positive semi-definiteness of the unaligned estimator.
The zero padding grows by the spread of the offsets, so no lag wraps around,
and a test checks every element against the explicit shifted sum to `1e-12`.
The diagonal is unchanged.

**Offsets.** `lead_lag_offsets` scans the cross-correlations of the
standardised columns at lags `-L..L` (`L` matrix products, `O(L N^2 T)`), and
keeps for each pair the lag with the largest absolute value, as in the
lead-lag estimator of Hoffmann, Rosenbaum & Yoshida (2013). A pair counts as
related when that value exceeds

```
c = z_{1 - alpha / (2 (2L + 1))} / sqrt(T),   alpha = 1%
```

the two-sided normal threshold for white noise, Bonferroni-corrected for the
`2L + 1` lags searched. Related pairs form a graph; within each connected
component the offsets follow a maximum spanning tree on the absolute
cross-correlations (Kruskal 1956), walked breadth-first from any member with
`d_v = d_parent - lag(parent, v)`, then shifted so the earliest member has
offset 0. When pairs disagree (`a` leads `b` by 4, `b` and `c` move together,
`a` and `c` are weakly related at lag 1), the tree keeps the strongest
relations. Lag 0 wins ties, so columns that move together bar by bar keep
their relative offset 0. Columns related to nothing keep offset 0.

About 1% of unrelated pairs are linked by chance, more when columns are
autocorrelated, because the variance of a cross-correlation is then
`(1 + 2 sum_k rho_a(k) rho_b(k)) / T` (Bartlett), not `1 / T`. A chance link
moves one column by up to `L` bars relative to another unrelated one, which
changes their (near-zero) entry by noise of the same size as before: the
independent and independent-overlapping rows below are unchanged by the
alignment.

**Bandwidth.** Still `multivariate_bandwidth` of the unaligned columns. Choosing
it on the aligned columns (trimmed to their common rows) was tried: it shortens
the bandwidth on the delays-0-4 family from 8.0 to 5.6 bars, and gave the same
effective number of trials and family-wise error on every family to the first
decimal (200 paths), so the simpler choice stays.

**Measured.** `benchmarks/long_run_correlation.py --paths 1000`, the families of
the previous subsection plus copies 5-20 bars apart and independent overlapping
returns; `L` is the `max_lag` of the aligned column.

| family | T | L | eff. N, per-bar | long-run | aligned | FWER, per-bar | long-run | aligned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 independent | 250 | 5 | 49.0 | 44.3 | 44.3 | 6.0% | 6.1% | 6.1% |
| 50 independent | 1,000 | 5 | 49.7 | 48.4 | 48.5 | 5.1% | 5.2% | 5.2% |
| 50 independent | 1,000 | 20 | 49.7 | 48.4 | 48.4 | 5.1% | 5.2% | 5.2% |
| 50 independent | 2,500 | 5 | 49.9 | 49.3 | 49.3 | 4.5% | 4.5% | 4.5% |
| lead-lag, 10 signals x delays 0-4 | 1,000 | 5 | 49.8 | 17.4 | 10.8 | 1.1% | 2.5% | 4.4% |
| lead-lag, 10 signals x delays 0-20 by 5 | 1,000 | 20 | 49.7 | 47.1 | 12.2 | 1.4% | 1.4% | 4.1% |
| holding periods 1-5, 10 signals | 1,000 | 5 | 28.7 | 14.3 | 13.7 | 2.8% | 4.9% | 5.4% |
| overlapping 5-bar, 20 at rho = 0.5 | 1,000 | 5 | 6.6 | 6.5 | 6.5 | 8.8% | 8.8% | 8.8% |
| overlapping 5-bar, 20 independent | 1,000 | 5 | 19.8 | 19.7 | 19.6 | 9.7% | 9.7% | 9.9% |

- *Lead-lag.* Aligned, ten signals at five delays count as 10.8 and 12.2 trials
  (10 is exact) and the max-T error is 4.4% and 4.1% instead of 2.5% and 1.4%.
  The remaining excess over 10 is the noise of the kernel estimate: the
  copies' correlations are 0.99, not 1.
- *Holding periods.* The 1- to 5-bar sums of one signal are related at several
  lags at once, so no single offset lines them up; the alignment barely changes
  the count (14.3 to 13.7) and the error stays at the nominal level.
- *Independent, overlapping.* Unchanged to the Monte Carlo error: chance links
  cost nothing measurable, including on autocorrelated columns. The 9-10% error
  of the overlapping rows is the HAC t-statistics' tails, as before.

Cost: offsets plus estimate 0.02 s for `T = 1,000`, `N = 100`, `L = 10`; 1.3 s
for `N = 1,000`, `L = 10` and 1.8 s for `L = 20` (0.5 s and 0.4 s without
alignment); 1.1 s for `T = 2,520`, `N = 500`, `L = 20` (two 2.1 GHz cores).

Alternatives considered:

- *Per-pair shifted windows* with a PSD projection: indefinite, see above.
- *Longer bandwidth when the pilot sees lead-lag*: reaches distant lags only by
  widening every pair's window, which is the noise the plug-in balances away,
  and still needs to know how far to look.
- *Cross-correlation at the best lag as the correlation*: a per-bar quantity;
  it misses the autocorrelation that the long-run estimate is for (holding
  periods) and has the same PSD problem as per-pair windows.

Limitations: one offset per column, so a configuration related to two others
at inconsistent lags is aligned with the stronger relation only; the user
chooses `max_lag` (opt-in, default 0), and lags beyond it are treated as
before; the threshold assumes white-noise cross-correlations; `max_lag` must be
below `T / 2`.

### Serial dependence: stationary bootstrap (`bootstrap.py`)

Everything above assumes i.i.d. returns. A strategy that holds positions for
several bars, or trades a slow signal, has autocorrelated returns, and then the
closed-form standard error is wrong. For a small Sharpe ratio the estimation
error is dominated by the error in the mean, whose variance is

```
Var[mean] = (sigma^2 / T) * sum_{k=-inf..inf} rho(k)        (for large T)
```

For AR(1) returns with coefficient `phi` the sum is `(1 + phi) / (1 - phi)`, so
at `phi = 0.6` the true standard error is twice the i.i.d. one and PSR, MinTRL
and DSR are all overconfident. `sharpe_confidence_interval` measures this
instead of assuming it away, and reports the ratio of the two standard errors
(`standard_error_ratio`) so it can be read next to the PSR.

**Resampling.** The stationary bootstrap (Politis & Romano 1994) builds each
resample from blocks of consecutive bars, wrapping around the end of the
series; every bar starts a new block with probability `p = 1/b`, so block
lengths are geometric with mean `b`. Dependence within a block survives,
dependence across block boundaries is lost; the error from that shrinks as `b`
grows, while the variance of the bootstrap estimate grows with `b`.
`stationary_bootstrap_indices` draws one uniform per bar for the block
decision and one start per bar, finds the start of the current block with a
running maximum, and returns indices rather than resampled values so several
series (or several statistics) can share the same draws.

**Block length.** Politis & White (2004), with the correction of Patton,
Politis & White (2009), minimise the asymptotic MSE of the bootstrap variance
of the mean:

```
b_opt = (2 G^2 / D)^(1/3) * T^(1/3)
G     = sum_{|k| <= M} lambda(k/M) |k| R(k)
D     = 2 * (sum_{|k| <= M} lambda(k/M) R(k))^2
```

`R(k)` is the sample autocovariance (divisor `T`), `lambda` the flat-top window
(1 up to `|t| = 1/2`, linear to 0 at `|t| = 1`), and `M = 2 m_hat`, where
`m_hat` is the first lag of the first run of `K_N = 5` autocorrelations below
`2 sqrt(log10(T) / T)` in absolute value, searched up to
`ceil(sqrt(T)) + K_N`; without such a run, the last significant lag. The result
is clipped to `[1, ceil(min(3 sqrt(T), T/3))]`. The paper defines `m_hat` as the
lag *before* the run; the authors' reference code, and the `arch` package,
use the first lag of the run, which keeps `M >= 2` for white noise. This
implementation follows the code: on the deterministic test series in
`tests/test_bootstrap.py` it agrees with `arch` to 12 significant digits. For
AR(1), `G / sum R(k) = 2 phi / (1 - phi^2)`, which gives the closed form
`b_opt = (2 phi / (1 - phi^2))^(2/3) T^(1/3)`; the tests check the estimate
against it (within 15% in the median over seeds).

For anti-persistent (e.g. over-differenced) series the spectral density at
zero, the sum in `D`, is near zero: the mean's variance comes from
cancellations across distant bars, `b_opt` diverges and the upper bound
applies. The square in `D` makes the sign of the windowed estimate irrelevant;
returning `b = 1` when it comes out negative, which is tempting, would be the
wrong answer for exactly these series.

**Interval.** The Sharpe ratio of every resample is recomputed (sample standard
deviation, as in `sharpe_ratio`) and the interval is the `alpha/2` and
`1 - alpha/2` quantiles. On 200 simulated AR(1) series (`phi = 0.5`,
`T = 500`, true Sharpe ratio 0.1, 500 resamples each) the 95% interval covered
the true value 92.5% of the time; the i.i.d. normal interval with the
closed-form standard error covered it 73.5% of the time.

Alternatives considered:

- **Fixed-length blocks** (moving or circular block bootstrap). Lahiri (1999)
  shows they reach a smaller asymptotic MSE than the stationary bootstrap at
  their own optimal block length; Politis & Romano (1994) argue random
  lengths make the result less sensitive to the block length. Since the block
  length here is estimated from the same data, the robustness was preferred
  for the percentile interval. The studentized interval below needs whole
  blocks of equal length and uses circular blocks.
- **HAC standard errors alone** (delta method, normal quantiles). Cheaper and
  deterministic, but they rely on the asymptotic normality of the Sharpe ratio
  that fails first for short, skewed series. The studentized interval uses the
  HAC standard error for scale and the bootstrap for the shape.

Limitations:

- The block-length rule targets the variance of the *mean*. The Sharpe ratio
  is a smooth function of the first two moments, so the rule is a proxy, as in
  most applied work, not an optimum for the Sharpe ratio itself.
- Percentile intervals are only first-order accurate; with fewer than a few
  hundred bars, or heavy skew, expect under-coverage (see the table below).
- Cost is `O(n_boot * T)`: about 0.03 s for `T = 252`, 0.25 s for `T = 2,520`
  and 1.0 s for `T = 10,080` with 5,000 resamples (one core, NumPy). Resamples
  are processed in chunks of about 2^20 values to bound memory. The bootstrap
  loop is a candidate for the compiled core if it becomes a bottleneck, e.g.
  when bootstrapping every trial of a search.

### Serial dependence: studentized interval (`hac.py`, `bootstrap.py`)

`sharpe_confidence_interval(..., method="studentized")` follows Ledoit & Wolf
(2008), who bootstrap the studentized statistic `(SR* - SR) / se*` rather than
`SR*` itself. When the pivot's distribution depends less on unknown parameters
than the statistic's does, the bootstrap approximates it better; for smooth
functions of means this is the classical second-order argument, and Gotze &
Kunsch (1996) extend it to block bootstraps of dependent data, provided `se*`
is computed the way described below.

**Delta method.** Write `m1 = E[x]`, `m2 = E[x^2]` and
`SR = f(m1, m2) = m1 / sqrt(m2 - m1^2)`. With `v = m2 - m1^2`,

```
grad f = ( m2 / v^(3/2),  -m1 / (2 v^(3/2)) )
Var[SR_hat] ~ grad' Psi grad / T
```

where `Psi` is the long-run covariance matrix of `y_t = (x_t, x_t^2)`. For
i.i.d. normal returns (`Cov(x, x^2) = 2 m1 v`, `Var(x^2) = 4 m1^2 v + 2 v^2`)
this reduces to `(1 + SR^2 / 2) / T`, Lo's (2002) result, which the tests check.

**One series instead of a matrix.** Ledoit & Wolf estimate the 2x2 `Psi` with a
HAC kernel and form the quadratic form. Because `grad' Psi grad` is the
long-run variance of the scalar influence series

```
z_t = grad' (x_t - m1, x_t^2 - m2),
```

and kernel estimators are linear in the autocovariances, applying the kernel to
`z_t` gives the same number for any fixed bandwidth. The difference is in the
automatic bandwidth: on `z_t` it is chosen for the quantity that is needed, and
it does not depend on the units of the returns (with equal weights on the two
columns of `y_t`, returns in percent and returns as fractions give different
bandwidths, because `x^2` scales with the square). `v` is computed from centered
values, so a mean far from zero cannot cancel it.

**Kernel and bandwidth.** `long_run_variance` uses the quadratic-spectral kernel

```
k(x) = 3 / z^2 (sin(z) / z - cos(z)),   z = 6 pi x / 5
LRV  = R(0) + 2 sum_{j=1..T-1} k(j / S_T) R(j)
```

with `R(j)` the sample autocovariances (divisor `T`, all of them, computed with
one FFT) and Andrews' (1991) AR(1) plug-in bandwidth
`S_T = 1.3221 (alpha T)^(1/5)`, `alpha = 4 rho^2 / (1 - rho)^4`. The QS kernel is
positive definite, so the estimate is never negative, and it is optimal among
such kernels in Andrews' MSE sense. Near `x = 0` the closed form cancels to
about `z^2 / 3`; below `|x| = 0.02` the Taylor series
`1 - z^2/10 + z^4/280 - z^6/15120` is used (relative error under `1e-13`
against 50-digit arithmetic). The OLS estimate of `rho` can exceed 1 on short,
persistent series (it did, at 1.003, on 250 bars of a 20-bar moving average),
where the formula has no value; `rho` is capped at 0.97 in absolute value.
On the deterministic test series the bandwidth and the estimate agree with the
`arch` package's `QuadraticSpectral(bandwidth_method="andrews")` to 12
significant digits, and the prewhitened variant with
`PreWhitenedRecolored(lags=1, kernel="QuadraticSpectral")`.

**Newey-West bandwidth (opt-in).** `bandwidth="newey_west"` replaces the AR(1)
model in `alpha` by truncated sums of the sample autocovariances (Newey &
West 1994):

```
s0 = sum_{|j|<=n} R(j),   s2 = sum_{|j|<=n} j^2 R(j),   alpha = (s2 / s0)^2
```

with the same `S_T = 1.3221 (alpha T)^(1/5)`. Nothing is assumed about the
shape of the autocorrelation, so the slowly decaying autocorrelation of
squared returns under GARCH, which the AR(1) fitted at lag one summarises as
almost nothing, still lengthens the bandwidth. The cost is variance: `s2`
weights lag `j` by `j^2`, so the bandwidth is as noisy as the high-lag
autocovariances. `alpha` is capped at the Andrews value for `rho = 0.97`, and
the bandwidth is 0 if `s0 <= 0`.

The pilot `n` is the real choice. Newey & West's rate for the QS kernel,
`n = floor(4 (T / 100)^(2/25))`, gives 4 lags at `T = 1,000` and 5 at
`T = 5,000`; it reproduces `arch`'s `bandwidth_method="newey-west"` to 12
digits (tested), but it is too short to see either a 20-bar overlap or GARCH
persistence. The default here is `n = floor(12 (T / 100)^(2/9))`, the faster
rate Newey & West give for the Bartlett kernel with a larger constant: 20
lags at `T = 1,000`, 29 at `T = 5,000`. `newey_west_bandwidth(..., pilot_lags=)`
takes any other. Median estimated standard error over the simulated one, with
the 10th-90th percentiles, 1,000 paths per row
(`benchmarks/hac_bandwidth.py`):

| Returns | SR per period | T | Andrews | Newey-West, QS pilot | Newey-West |
| --- | --- | --- | --- | --- | --- |
| i.i.d. normal | 0.05 | 250 | 0.96 (0.90-1.00) | 0.94 (0.81-1.04) | 0.90 (0.65-1.09) |
| i.i.d. normal | 0.05 | 1,000 | 0.99 (0.97-1.02) | 0.99 (0.92-1.05) | 0.97 (0.82-1.10) |
| i.i.d. normal | 0.05 | 5,000 | 1.00 (0.99-1.02) | 1.00 (0.97-1.03) | 1.00 (0.92-1.07) |
| AR(1), 0.5 | 0.05 | 1,000 | 0.93 (0.87-1.00) | 0.92 (0.87-0.99) | 0.93 (0.80-1.06) |
| MA 5 | 0.05 | 1,000 | 0.98 (0.87-1.09) | 0.96 (0.91-1.02) | 0.97 (0.84-1.08) |
| MA 20 | 0.05 | 250 | 0.78 (0.54-1.04) | 0.62 (0.57-0.68) | 0.80 (0.70-0.91) |
| MA 20 | 0.05 | 1,000 | 0.90 (0.72-1.09) | 0.72 (0.69-0.74) | 0.89 (0.81-0.98) |
| MA 20 | 0.05 | 5,000 | 0.94 (0.84-1.05) | 0.84 (0.83-0.86) | 0.93 (0.87-1.00) |
| GARCH(1, 1) | 0.05 | 1,000 | 0.97 (0.94-1.01) | 0.97 (0.90-1.04) | 0.94 (0.78-1.09) |
| GARCH(1, 1) | 0.5 | 250 | 0.75 (0.69-0.83) | 0.75 (0.64-0.89) | 0.75 (0.55-0.99) |
| GARCH(1, 1) | 0.5 | 1,000 | 0.75 (0.71-0.80) | 0.77 (0.70-0.87) | 0.84 (0.70-1.05) |
| GARCH(1, 1) | 0.5 | 5,000 | 0.69 (0.67-0.73) | 0.74 (0.69-0.82) | 0.85 (0.75-1.01) |

(The script also prints `T = 250` and `5,000` for AR(1), MA 5 and GARCH at
0.05; they show the same pattern.) GARCH is `alpha = 0.1`, `beta = 0.85`.
The long pilot recovers a third to a half of the GARCH gap at `T >= 1,000`
and matches the Andrews rule on overlapping returns, where the QS pilot
leaves the error of 20-bar overlaps 16 to 38% short. It is not the default because it widens the spread: on 250
i.i.d. bars the 10th percentile drops from 0.90 to 0.65, so one series in
ten has its error understated by a third or more, and at daily Sharpe ratios
(0.05-0.1) the Andrews rule is already within 7% everywhere except on
20-bar overlaps. Use it for strategies with a large per-period
Sharpe ratio (intraday bars, market making) and at least 1,000 bars. Nothing
here fixes `T = 250`: 250 bars do not hold enough high-lag autocovariance to
estimate persistence from.

**No prewhitening by default.** Ledoit & Wolf prewhiten with a VAR(1)
(Andrews & Monahan 1992): fit an AR(1), apply the kernel to its residuals and
recolor by `1 / (1 - a)^2`. It removes most of the kernel's downward bias for
AR-like series, but overlapping holding periods, the most common source of
dependence in backtests, are moving averages, and there it backfires: the
residuals of an AR(1) fitted to a `k`-bar moving average have a negative
autocorrelation at lag `k`, which the bandwidth chosen from the residuals'
small first-order autocorrelation is too short to see. Median estimated
standard error over the simulated one (200 series each; "MA k" is a `k`-bar
moving average of white noise, Sharpe ratio 0.05):

| Returns | T = 250, plain | T = 250, prewhitened | T = 1,000, plain | T = 1,000, prewhitened |
| --- | --- | --- | --- | --- |
| i.i.d. | 1.02 | 1.02 | 1.00 | 1.00 |
| AR(1), 0.3 | 0.96 | 1.01 | 0.97 | 1.00 |
| AR(1), 0.5 | 0.92 | 0.99 | 0.97 | 1.01 |
| AR(1), 0.8 | 0.87 | 0.96 | 0.93 | 0.99 |
| MA 5 | 0.94 | 1.40 | 0.94 | 1.46 |
| MA 20 | 0.75 | 1.28 | 0.89 | 1.35 |

A 40% overstatement makes every strategy with overlapping trades look
unproven, while the plain kernel errs by at most 13% at `T = 1,000`. Plain is
the default; `prewhiten=True` is available for returns known to be AR-like.

**Bootstrap world.** Resamples are `ceil(T / b)` circular blocks of length `b`
(Politis & Romano 1992), so their length `L` is a whole number of blocks. In
each, `SR*` is the Sharpe ratio (sample standard deviation, as everywhere) and
`se*` the block-sum estimate of Gotze & Kunsch (1996),

```
zeta_j = b^(-1/2) * sum_{t in block j} z*_t,     se* = sqrt( mean_j(zeta_j^2) / L ),
```

with `z*` the influence series of the resample, centered at the resample's own
moments. This is the long-run variance that the circular block bootstrap
actually reproduces; a kernel estimate inside each resample would studentize
with a different variance than the bootstrap distribution has, and lose the
second-order property. Using `L >= T` instead of truncating to `T` is harmless
for a studentized statistic, whose distribution does not depend on the length
to first order.

**Interval.** `SR -/+ q se`, with `q` the `confidence` quantile of `|t*|` and
`se` the HAC standard error of the observed series. Symmetric bootstrap-t
intervals have a smaller coverage error than equal-tailed ones for smooth
statistics (Hall 1988), and Ledoit & Wolf use the symmetric form; the cost is
that the interval cannot be skewed when the sampling distribution is.

**Block length.** Politis & White (2004) give the circular block bootstrap its
own optimum, `D = (4/3) g(0)^2` instead of `2 g(0)^2`, so its length is
`(3/2)^(1/3)`, about 1.145, times the stationary one
(`optimal_block_length(..., kind="circular")`, checked against `arch`). It is
computed on the influence series `z_t` rather than on the returns, since `z_t`
is what the Sharpe ratio's variance depends on; for a small Sharpe ratio the
two are proportional. Ledoit & Wolf choose `b` by calibration instead, which
costs a few hundred intervals; that is the opt-in
`block_length="calibrated"` below, and the plug-in rule stays the default.

**Coverage.** 95% intervals, 300 series per row, 299 resamples, true Sharpe
ratio 0.1:

| Returns | T | percentile | studentized, plain | studentized, prewhitened |
| --- | --- | --- | --- | --- |
| i.i.d. | 250 | 95.0% | 94.7% | 94.0% |
| AR(1), 0.5 | 250 | 89.7% | 94.0% | 95.0% |
| AR(1), 0.8 | 250 | 83.7% | 88.3% | 90.7% |
| MA 5 | 250 | 89.0% | 92.7% | 98.7% |
| MA 20 | 250 | 81.0% | 89.3% | 97.3% |
| i.i.d. | 1,000 | 93.7% | 96.0% | 96.0% |
| AR(1), 0.5 | 1,000 | 92.0% | 93.7% | 94.3% |
| AR(1), 0.8 | 1,000 | 92.7% | 95.0% | 96.0% |
| MA 5 | 1,000 | 88.7% | 94.0% | 99.3% |
| MA 20 | 1,000 | 89.0% | 90.7% | 98.7% |

The studentized interval is closer to 95% than the percentile interval in every
dependent case. On 120 bars of AR(1) with coefficient 0.5 (the setting of the
test in `tests/test_bootstrap.py`) it covered 93% against 86.5%.

**Calibrated block length (opt-in).** `calibrated_block_length` is
Algorithm 3.1 of Ledoit & Wolf (2008), an instance of Loh's (1987) idea of
calibrating a confidence level by simulation:

1. fit a model `P` to the returns;
2. simulate `K` pseudo series of length `T` from `P`;
3. on each, build the studentized interval with every candidate `b`;
4. keep the `b` whose share of intervals that cover the Sharpe ratio of `P`
   is closest to the nominal level (the shortest one on ties).

Choices made here:

- *Model.* Ledoit & Wolf fit a first-order vector autoregression to their
  pair of return series; for one series that is an AR(1),
  `x_t - m = phi (x_{t-1} - m) + e_t` around the sample mean `m`. It is
  fitted by Yule-Walker, so `phi` is the lag-one sample autocorrelation
  (0.11.0 used least squares, whose denominator leaves out the last bar; the
  two differ by `O(1 / T)`). `ar_order=p` fits an AR(p) the same way, by the
  Durbin-Levinson recursion on the biased autocovariances, and
  `ar_order="aic"` takes the order that minimises
  `AIC(p) = T log(v_p) + 2p` over `p = 0 .. min(10 log10(T), T / 5)` (the
  search range of R's `ar()`, capped so every order keeps five bars per
  coefficient), with `v_p` the recursion's innovation variance (Akaike
  1974). Yule-Walker estimates from biased autocovariances are always
  stationary; if the largest root modulus `r` of
  `z^p - a_1 z^(p-1) - ... - a_p` exceeds 0.97, `a_k` is multiplied by
  `(0.97 / r)^k`, which scales every root by `0.97 / r` (for an AR(1) this is
  the cap on `|phi|` of the Andrews bandwidth). Residuals are centred and
  drawn i.i.d. from their empirical distribution, so the pseudo world keeps
  the returns' marginal shape (skew, fat tails) and short-range
  autocorrelation, but not volatility clustering. Pseudo series start after
  a burn-in of `log(1e-6) / log(r)` bars, long enough for the start values
  to decay to `1e-6` of their size.
- *Target.* The coverage is measured against the pseudo world's own Sharpe
  ratio, not against the observed one: `m / sqrt(s_e^2 g)` with `s_e^2` the
  mean square of the centred residuals and `g` the stationary variance of
  the AR(p) per unit innovation variance. Stepping the Durbin-Levinson
  recursion down from `a_1 .. a_p` gives the reflection coefficients
  `k_1 .. k_p`, and `g = 1 / prod(1 - k_m^2)` (Brockwell & Davis 1991,
  section 5.2), `1 / (1 - phi^2)` for an AR(1); tested against the sum of the
  squared impulse responses. The model and observed Sharpe ratios differ by
  `O(1 / T)`, but the model's value is exact and costs nothing.
- *Candidates.* 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, up to the
  Politis-White bound `ceil(min(3 sqrt(T), T / 3))`, so 10 candidates at
  `T = 120` and 11 at `T = 250`; any other set can be passed, each shorter
  than the series (a block of every bar has no studentized interval: every
  resample is a rotation with the observed Sharpe ratio).
- *Monte Carlo error.* Every candidate is evaluated on the same `K` pseudo
  series, and with the same random numbers per series, so their coverages
  differ by the block length and not by fresh noise. The coverage of one
  candidate still has a standard error of about 1.5 points at the default
  `K = 200`; neighbouring candidates are often within it, so the chosen
  length is itself noisy. Smoothing the curve before picking does not
  help (below).

Coverage of 95% intervals, 300 series per row, 299 resamples, true Sharpe
ratio 0.1, plug-in against calibrated block length with the AR(1) pseudo
world (the default) and with the order chosen by AIC; "width" is the median
ratio of the calibrated interval's width to the plug-in one
(`benchmarks/calibrated_block_length.py`, with `--ar-order aic` for the AIC
columns; the series are the same in both runs):

| Returns | T | plug-in | AR(1) | AIC | block, plug-in | block, AR(1) | block, AIC | width, AR(1) | width, AIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| i.i.d. | 120 | 93.7% | 94.0% | 94.0% | 1 | 2 | 2 | 1.03 | 1.02 |
| AR(1), 0.5 | 120 | 91.3% | 92.7% | 92.7% | 5 | 10 | 8 | 1.07 | 1.05 |
| AR(1), 0.8 | 120 | 90.7% | 93.0% | 92.3% | 10 | 16 | 16 | 1.17 | 1.14 |
| MA 5 | 120 | 94.7% | 95.7% | 93.3% | 7 | 16 | 12 | 1.21 | 1.05 |
| MA 20 | 120 | 81.0% | 92.3% | 90.7% | 15 | 32 | 32 | 1.66 | 1.54 |
| GARCH(1, 1) | 120 | 94.3% | 95.3% | 96.3% | 2 | 3 | 2 | 1.03 | 1.03 |
| i.i.d. | 250 | 94.3% | 94.3% | 94.3% | 1 | 3 | 3 | 1.03 | 1.03 |
| AR(1), 0.5 | 250 | 93.7% | 93.0% | 91.7% | 7 | 12 | 12 | 1.03 | 1.03 |
| AR(1), 0.8 | 250 | 93.0% | 94.0% | 95.0% | 14 | 24 | 24 | 1.09 | 1.10 |
| MA 5 | 250 | 92.3% | 96.3% | 93.0% | 10 | 24 | 14 | 1.15 | 1.04 |
| MA 20 | 250 | 88.7% | 95.7% | 93.3% | 22 | 48 | 48 | 1.27 | 1.19 |
| GARCH(1, 1) | 250 | 94.7% | 95.0% | 95.3% | 2 | 2 | 2 | 1.02 | 1.02 |

With the AR(1), where the plug-in length is far too short, calibration
closes most of the gap: 20-bar overlaps go from 81.0% to 92.3% at `T = 120`
and from 88.7% to 95.7% at `T = 250`, at 1.66 and 1.27 times the width, and
AR(1) 0.8 at `T = 120` from 90.7% to 93.0%. Where it is about right
(i.i.d., GARCH at this Sharpe ratio, AR(1) 0.5) coverage moves by at most
1.4 points either way, about the Monte Carlo error of 1.3 points per entry,
and the width by 2-7%. On 5-bar overlaps it overshoots, 95.7% and 96.3%
with intervals 15-21% wider: the AR(1) fitted to a 5-bar moving average has
a lag-one coefficient of about 0.78 and so asks for blocks of 16-24 bars,
where the dependence itself ends after 4. These rows replace the ones of
0.11.0, which used the least-squares AR(1); the two agree within a point on
every row.

*AIC order (opt-in).* A longer autoregression approximates a moving average
better: on 5-bar overlaps AIC picked a median order of 11 at `T = 120` and
16 at `T = 250`, the calibrated blocks shrank to 12-14 bars and the width to
1.04-1.05 times the plug-in one. But coverage fell below the nominal level
by about as much as the AR(1) had overshot it (93.3% and 93.0% against
95.7% and 96.3%), and on 20-bar overlaps it lost 1.6-2.4 points. Over the 12
rows the mean distance from 95% was 1.2 points with the AR(1) and 1.8 with
AIC, so the AR(1) stays the default. The likely reason is that the pseudo
world is fitted to one short sample: sample autocorrelations are biased
towards zero, so a model that reproduces them faithfully has less dependence
than the returns, and the calibration picks blocks that are too short for
them. The AR(1)'s slow decay happens to offset that bias on moving averages.
On 20-bar overlaps at `T = 120` the search range (20 lags) barely reaches
the lag where the overlap ends, and AIC mostly chose orders 1-3, so the two
pseudo worlds differ less there than at `T = 250`, where it chose 21.

*Bias-corrected AR(1) (opt-in).* If the shortfall on AR rows comes from a
pseudo world that is less persistent than the returns, correcting the
fitted coefficient should close it. With an estimated mean, the
Yule-Walker estimate `r` (the lag-one sample autocorrelation) has bias
`-(1 + 4 phi) / T + O(T^-2)`, one `phi / T` more than least squares'
`-(1 + 3 phi) / T` (Marriott & Pope 1954, Kendall 1954; Tjostheim & Paulsen
1983 for Yule-Walker). Solving `phi - (1 + 4 phi) / T = r` for `phi` gives
`phi_bc = (T r + 1) / (T - 4)`, which `bias_correct=True` uses (AR(1) only,
before the 0.97 cap). Simulated with 20,000 AR(1) series per cell, the
first-order bias `T (mean(r) - phi)` was -1.00, -3.18, -4.30 and -5.09 at
`T = 120` for `phi` = 0, 0.5, 0.8 and 0.9 (theory -1.0, -3.0, -4.2, -4.6),
and -0.00, -0.19, -0.11 and -0.51 after the correction
(`benchmarks/ar1_bias.py`; the test suite checks the same at `T = 120`). On the coverage benchmark, same series as
above (`--bias-correct`):

| Returns | T | AR(1) | bias-corrected | block, AR(1) | block, corrected | width, AR(1) | width, corrected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| i.i.d. | 120 | 94.0% | 94.0% | 2 | 2 | 1.03 | 1.03 |
| AR(1), 0.5 | 120 | 92.7% | 93.0% | 10 | 12 | 1.07 | 1.09 |
| AR(1), 0.8 | 120 | 93.0% | 93.7% | 16 | 16 | 1.17 | 1.26 |
| MA 5 | 120 | 95.7% | 95.7% | 16 | 16 | 1.21 | 1.28 |
| MA 20 | 120 | 92.3% | 93.0% | 32 | 32 | 1.66 | 1.75 |
| GARCH(1, 1) | 120 | 95.3% | 95.3% | 3 | 3 | 1.03 | 1.03 |
| i.i.d. | 250 | 94.3% | 94.3% | 3 | 3 | 1.03 | 1.03 |
| AR(1), 0.5 | 250 | 93.0% | 93.0% | 12 | 12 | 1.03 | 1.05 |
| AR(1), 0.8 | 250 | 94.0% | 94.3% | 24 | 24 | 1.09 | 1.11 |
| MA 5 | 250 | 96.3% | 96.7% | 24 | 24 | 1.15 | 1.15 |
| MA 20 | 250 | 95.7% | 94.3% | 48 | 48 | 1.27 | 1.28 |
| GARCH(1, 1) | 250 | 95.0% | 95.7% | 3 | 3 | 1.02 | 1.02 |

The correction moves in the expected direction on the persistent rows at
`T = 120` (AR(1) 0.5 and 0.8 and 20-bar overlaps gain 0.3-0.7 points, with
intervals 2-8% wider; 5-bar overlaps are 6% wider at the same coverage)
and leaves the i.i.d. and GARCH rows within 0.7 points. But every change is inside the Monte Carlo error of about 1.3
points, and the mean distance from 95% over the 12 rows goes only from 1.23
to 1.15 points. The AR(1) rows, where the pseudo world has the right form,
still cover 93.0-93.7% at `T = 120`, so the bias of the coefficient is not
the main reason the calibration falls short there; the noise in the chosen
length (above) and the sampling error of the pseudo world's other
ingredients (the residuals, the mean) are what is left. The correction stays
opt-in. A pseudo world that fits no parametric model (a stationary
bootstrap of the returns) is the remaining idea.

*Noise in the chosen length.* On every process of the benchmark the mean
coverage rises with the block length, so a natural smoother is the isotonic
(least-squares non-decreasing) fit of the curve, which pools neighbouring
candidates that are out of order. To see whether it makes the choice less
noisy, `benchmarks/calibration_stability.py` calibrates each of 10 series
per process (true Sharpe ratio 0.1) with 10 seeds, at the defaults of 200
pseudo series and 299 resamples, and measures how far the chosen length moves from
seed to seed (standard deviation of `log2 b`, so 1.0 is a factor of two),
with the current rule ("closest") and after the isotonic fit. "Common
shift" is the share of the seed-to-seed variance of the coverage curve that
moves every candidate alike (the variance of the curve's mean over the
candidates, against the variance around it), and "width CV" the spread of
the calibrated interval's width across seeds with the current rule, the
interval's own resamples held fixed so that only the block length changes:

| Returns | T | block, closest | block, isotonic | sd log2(b), closest | sd log2(b), isotonic | choice changed | common shift | width CV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| i.i.d. | 120 | 2 | 1 | 0.97 | 1.03 | 30% | 59% | 4.9% |
| AR(1), 0.5 | 120 | 12 | 12 | 0.73 | 0.64 | 9% | 67% | 7.5% |
| AR(1), 0.8 | 120 | 16 | 16 | 0.37 | 0.37 | 0% | 74% | 17.8% |
| MA 5 | 120 | 16 | 16 | 0.29 | 0.29 | 0% | 74% | 14.3% |
| MA 20 | 120 | 32 | 32 | 0.08 | 0.08 | 0% | 79% | 5.8% |
| GARCH(1, 1) | 120 | 2 | 1 | 0.92 | 1.03 | 31% | 61% | 4.4% |
| i.i.d. | 250 | 3 | 3 | 1.31 | 1.44 | 36% | 71% | 3.8% |
| AR(1), 0.5 | 250 | 12 | 12 | 1.26 | 1.12 | 21% | 74% | 7.2% |
| AR(1), 0.8 | 250 | 24 | 24 | 0.54 | 0.57 | 2% | 79% | 8.7% |
| MA 5 | 250 | 24 | 24 | 0.58 | 0.55 | 4% | 78% | 7.6% |
| MA 20 | 250 | 48 | 48 | 0.04 | 0.04 | 0% | 85% | 1.0% |
| GARCH(1, 1) | 250 | 2 | 1 | 1.31 | 1.46 | 44% | 75% | 5.1% |

The isotonic fit changes the choice in up to 44% of the calibrations but
does not make it steadier: the spread grows on i.i.d. and GARCH returns,
shrinks by 0.09-0.14 only on AR(1) 0.5, and moves by at most 0.03
elsewhere. The reason is in the "common shift" column. Because every
candidate is evaluated on the same pseudo series, 59-85% of the Monte Carlo error raises or lowers the whole
curve together; no smoother across candidates can remove that part, and on
a flat curve the fit only adds ties, which go to the shortest candidate.
The noise matters least where it is largest: on i.i.d. and GARCH returns
the chosen length wanders by a factor of 1.9-2.5, but the curve is flat
there and the interval's width moves by 3.8-5.1%. On AR(1) 0.8 and 5-bar
overlaps at `T = 120` the width is sensitive (14-18%) and the length moves
by a factor of 1.2-1.3. The curve is therefore not smoothed; the lever that
does reduce the noise is `n_pseudo`, whose error falls like `1 / sqrt(K)`.

The default stays the plug-in rule because calibration costs a few seconds
per series (below) and because its pseudo world is a model: where the model
fits (AR returns) the gain is real but small; where the returns are
moving averages the AR(1) fitted to them decays more slowly than they do,
which helps when the plug-in length is far too short (20-bar overlaps) and
over-widens when it is not (5-bar overlaps).

**Cost.** One FFT for the HAC error (under 1 ms at `T = 10,080`). A resample is
`ceil(T / b)` whole circular blocks, so its mean, variance and the block sums
of its influence series are linear in the sums of `d = x - mean(x)` and `d^2`
over each block: with `u = d - delta` (`delta` the resample's mean of `d`),
`sum u = S1_j - b delta` and `sum u^2 = S2_j - 2 delta S1_j + b delta^2`, and

```
z_t = v^(-3/2) (v u_t - m1 (u_t^2 - v) / 2)
```

sums over a block from those two numbers. The sums are computed once for every
start (cumulative sums over the wrapped series), so a resample costs
`O(T / b)` instead of `O(T)`. Centring by the sample mean first keeps `v`
from cancelling when the mean is large against the noise (tested at a mean
of three standard deviations). The draws are the ones
`circular_block_bootstrap_indices` makes from the same generator, and the
quantiles agree with the explicit resamples to `1e-9` relative (tested); a
resample is flat only if its blocks' extremes all coincide, which is checked
exactly. 5,000 resamples on AR(1) 0.3 returns with the plug-in length:

| T | block length | explicit resamples | block sums |
| --- | --- | --- | --- |
| 252 | 1 | 0.033 s | 0.026 s |
| 2,520 | 11 | 0.26 s | 0.023 s |
| 10,080 | 18 | 0.85 s | 0.052 s |

`calibrated_block_length` at its defaults took 0.83 s, 1.35 s and 3.8 s at
`T = 120`, 250 and 1,000 (1.8 s, 3.6 s and 15.2 s with explicit resamples).
Most of what remains is spent on the shortest candidates, which gain least
from block sums (`b = 1` and 2 are about half of the resampled values).

A resample whose blocks all start at the same bar repeats one block; its
influence sums vanish and `t*` is undefined. It is counted as `|t*| = inf`,
which widens the interval, as dividing by round-off did before. With
`n = ceil(T / b)` blocks this happens with probability `T^(1 - n)`, which
matters only for a handful of blocks (4 blocks of 32 on 120 bars: `6e-7` per
resample).

Limitations:

- Persistent volatility at a large per-period Sharpe ratio. The variance term
  of `z_t` carries weight of order `SR^2`, and GARCH makes the squared returns
  weakly but slowly autocorrelated. On GARCH(1,1) returns (`alpha = 0.1`,
  `beta = 0.85`, `T = 5,000`) with a per-period Sharpe ratio of 0.5, the
  simulated standard error was 0.0222; the HAC estimate (0.0155), Lo's and
  Mertens' formulas and the stationary bootstrap (all about 0.015) missed it by
  a third. The AR(1) plug-in sees only the small first-order autocorrelation
  of `z_t`. `bandwidth="newey_west"` closes about half of the gap (0.69 ->
  0.85 of the simulated error over 1,000 paths, above), not all of it, and
  is noisier. At
  daily Sharpe ratios (0.05-0.1) the variance term is negligible.
- The default block length is a plug-in rule, and it inherits the rule's
  bias for long overlaps on short series (20-bar overlaps: 81% coverage at
  `T = 120`, 89% at `T = 250`).
  The calibrated length (opt-in, above) is closer to the nominal level but
  only as good as its pseudo world: it does not see volatility clustering,
  with the AR(1) it over-widens intervals on short moving-average
  dependence, and with the AIC order it under-covers them by about as much.

## 3. Probability of backtest overfitting (`pbo.py`)

Combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado &
Zhu 2017):

1. Split the `(T, N)` trial matrix into `S` contiguous row blocks.
2. For each of the `C(S, S/2)` ways to choose half the blocks as in-sample,
   find the IS-best configuration `n*` and its OOS relative rank
   `w = rank_OOS(n*) / (N + 1)`.
3. Record the logit `lambda = log(w / (1 - w))`. PBO is the fraction of splits
   with `lambda <= 0`, i.e. where the IS winner is in the bottom half OOS.

Choices:

- **Contiguous blocks, not shuffled rows**, to preserve serial dependence inside
  each block. Blocks are made with `numpy.array_split`, so `T` need not be a
  multiple of `S`.
- **`S = 16` by default** (12,870 splits), the value used in the paper. `S` must
  be even so IS and OOS have equal size, which is what makes the procedure
  symmetric. `audit_overfitting` reduces `S` automatically for short histories.
- **Ties in OOS rank** use average ranks, so a tie does not systematically
  favour or penalise the selected configuration.
- **Fast path for the Sharpe ratio.** A Sharpe ratio only needs the count, sum
  and sum of squares of the returns. These are computed once per block
  (`S x N`), and the IS statistics of a chunk of splits come from one matrix
  product of a `(chunk, S)` 0/1 indicator matrix with the block sums; OOS
  statistics are totals minus IS. This reduces the cost of a split from
  `O(T N)` to `O(S N)`, independent of `T`. Custom metrics fall back to an
  explicit loop because they may not decompose over blocks.
- **Chunking** (1,024 splits at a time) bounds memory for large `N`.
- **Extra outputs.** Besides PBO, the result keeps the per-split IS and OOS
  performance of the selected configuration, the probability of an OOS loss and
  the slope/intercept of OOS on IS performance ("performance degradation" in
  the paper). A strongly negative slope is a second, independent sign of
  overfitting.

PBO measures whether *choosing* the in-sample winner adds value over the other
configurations, not whether the family has an edge. When every configuration
has about the same true performance (24 look-backs of one momentum signal,
say), the IS and OOS performance vectors come from disjoint blocks, so the IS
winner's OOS rank is close to uniform and PBO is about 0.5 *on average* -
whatever the size of the shared edge. On a single path it scatters widely
around 0.5: conditional on the realised sample, each configuration's IS and OOS
halves add up to its full-sample total, and when those totals are nearly equal
the IS leader tends to trail OOS. The bundled example is such a path: PBO is
0.83 while the selected configuration loses money in 2.3% of OOS halves. Both
numbers are correct; they answer different questions.

An earlier version of this section said PBO rises above 0.5 more reliably the
stronger the shared edge. The simulation below does not support that: the
median stays at 0.48-0.50 for every family without a better configuration,
with or without an edge.

### Shared edge: grading PBO with the OOS loss probability

Graded on PBO alone, a family with a shared edge fails the check on about half
of its paths, at random. The check therefore also looks at the probability that
the IS winner loses money OOS (`PBOResult.prob_oos_loss`): when PBO is at or
above `pbo_fail` but that probability is at most
`Thresholds.pbo_shared_edge_loss` (5%), the grade is `warn` instead of `fail`,
and the detail says the configurations share an edge but picking the IS best
adds nothing. The OOS halves are not used for the selection, so a winner that
stays profitable in 95% of them is evidence that the family, not the selection,
carries the edge.

`benchmarks/pbo_oos_loss.py` (T = 1,008, N = 24, 400 paths per family, seed 11;
annual Sharpe ratios, `rho` the correlation between configurations):

| family | median PBO | PBO >= 0.5 | median OOS loss | PBO check fails (PBO only / with exception) | audit fails (PBO only / with exception) |
|---|---:|---:|---:|---:|---:|
| independent, no edge | 0.48 | 48% | 47.2% | 48% / 48% | 100% / 100% |
| rho = 0.8, no edge | 0.48 | 45% | 54.8% | 45% / 45% | 100% / 100% |
| rho = 0.95, no edge | 0.48 | 48% | 51.1% | 48% / 45% | 100% / 100% |
| independent, one edge (SR 1.5) | 0.21 | 10% | 21.6% | 10% / 10% | 71% / 71% |
| rho = 0.8, shared SR 0.7 | 0.49 | 48% | 8.5% | 48% / 34% | 92% / 86% |
| rho = 0.8, shared SR 1.5 | 0.50 | 49% | 0.1% | 49% / 5% | 63% / 28% |
| rho = 0.95, shared SR 1.0 | 0.50 | 50% | 2.0% | 50% / 19% | 89% / 74% |
| rho = 0.95, shared SR 1.5 | 0.49 | 48% | 0.0% | 48% / 6% | 66% / 33% |

Zero-mean families keep their PBO failures except for 3% of the paths with
correlation 0.95, where a common factor that happened to drift up made every
configuration profitable; the audit still fails all of them, on the DSR or the
haircut. A single real edge is unaffected. For shared edges the random PBO
failures mostly disappear; what remains of the audit failures comes from the
haircut, which counts 24 highly correlated tests as 24 (see "Effective number
of trials" in the roadmap ideas).

Decisions:

- *Downgrade, never upgrade.* A high PBO still means the IS ranking carries no
  information, so the check warns: expect the family's typical performance, not
  the winner's. A PBO in the warn band stays `warn` whatever the loss
  probability.
- *5% rather than 10%.* With `--limit 0.1` the zero-mean families lose 5
  points of their PBO failures at correlation 0.95 (3 at 5%) and 1 point at
  0.8 (none at 5%); the shared-edge families lose 3-8 more points, mostly the
  weaker ones (SR 0.7-1.0) whose loss probability sits near the threshold. The
  check grades only PBO's question and should not rely on DSR and the haircut
  to catch a lucky common factor, so the stricter value is the default.
- *The loss probability is not a p-value.* The 12,870 OOS halves overlap
  heavily, so 5% of them losing money is a descriptive threshold, not a 5% test.
  Whether the family's edge is significant is the DSR's and the haircut's job.
- *Opt-out.* `pbo_shared_edge_loss=None` grades on PBO alone, as before 0.3.0.
- *Alternative considered:* grading on the median OOS Sharpe ratio of the IS
  winner instead of the loss probability. It needs a threshold in Sharpe units
  that depends on the sampling frequency, while the loss probability is
  unit-free and already reported.

Limitations: CSCV assumes the trial matrix contains *every* configuration that
was tried, and that performance is roughly stationary across blocks. The cost
is `C(S, S/2)` - doubling `S` from 16 to 32 multiplies it by about 46,000 - so
`S` above 20 takes seconds to minutes even in the compiled kernel described
below.

### Measured cost (baseline for stage E)

`benchmarks/bench_cscv.py` times `probability_of_backtest_overfitting` with
the default Sharpe-ratio metric on `T = 2,520` rows of noise (the values do
not change the work). Best of three runs, NumPy 2.5, Python 3.13, one core of
a 2.3 GHz Xeon (cloud VM); times on another machine will differ, the ratios
should not by much:

| S | splits | N = 10 | N = 100 | N = 1,000 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 924 | 0.001 s | 0.007 s | 0.111 s |
| 16 | 12,870 | 0.016 s | 0.098 s | 1.36 s |
| 20 | 184,756 | 0.232 s | 1.37 s | 17.4 s |

The cost per split is flat in `S` (about 1.3, 7.5 and 100 microseconds for
`N` = 10, 100 and 1,000), as the block-sum fast path intends, so total time is
`C(S, S/2)` times a per-split cost that grows slightly faster than linearly in
`N`. A profile of `S = 16, N = 1,000` splits the 1.4 s as:

| Step | Share |
| --- | ---: |
| `scipy.stats.rankdata` of every OOS row (sort of `N` values per split) | 59% |
| Sharpe ratios from sums (`sqrt`, division) for IS and OOS | 25% |
| Indicator matrix products and the rest of `_split_performance_sharpe` | 12% |
| `put_along_axis` / `take_along_axis` and other glue | 4% |

The largest item did more than it needed to: only the OOS rank of the IS
winner is used, and one value's average rank is a count of smaller and equal
values (`rank = #below + (#equal + 1) / 2`), `O(N)` instead of the
`O(N log N)` sort. With that change (`_rank_of_selected`, tested against
`rankdata` on data with ties), same machine and settings:

| S | splits | N = 10 | N = 100 | N = 1,000 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 924 | 0.001 s | 0.003 s | 0.048 s |
| 16 | 12,870 | 0.011 s | 0.044 s | 0.520 s |
| 20 | 184,756 | 0.180 s | 0.654 s | 8.55 s |

That is 2.0-2.6 times faster for `N` of 100 and more. Ranking is now 5% of the
profile; computing the Sharpe ratios from the sums is 58% and the matrix
products 29%. This NumPy path is the baseline the C++ core has to beat.

A custom `metric` takes the explicit loop: 0.94 s for `S = 12` and 9.1 s for
`S = 16` at `N = 100`, about 90 times the fast path, almost all of it in the
Python-level loop and the callable. A compiled core cannot speed up a Python
callable, so stage E targets the Sharpe-ratio path only.

### Compiled kernel (stage E)

The Sharpe-ratio path of CSCV also runs in a C++20 kernel
(`cpp/src/cscv.cpp`), exposed to Python as `backtest_audit._cscv` and selected
with `probability_of_backtest_overfitting(..., backend="auto" | "cpp" | "numpy")`.

**What crosses the boundary.** Python still validates the input and reduces
the `(T, N)` matrix to per-block counts, sums and sums of squares (`S x N`,
computed once per run). The kernel receives only those and evaluates every
split. This keeps the C++ side free of NaN handling, `array_split` row
arithmetic and error messages about user input, and it makes the kernel
testable on its own: the GoogleTest suite builds block statistics from raw
returns and compares the kernel with a direct implementation (two-pass
Sharpe ratios over the rows of each half, full sort for the rank). Outputs are
NumPy arrays allocated by the caller and filled in place, so no ownership
crosses the boundary, and the binding releases the GIL while the loop runs.

**Same answers as NumPy.** Split results are stored in lexicographic order of
the IS half-sets, the order of `itertools.combinations`, so the per-split
arrays line up (the kernel visits the splits in a different order; see
"Incremental in-sample sums" below). The reported Sharpe ratios use the same
operations as `_sharpe_from_sums` (divide by `n`, clamp negative variance to
0), the IS winner is the first maximum (`numpy.argmax`) and the OOS rank is
the same below/equal count, although the kernel compares an order key rather
than the Sharpe ratios themselves (see "Order key" below). The two paths sum
blocks in a different order (an explicit loop versus a 0/1 matrix product),
so they agree to round-off, not bit for bit. What "same results" means:

- Exact ties stay ties in both paths: identical columns, and copies rescaled
  by a power of two (2x, 0.5x leverage), whose sums differ only by an exact
  power of two. Both pick the first such column and share its OOS rank.
- Sharpe ratios within `tie_tolerance` (default `1e-9`) of each other tie in
  both paths, so last-bit near-ties are resolved the same way (see "Tie
  tolerance" below). The paths can still disagree only where a difference
  lies within a few ulps of the tolerance itself, or, with
  `tie_tolerance=0`, wherever two Sharpe ratios agree to a few ulps.
- The Python tests require identical selections, logits within `1e-12` and
  Sharpe ratios within a relative `1e-10` on uneven blocks, ties, power-of-two
  and other rescaled copies, several `(S, N)` and tolerances.

**Build.** scikit-build-core drives CMake, which builds a static core library,
the GoogleTest suite (`cmake --preset dev` or `sanitize` for ASan + UBSan) and
the nanobind module. `pip install .` therefore needs a C++20 compiler;
`-Ccmake.define.BACKTEST_AUDIT_BUILD_PYTHON=OFF` installs without the
extension, and `backend="auto"` then uses NumPy. CI runs the full suite both
ways, so the fallback cannot rot.

Alternatives considered:

- *pybind11* instead of nanobind: more widely known, but larger binaries,
  slower compile times and more call overhead; nanobind's `ndarray` covers
  everything this binding needs (typed, contiguous, CPU arrays).
- *Numba*: would avoid a compiler toolchain, but adds a heavy runtime
  dependency and JIT warm-up to a library whose other modules need only
  NumPy and SciPy, and the stage's purpose includes a tested native core.
- *Passing the raw `(T, N)` matrix*: simpler interface, but duplicates the
  validation and blocking logic in two languages for no speed gain, since
  the block sums cost `O(T N)` once.

**Vectorisation.** The first version threw the zero-variance error from inside
the per-trial loop. That branch, and `errno` handling in `std::sqrt`, kept GCC
from vectorising the loop. Filling the IS and OOS Sharpe ratios for all trials
branch-free, checking finiteness afterwards and compiling the core with
`-fno-math-errno` (nothing reads `errno`) cut the time per split by about a
quarter. The results do not change: `-fno-math-errno` does not relax IEEE
arithmetic the way `-ffast-math` would.

**Measured speed-up.** `python benchmarks/bench_cscv.py --backends numpy cpp`,
`T = 2,520`, best of three, NumPy 2.5, Python 3.13, one core of a 2.1 GHz
Xeon (cloud VM, default `x86-64` target, so SSE2 only). Times in seconds:

| S | splits | N | NumPy | C++ | NumPy / C++ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 12,870 | 10 | 0.011 | 0.003 | 4.0x |
| 20 | 184,756 | 10 | 0.167 | 0.038 | 4.4x |
| 16 | 12,870 | 100 | 0.041 | 0.017 | 2.4x |
| 20 | 184,756 | 100 | 0.527 | 0.243 | 2.2x |
| 16 | 12,870 | 1,000 | 0.480 | 0.149 | 3.2x |
| 20 | 184,756 | 1,000 | 6.27 | 1.98 | 3.2x |

The NumPy column already includes a fix found while writing the kernel: the
block sums used to be recomputed from the full matrix for every chunk of
1,024 splits and are now computed once per run (on this machine, `S = 20`
went from 0.19, 0.79 and 8.0 s to 0.14, 0.61 and 6.8 s for `N` = 10, 100 and
1,000; the previous subsection's tables come from a different VM). A 2-4x gain is what one
expects when the NumPy path is already vectorised over whole chunks: the
kernel mainly saves temporaries and the 0/1 matrix products. The remaining
cost per split is the `S/2` block additions for the IS sums and `2N` divisions
and square roots for the Sharpe ratios.

**Incremental in-sample sums.** The kernel visits the half-sets in
revolving-door order (Knuth, TAOCP 4A, Algorithm 7.2.1.3R,
`cpp/src/combinations.cpp`): each set differs from the previous one by one
block removed and one added, so the IS sums of a split are the previous
split's plus one block minus another, `O(N)` instead of `O(S N / 2)`. Two
details keep the results where they were:

- *Order.* Each split's outputs are written at the lexicographic rank of its
  half-set, which the combinatorial number system gives in `O(S)`: with the
  set reflected to `d_i = S - 1 - c_i`, lexicographic order of `c` is reverse
  colexicographic order of `d`, so
  `rank(c) = C(S, S/2) - 1 - sum_i C(S - 1 - c_i, S/2 - i)`. The per-split
  arrays therefore keep the `itertools.combinations` order. Both the
  enumeration and the ranking are tested against brute force for every
  `(n, k)` with `n <= 12`.
- *Round-off.* An update `s <- s + (a - b)` adds at most about
  `2u (|a| + |b| + |s|)` of absolute error (`u = 2^-53`), so after `r`
  updates the error in a sum is `O(r u B)`, with `B` the largest absolute
  block sum (the recursive-summation bound, Higham 2002, section 4.2). Returns
  have means close to zero, so a half's sum is a small difference of larger
  block sums and the error shows in the mean first. Measured at `S = 20`
  (184,756 splits, `N = 100`, daily-like returns), chains that are never
  restarted reach a relative error of `6e-8` in near-zero Sharpe ratios and
  `1e-12` absolute, which breaks the agreement with NumPy promised above. The
  kernel therefore rebuilds the sums from the blocks every 64 splits; the
  error then stays below `1e-15` absolute, the same order as summing from
  scratch, and the rebuilds cost `S / 128` of a block pass per split. A
  GoogleTest case checks every split at `S = 20` against sums added up from
  scratch with a `1e-14` tolerance and fails without the rebuild.

Measured with `bench_cscv.py --backends cpp`, `T = 2,520`, best of three, two
runs each, one core of a 2.3 GHz Xeon (cloud VM, SSE2 only). Microseconds per
split, before and after:

| S | N | lexicographic, rebuilt sums | revolving door | speed-up |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 10 | 0.19 | 0.17 | 1.1x |
| 20 | 10 | 0.19 | 0.17 | 1.1x |
| 16 | 100 | 1.10 | 0.92 | 1.2x |
| 20 | 100 | 1.10 | 1.03 | 1.07x |
| 16 | 1,000 | 10.1 | 8.3 | 1.2x |
| 20 | 1,000 | 10.1 | 7.5 | 1.3x |

Less than the `S / 2 = 10` vector additions saved suggested: those additions
were cheap, vectorised and in L1 cache, while the rest of a split is
unchanged. Timing variants of the kernel with the square root removed, and
then the division as well, puts the square roots at about a quarter of the
remaining time at `N = 1,000` and the divisions at a further tenth; the rest
is the six other `O(N)` passes (IS update, two Sharpe-ratio fills, finiteness
check, argmax, rank count). Against NumPy the kernel is now 3.3-5.3 times
faster on this machine.

**Order key.** Only two Sharpe ratios per split are reported: the IS
winner's IS and OOS values. Selection and ranking need only comparisons, and
for trials with the same count `n` (all trials in one half of a split) the
key

    k = m |m| / v',   m = s1 / n,   v' = s2 - n m^2 = (n - 1) var

equals `sign(SR) SR^2 / (n - 1)`, a strictly increasing function of the Sharpe
ratio `SR = m / sqrt(var)`. Selecting and ranking on `k` therefore gives the
same order without a square root (`cpp/include/backtest_audit/sharpe_sums.hpp`);
the two reported values are computed with `sharpe_from_sums` afterwards.
Details:

- `v'` is the same expression as in `sharpe_from_sums` before the division
  by `n - 1`, with the same clamp at 0, so `k` is non-finite exactly when the
  Sharpe ratio is, and constant columns are rejected as before. The exceptions
  are extremes no return series reaches: `m^2 / v'` overflowing (`|SR|` above
  about `1e154`) or `v' / (n - 1)` underflowing to zero.
- `k` and `SR` are rounded differently, so two Sharpe ratios a few ulps apart
  can order differently under `k`. A GoogleTest case draws 20,000 pairs of
  return series and requires the same order wherever the Sharpe ratios differ
  by more than 8 ulps; identical inputs and power-of-two copies give identical
  keys.
- One division per trial remains. Comparing `m_a |m_a| v'_b` with
  `m_b |m_b| v'_a` would remove it from the rank count, but not from the
  argmax without making that loop sequential, and products of four small
  numbers underflow much earlier than `k` does.

Measured with `bench_cscv.py --backends cpp`, `T = 2,520`, best of three, two
runs each, same 2.3 GHz Xeon (SSE2 only). Microseconds per split:

| N | Sharpe ratios | order key | speed-up |
| ---: | ---: | ---: | ---: |
| 10 | 0.14 | 0.12 | 1.15x |
| 100 | 0.88 | 0.60 | 1.45x |
| 1,000 | 7.5 | 4.6 | 1.6x |

The same for `S = 16` and `20`, since the cost per split does not depend on
`S`. Against NumPy (`--backends numpy cpp`, one run) the kernel is now 4.2-7.9
times faster, the larger gains at `N = 1,000`.

**Rescaled copies.** A trial matrix often contains the same signal at several
position sizes. A copy scaled by `c > 0` has exactly the same Sharpe ratio, so
the two are a true tie, but unless `c` is a power of two the computed values
differ in the last bits, and which copy leads - in the IS argmax and in the
OOS count - is decided by round-off. With `T = 1,000`, `N = 6`, `S = 12` (924
splits) and trial 1 set to `c` times trial 0:

| c | selections that differ | PBO, C++ | PBO, NumPy |
| ---: | ---: | ---: | ---: |
| 2 | 0 | 0.214 | 0.214 |
| 1.5 | 121 | 0.696 | 0.655 |
| 0.7 | 69 | 0.517 | 0.508 |

The NumPy figures are unchanged from before the order key (the C++ kernel
comparing Sharpe ratios gave 0.701 and 0.513), so the order key did not cause
this: the paths already summed in different orders. More importantly, each
path's PBO on its own depended on round-off: the twin of the IS winner should
share its OOS rank (`+0.5`) but landed just below (`+0`) or above (`+1`) it,
which moves logits across zero when `N` is small. (The table above was
measured with exact comparisons, before the tie tolerance.)

**Tie tolerance.** Both paths now treat performance values within
`tie_tolerance` of each other as equal: the IS winner is the first trial whose
value is within the tolerance of the maximum, and OOS values within the
tolerance of the winner's share its rank. Ties are anchored at the maximum
(IS) and at the winner's value (OOS), so the rule is well defined even
though "within `tol`" is not transitive: a cluster of trials spread over more
than `tol` ties only where it is within `tol` of the anchor. `tie_tolerance=0`
gives the exact comparisons of earlier versions.

The tolerance is absolute, in Sharpe-ratio units, and has to sit between two
scales:

- *Above round-off.* With `x` the returns of one half, `n` its length and
  `SR` the per-period Sharpe ratio, a sum of `k` terms is off by at most
  `gamma_k sum |x|` with `gamma_k ~ k u` (Higham 2002, section 4.2). Since
  `E|x| <= sqrt(E x^2) = sigma sqrt(1 + SR^2)`, the mean contributes an error
  of at most about `k u sqrt(1 + SR^2)` to the Sharpe ratio, and the variance
  `s2 - n m^2` a relative error of about `k u (1 + SR^2)`, i.e. a further
  `|SR| k u (1 + SR^2) / 2`. For `k <= T = 10^5` and `|SR| <= 1` per period
  (16 annualised on daily data) that is below `1e-10`. Measured gaps between
  rescaled copies are far smaller, because rounding errors partly cancel and
  NumPy sums pairwise: about `1e-16` on daily-like returns for `T` from
  1,000 to 100,000, and `1.4e-12` at a per-period Sharpe ratio of 10. The
  kernel's incremental sums stay within the same order (see "Incremental
  in-sample sums").
- *Below sampling error.* The standard error of a per-period Sharpe ratio is
  about `sqrt((1 + SR^2 / 2) / T) >= 1 / sqrt(T)` (Lo 2002), at least `1e-3`
  for `T <= 10^6`. Two trials whose Sharpe ratios differ by less than `1e-9`
  are indistinguishable by six orders of magnitude, so tying them changes
  no conclusion; it moves the winner's OOS rank by at most half a position
  per merged trial.

`1e-9` therefore leaves margin of an order of magnitude or more on both
sides of any realistic input. With `T = 1,000`, `N = 6`, `S = 12`, returns
`N(0.0002, 0.01^2)` and trial 1 set to `c` times trial 0:

| c | tolerance | selections that differ | PBO, C++ | PBO, NumPy |
| ---: | ---: | ---: | ---: | ---: |
| 1 (identical) | either | 0 | 0.773 | 0.773 |
| 2 | either | 0 | 0.773 | 0.773 |
| 1.5 | 0 | 7 | 0.718 | 0.714 |
| 1.5 | `1e-9` | 0 | 0.773 | 0.773 |
| 0.7 | 0 | 9 | 0.756 | 0.735 |
| 0.7 | `1e-9` | 0 | 0.773 | 0.773 |

With the tolerance, a rescaled copy behaves exactly like an identical copy
in both backends, which is what its Sharpe ratio says it is. The bundled
example's PBO (0.83) does not change.

*In the kernel.* Trials are compared on the order key, so the tolerance is
turned into key bounds once per half: with `SR*` the anchor's Sharpe ratio
(one square root), `lo = key(SR* - tol)` and `hi = key(SR* + tol)`, and since
the key is increasing in the Sharpe ratio, `lo <= key <= hi` is the same test
up to a few ulps of rounding in the conversions. The rank count becomes
`#(key < lo)` and `#(key <= hi)`, still branch-free; the winner is found
with the first-maximum pass followed by a scan for the first trial at or
above `lo`, which stops at the maximum. With a tolerance of 0 the bounds are
the key itself, so exact comparisons are not disturbed by the conversions.
Measured with `bench_cscv.py`, `T = 2,520`, best of three, two runs each,
2-core Xeon (cloud VM): at `S = 20` the kernel takes 0.11-0.12, 0.57-0.60
and 4.6-4.7 microseconds per split for `N` = 10, 100 and 1,000, against 0.11,
0.53 and 4.4 with `--tie-tolerance 0`, i.e. 5-10% more (up to 11% at
`S = 16`), mostly the scan, which does not vectorise. The NumPy path's cost rises by a similar or somewhat larger
share; its timings vary more between runs.

*For custom metrics* the tolerance is in the metric's units. `1e-9` suits
return- or ratio-like metrics; a metric on a very different scale needs its
own value, or `0`.

Alternatives considered:

- *A relative tolerance.* Round-off in a Sharpe ratio is absolute near
  zero (it comes from the mean, see above), so a relative test either misses
  near-zero ties or has to be loose for every other value.
- *Dropping proportional columns before CSCV.* Exact for this case, but costs
  `O(N^2 T)` to detect, needs its own tolerance to decide proportionality,
  and silently changes `N`, which enters the OOS rank.
- *Rounding Sharpe ratios to a grid.* Ties would depend on where the grid
  lines fall: two values `1e-15` apart on either side of one never tie.

**Constant halves.** A configuration that does not trade on some blocks has
exactly zero returns there, and one that earns a fixed rate (a cash leg, a
capped carry) is constant at a non-zero value. In a split where such blocks
make up one half, the half's variance is zero, but neither backend computes it
exactly. Its variance is `s2 - n * mean^2`, a difference of two sums that
round-off leaves at a tiny value of either sign, and the kernel's IS sums come
from block swaps, `s + (a - b)`, which need not cancel even for zeros. A
negative value is clamped and rejected; a positive one gives a finite Sharpe
ratio made of round-off. With `T = 120`, `N = 4`, `S = 12` and one column fixed
at 0.1 on blocks 3-8, NumPy returned Sharpe ratios near `7e7` for 16 of 20
seeds and the kernel for 11. Zeros failed the same way in the kernel, for 3
of 20 seeds, until the per-split counters described below.

The fix decides it from the blocks, not from the sums. A half is constant
exactly when all of its `S / 2` blocks are constant at the same value, and a
trial with `S / 2` blocks constant at one value always has a split with `S / 2`
of them on one side. So it is enough to know, per trial, the size of the
largest group of blocks constant at one value: if it reaches `S / 2`, some
split is undefined and CSCV raises, as it does for any zero-variance split;
otherwise no split can be constant. The block statistics carry each block's
minimum and maximum (`O(T N)` once); a block with `min == max` is constant at
that value, compared exactly, `0.0` and `-0.0` alike. The check is
`O(S^2 N)` before the split loop, so the loop itself pays nothing.

Without minima and maxima (the C++ API leaves them optional) the kernel falls
back to all-zero blocks, those whose sum of squares is exactly zero (squares
are non-negative; underflow below `1e-162` is ignored).

Alternatives considered:

- *Per-split counters.* The first fix for flat blocks counted, next to the IS
  sums, the active (non-flat) blocks of each half, updated by the same swaps
  and exact, and the first version of this one generalised the counts to any
  constant value. Correct, but redundant given the argument above, and it cost
  12-14% at `S = 20` whenever a single block was flat (0.149 s to 0.169 s at
  `N = 100`, 1.23 s to 1.40 s at `N = 1,000`, 2.1 GHz Xeon), a block that can
  never fill a half. The check before the loop runs those inputs at the
  plain-input time.
- *A relative threshold on the variance* (`v < eps * mean^2`). Catches constant
  halves but also rejects real halves with a high per-period Sharpe ratio, and
  the threshold would need tuning against `T` and the magnitude of returns.
- *Rejecting constant blocks.* Simpler, but a strategy that is flat for one
  block out of 16 is common (a filter that kept it out of the market) and has a
  perfectly defined Sharpe ratio in every split.

Values equal only up to round-off (a fixed rate computed in two ways that
differ in the last bit) are not constant to this check: such a half has a tiny
but real variance and a very large Sharpe ratio, which CSCV ranks like any
other.

**Threads.** `cscv_sharpe(..., n_threads)` splits the `C(S, S/2)` splits
into contiguous ranges of the revolving-door order, one per thread; Python
exposes it as `n_jobs` (default 1, `-1` for every CPU in the process's
affinity mask).

- *Starting mid-sequence.* The order is recursive: `R(n, k)` is `R(n - 1, k)`
  followed by `R(n - 1, k - 1)` reversed with `n - 1` added to each set
  (Knuth, TAOCP 4A, 7.2.1.3). So the set at position `r` of `R(n, k)` has
  largest element `c`, the largest value with `C(c, k) <= r`, and the rest of
  the set is at position `C(c, k - 1) - 1 - (r - C(c, k))` of `R(c, k - 1)`.
  Applying this `k` times gives the set in `O(n k)`
  (`RevolvingDoor(n, k, position)`); the enumeration's state is the set
  alone, so stepping on from there follows the same order. Tested against
  stepping through every order up to `n = 12` and at the last set of
  `C(66, 33)`.
- *Bit-identical results.* Each range starts at a multiple of the 64-split
  rebuild interval. A range rebuilds its sums from the blocks at its start,
  exactly where a single pass would, so every split is computed with the same
  operations whatever the number of threads. The GoogleTest suite and the
  Python tests compare outputs with `==`, not a tolerance, for thread counts
  from 2 to more than there are ranges.
- *Disjoint writes.* Each split's outputs go to its lexicographic rank, a
  bijection, so threads write disjoint elements of the caller's arrays and
  need no synchronisation beyond the final join. A ThreadSanitizer preset
  (`cmake --preset tsan`) runs the suite in CI.
- *Errors.* A worker that hits a zero-variance split stores the exception;
  after all threads join, the first range's error is rethrown, the one a
  single pass would have reached first.
- *Default of one thread.* Audits are often run many at a time (one per
  strategy family, in a process pool); a library that takes every core by
  default oversubscribes such a pool. The CLI exposes the same option as
  `--jobs`.

Measured with `bench_cscv.py --backends cpp --jobs 1` and `--jobs 2`,
`T = 2,520`, best of three to five, two runs each, on a 2-vCPU 2.3 GHz Xeon
(cloud VM; more threads were not measured). Microseconds per split,
including the Python-side block sums and the regression fit:

| S | N | 1 thread | 2 threads | speed-up |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 10 | 0.15 | 0.11 | 1.4x |
| 20 | 10 | 0.12 | 0.08-0.14 | 0.9-1.5x |
| 16 | 100 | 0.64 | 0.38 | 1.7x |
| 20 | 100 | 0.63-0.71 | 0.36-0.40 | 1.6-1.9x |
| 16 | 1,000 | 5.2 | 2.9 | 1.8x |
| 20 | 1,000 | 4.7-4.8 | 2.5 | 1.9x |

At `N = 10` a whole run takes 2-25 ms, so thread start-up and the serial
Python part take a visible share and the timings are noisy; from `N = 100`
the split loop dominates and two threads give 1.6-1.9x.

Alternatives considered:

- *Splitting by the recursion* (one sub-sequence `R(n - 1, ...)` per thread):
  needs no unranking, but gives at most a few unequal pieces; unranking
  gives any number of equal ranges for `O(n k)` per thread.
- *Stepping each thread to its start* with `next()`: no new code, but costs
  up to `C(S, S/2)` steps in the last thread.
- *OpenMP*: shorter to write, but adds a runtime dependency and compiler
  flags to the wheel build, and the loop needs nothing beyond a fork-join of
  equal ranges, which `std::jthread` covers.

### Wheels

Installing from source needs a C++20 compiler and CMake, so CI builds wheels
with cibuildwheel (configured in `pyproject.toml`, run by
`.github/workflows/wheels.yml` when the build inputs change, on version tags and
on demand). Every wheel is installed into a clean environment and tested from
outside the source tree with `pytest --require-kernel`: the compiled-backend
tests skip when the extension is missing, so without the flag a wheel that
silently fell back to NumPy would pass.

Covered: CPython 3.10-3.13 on Linux x86_64 and aarch64 (manylinux_2_28),
macOS arm64 and Windows x86_64. Left out, with the reason:

- *32-bit Windows*: PyArrow, used by the reader tests, publishes no wheels for
  it, and 32-bit Python is rare for numerical work.
- *musllinux*: the test dependencies would be built from source in every job.
- *macOS x86_64*: GitHub's Intel macOS runners are being retired; Intel Macs
  can build from the sdist, which CI installs and tests as well.

The extension is not built against the stable ABI (`abi3`). nanobind supports
it only from Python 3.12, so it would save wheels for 3.12+ only, and the
per-version wheels are cheap to build.

## 4. Multiple-testing haircuts (`haircut.py`)

Harvey & Liu (2015): turn each Sharpe ratio into a t-statistic
`t = SR * sqrt(T)`, compute its p-value, adjust the p-value for the number of
tests, and invert the adjusted p-value back into a Sharpe ratio.

Choices:

- **BHY is the default** because it controls the false discovery rate under
  arbitrary dependence between tests, and strategy variants are almost always
  positively correlated. Bonferroni, Sidak and Holm are available when a
  family-wise guarantee is wanted; BH when tests are close to independent.
- **Missing tests count as p = 1.** Researchers often only have the results of
  the best few strategies but know how many were tried. Padding with p-values
  of 1 keeps the Bonferroni/Sidak multiplier at the full `M` and can only make
  the step-wise methods stricter, never more lenient.
- **Two-sided by default**, as in the paper. One-sided p-values are offered for
  users who only ever trade the long side of a signal.
- **The haircut never increases a Sharpe ratio.** Adjusted p-values are never
  below raw ones, so this holds mathematically; the code also clips float
  round-off so the property is exact.

**Other standard errors.** `t = SR * sqrt(T)` is `SR / se` with `se = 1/sqrt(T)`,
the standard error of a zero Sharpe ratio under i.i.d. normal returns.
`standard_errors=` replaces it, per strategy, both in the t-statistic and when
the adjusted p-value is mapped back (`HSR = t_adj * se`), so the haircut Sharpe
ratio stays on the scale of the strategy's own uncertainty. Harvey & Liu
correct for autocorrelation by deflating the annualised Sharpe ratio with
Lo's (2002) factor; passing a HAC standard error does the same job and also
covers dependence in squared returns. `audit_overfitting(standard_error="hac")`
passes each configuration's HAC error, evaluated at its estimated Sharpe ratio
rather than at zero. For i.i.d. returns the two differ by the factor
`sqrt(1 - g3 SR + (g4 - 1)/4 SR^2)` of section 2: 0.25% for normal returns
at a per-period Sharpe ratio of 0.1, 5% with skew -1 and kurtosis 6.

Limitations: with the default error the test ignores autocorrelation and
non-normality.

### Correlated tests: max-T

Bonferroni, Sidak and Holm treat the `N` configurations as unrelated tests.
Variants of one signal are not: 100 look-backs of one idea get a Bonferroni
multiplier of 100, while their expected maximum is that of far fewer
independent trials (section 2, "Correlated trials"). `method="maxt"` uses the correlation instead.

Under the null the t-statistics are approximately `N(0, C)`, with `C` the
correlation matrix of the configurations' returns (the argument of section 2:
at `SR = 0` the influence function of each Sharpe ratio is `r_t / sigma`). The
single-step max-T adjustment (Westfall & Young 1993, section 2.6) is

```
p~_i = P(max_j |Z_j| >= |t_i|),   Z ~ N(0, C)
```

Rejecting when `p~_i < alpha` controls the family-wise error rate in the strong
sense: whatever the false nulls, the true nulls' statistics are `N(0, C_sub)`
and their maximum is no larger than the maximum over all `N`. Exact bounds,
used to clip the estimate:

```
p_i  <=  p~_i  <=  1 - (1 - p_i)^N  <=  N p_i
```

The middle one is Sidak's (1967) inequality, which holds for two-sided tests
under *any* correlation of a centred normal vector, so the max-T adjustment is
never stricter than Sidak. For one-sided tests it needs non-negative
correlations (Slepian), so the one-sided estimate is capped at Bonferroni.

**Estimating the tail.** Plain Monte Carlo, `p~ ~ #{draws with max >= c} / D`,
has relative error `sqrt((1 - p~) / (p~ D))`: 7% at `p~ = 0.02` with
`D = 10,000`, exactly where the grade at `alpha = 0.05` is decided. Below 0.25
the estimate is replaced by importance sampling from the mixture

```
q(z) = (1/N) sum_i phi_C(z) 1{|z_i| >= c} / p,   p = P(|Z_1| >= c)
```

whose likelihood ratio is `phi_C(z) / q(z) = N p / K(z)` with
`K(z) = #{j : |z_j| >= c}`. Every draw from `q` has `K >= 1` and
`{K >= 1} = {max_j |z_j| >= c}`, so

```
P(max_j |Z_j| >= c) = E_q[ N p / K(Z) ]
```

and each term lies in `[p, N p]`: the estimator is unbiased, and its relative
error is bounded however small the tail. A draw from `q` picks `i` uniformly,
draws `Z_i` from the normal tail beyond `c` (with a random sign), and the rest
from the conditional law given `Z_i` by Gaussian conditioning,
`Z = W + C_{:,i} (Z_i - W_i)` with an independent `W ~ N(0, C)`. One matrix of
`W` draws is shared by all thresholds, so each extra threshold costs
`O(D N)`; generating `W` costs `O(D N^2)`.

Relative standard error with `D = 10,000`, 50 tests (measured, one run per
cell):

| correlation | `p~` | plain MC | importance sampling |
|---|---:|---:|---:|
| independent | 0.46 | 1.1% | 0.4% |
| independent | 0.023 | 6.5% | 0.08% |
| 0.5 | 0.24 | 1.8% | 0.9% |
| 0.5 | 0.016 | 7.8% | 0.5% |
| 0.9 | 0.42 | 1.2% | 2.0% |
| 0.9 | 0.18 | 2.1% | 1.9% |
| 0.9 | 0.017 | 7.6% | 1.7% |

With strong correlation `K` varies between 1 and `N` and the sampler loses its
edge at large `p~`; the 0.25 switch is where the two errors cross for 0.9 and
is well inside the region where importance sampling wins for weaker
correlation. The tests compare both against the one-factor closed form

```
P(max_j |Z_j| >= c) = 1 - int phi(x) [Phi((c - sqrt(rho) x) / sqrt(1 - rho))
                                      - Phi((-c - sqrt(rho) x) / sqrt(1 - rho))]^N dx
```

to 3% for `c` up to 5.5 (`p~` down to about `10^-6`), and check that the
identity matrix gives Sidak and copies give the raw p-value. Cost: 0.08 s for
`N = 100` and 3.1 s for `N = 1,000` with every statistic adjusted, on one 2.3 GHz
core.

**Measured.** `benchmarks/maxt_fwer.py --paths 1000`: 100 configurations of
1,000 daily normal returns in independent groups (correlation `rho` within a
group, copies scaled to different volatilities). Null rows: share of paths on
which any configuration has an adjusted p-value below 0.05 (the family-wise
error rate). Power rows: every configuration of group 0 (or one configuration)
has an annual Sharpe ratio of 1.5; share of paths on which the best one is
rejected.

| family | Bonferroni | Holm | BHY | max-T |
|---|---:|---:|---:|---:|
| 100 independent | 5.3% | 5.3% | 1.1% | 5.4% |
| 1 group, rho = 0.5 | 3.8% | 3.8% | 1.0% | 5.4% |
| 1 group, rho = 0.9 | 1.0% | 1.0% | 0.7% | 5.2% |
| 5 groups of 20, rho = 0.9 | 1.0% | 1.0% | 0.3% | 4.6% |
| 4 groups of 25 copies | 0.0% | 0.0% | 1.0% | 5.5% |
| 1 of 100 independent, SR 1.5 | 33.0% | 33.0% | 19.3% | 33.1% |
| 5 groups of 20, rho = 0.9, SR 1.5 | 56.7% | 56.7% | 45.4% | 73.1% |
| 1 group, rho = 0.9, SR 1.5 | 63.5% | 63.5% | 60.4% | 88.4% |

The Monte Carlo error of each null cell is about 0.7 points. Max-T holds the
nominal 5% on every family, where Bonferroni and Holm fall to 0-1% once the
configurations are correlated; with independent configurations it is
Bonferroni. The extra power comes from that slack: 16-25 points on the
correlated families. The cells slightly above 5% are within two Monte Carlo
errors, and drawing the statistics directly from `N(0, C)` (3,000 paths each,
20 independent tests and 4 groups of 5 copies) gave 5.0% and 5.4% with an
error of 0.4 points. The t-statistic of 1,000 normal returns has Student
tails, a few percent heavier than normal at `|t| = 3.5`. BHY controls a
different error rate (false discoveries) and is shown for reference.

Alternatives considered:

- *Effective number of tests* (Nyholt 2004; Li & Ji 2005): plug an
  eigenvalue-based count into Bonferroni or Sidak. Cheap, but a heuristic with
  no error guarantee, and section 2 already showed how a reduced count can
  undercover; max-T targets the family-wise error directly.
- *Numerical integration* of the rectangle probability
  `P(max |Z_j| < c)` (Genz's algorithm, `scipy.stats.multivariate_normal.cdf`
  with `lower_limit`): its error is absolute, about `1e-5` by default, which is
  useless for tail probabilities of that size, and its cost grows quickly with
  `N`.
- *Bootstrap max-T* (Romano & Wolf 2005): resample the return matrix instead
  of assuming normality, which also covers serial dependence and fat tails.
  Each draw then recomputes `N` Sharpe ratios from resampled rows, and the
  tail beyond `1 / D` is not reachable without a tail model. Offered as a
  separate method rather than a replacement; see "Bootstrap max-T" below.

Limitations: the normal approximation of the null statistics (section 2). `C`
is the correlation of per-bar returns by default; under serial dependence or
lead-lag the Sharpe ratios' correlation is that of the long-run covariance,
which `trial_correlation="long_run"` uses (section 2, "Long-run correlation";
`standard_error="hac"` changes the statistics, not `C`). The bootstrap max-T
below resamples the returns instead. Every configuration's returns are needed, so `n_tests`
larger than `N` is rejected. The single-step adjustment is less powerful than
the step-down version below for the second-best and later configurations.

### Step-down max-T

The single-step adjustment compares every configuration with the maximum over
all `N`, including configurations that are clearly real. Once those are
rejected they cannot be false discoveries, so the others only need to be
compared with each other. `method="maxt_stepdown"` (Westfall & Young 1993,
algorithm 2.8) ranks the tests by decreasing `|t|`, with `s_1, ..., s_N` the
indices in that order and `S_r = {s_r, ..., s_N}`, and sets

```
p~_(r) = max_{k <= r}  P(max_{j in S_k} |Z_j| >= |t_{s_k}|),   Z ~ N(0, C)
```

The first rank gets the single-step value. The running maximum makes the
adjusted p-values non-decreasing in rank, so "reject while `p~ < alpha`" stops
at the first test it keeps, as a step-down procedure must; tied statistics get
the same value.

**Why the family-wise error is still controlled.** Let `I_0` be the true nulls
and `s_k` the highest-ranked of them. Every test ranked above `s_k` is a false
null, so `S_k` contains `I_0`, and `|t_{s_k}| = max_{j in I_0} |t_j|`. A false
rejection needs `s_k` rejected, i.e. `|t_{s_k}|` at least the `1 - alpha`
quantile of `max_{S_k} |Z_j|`, which is at least that of `max_{I_0} |Z_j|`
because `S_k` is the larger set. The true nulls' statistics are `N(0, C_{I_0})`
whatever the false nulls are doing (Westfall & Young's subset pivotality, which
the normal model has by construction), so that event has probability at most
`alpha`. The argument is Romano & Wolf's (2005) general step-down theorem in
this model.

Exact bounds, used to clip each rank before the running maximum:

```
p_(r)  <=  P(max_{S_r} |Z_j| >= |t_(r)|)  <=  1 - (1 - p_(r))^(N - r + 1)
```

so the result lies between the raw p-value and Holm's step-down Sidak, which it
equals for independent tests; exact copies keep their raw p-values (one-sided:
Bonferroni over `S_r`, so at most Holm).

**Estimation.** One `(D, N)` matrix of null draws serves every rank: with the
columns in rank order, a reversed cumulative maximum gives
`max_{j in S_r} |Z_j|` for all `r` at once (`O(D N)` after the draws). Below
0.25 the importance sampler of the previous section runs on `S_r` alone: `i` is
drawn uniformly from `S_r` and the count `K` runs over `S_r`, so each term lies
in `[p, |S_r| p]`. A rank whose upper bound does not exceed the running maximum
cannot change the result and is skipped. Every tail rank still costs one
`O(D |S_r|)` pass, against one per distinct threshold for single-step; on the
same inputs the step-down adjustment took 1.2-1.3x as long (`N = 100`,
equicorrelated returns with correlation 0.5: 0.24 s vs 0.28 s; `N = 1,000`:
1.8 s vs 2.2 s with `t ~ N(0, 1)` and 23.6 s vs 30.4 s with `t ~ N(0, 2^2)`,
where many more statistics fall in the tail; one 2.3 GHz core).

In theory the step-down value never exceeds the single-step one. The two
estimates use different importance draws, so on one input a runner-up's
step-down estimate can exceed its single-step estimate by the Monte Carlo
error (0.2% for one runner-up of a correlated 100-test example). Taking the smaller of the two would remove
that, but the minimum of two noisy estimates is biased low, i.e.
anti-conservative, so it is not done.

**When it matters.** The best configuration gets the same adjusted p-value
either way, so the audit's haircut changes only when `selected` is a
runner-up. Researchers who report several surviving configurations, or pick
one for reasons other than its Sharpe ratio, get the extra power.

**Measured.** `benchmarks/maxt_stepdown.py --paths 500`: 100 configurations of
1,000 daily normal returns in independent groups; every configuration of the
listed groups has the stated annual Sharpe ratio, the others none. FWER: share
of paths on which any configuration without an edge is rejected at 5%. Power:
average share of the configurations with an edge that are rejected, and of the
weakest group alone.

| family | method | FWER | power | power, weakest group |
|---|---|---:|---:|---:|
| 10 of 100 independent, SR 1.5 | Holm | 5.0% | 31.5% | 31.5% |
| | max-T | 5.2% | 31.5% | 31.5% |
| | step-down max-T | 5.2% | 31.6% | 31.6% |
| 5 groups of 20, rho = 0.9, SR 2.0 / 1.0 | Holm | 1.0% | 39.3% | 6.8% |
| | max-T | 3.6% | 48.0% | 12.9% |
| | step-down max-T | 4.6% | 49.1% | 14.5% |
| 2 groups of 50, rho = 0.9, SR 2.0 / 1.2 | Holm | - | 48.3% | 22.0% |
| | max-T | - | 58.4% | 30.5% |
| | step-down max-T | - | 65.2% | 41.3% |
| 10 groups of 10, rho = 0.5, SR 2.0 / 1.5 / 1.0 | Holm | 2.0% | 36.9% | 5.9% |
| | max-T | 2.0% | 37.1% | 6.0% |
| | step-down max-T | 2.6% | 38.1% | 6.6% |

The Monte Carlo error is about 1 point for the FWER cells and 1-2 points for
the power cells. The gain follows the share of the family's *effective* tests
that are rejected first: with 2 correlated groups, rejecting the strong one
halves the competition for the weak one (11 points on the weakest group); with
5 groups it removes a fifth (1.6 points); with independent configurations and
a small edge few configurations are rejected early, and both max-T versions
behave like Holm.
The FWER stays below 5% throughout; step-down spends part of the slack that
single-step leaves when some configurations are real.

Alternatives considered:

- *Closed testing* over all subsets (Marcus, Peritz & Gabriel 1976) is the
  most powerful family-wise procedure but needs `2^N - 1` intersection tests;
  with max-T statistics and subset pivotality it reduces to exactly this
  step-down shortcut.
- *Step-up procedures* (Hochberg 1988) are more powerful than Holm but rely on
  the Simes inequality, proven for positively dependent (MTP2) statistics
  (Sarkar 1998); absolute values of correlated normals with mixed-sign
  correlations are not covered, and the strategies' correlations can be
  negative (long/short variants).
- *Bootstrap step-down* (Romano & Wolf 2005): same algorithm with resampled
  statistics; see "Bootstrap max-T" below.

### Bootstrap max-T (`haircut_bootstrap.py`)

The Gaussian max-T rests on two approximations: the t-statistics are normal,
and their correlation is that of the per-bar returns. Strategy returns break
both in common ways. Overlapping holding periods make the i.i.d. standard error
too small and correlate the Sharpe ratios through the long-run covariance;
volatility clustering and fat tails thicken the tails of the t-statistic.
`bootstrap_maxt_adjusted_pvalues` takes the joint null distribution from the
data instead (Romano & Wolf 2005).

**Statistics.** The observed statistic is `t_j = SR_j / se_j` with the HAC
standard error of section 2. Each resample draws `ceil(T / b)` circular blocks
of `b` consecutive *rows*: all columns share the block starts, so the
cross-sectional dependence within a block is kept along with the serial
dependence. For every column

```
t*_j = (SR*_j - SR_j) / se*_j
```

with `se*_j` the block-sum standard error of the resample (Gotze & Kunsch 1996),
the same pair of errors as the studentized interval of section 2. Centring at
the observed `SR_j` gives every column the null distribution at once, whether
or not its own null is true; nothing has to be estimated about which
configurations are real. Studentizing makes the statistic asymptotically
pivotal, so the maximum compares columns with different volatilities and
dependence on one scale; without it, the noisiest Sharpe ratios dominate the
maximum.

**Adjusted p-values.** With `a = |t|` (or `t` one-sided) and `B` resamples,

```
single-step:  p~_i = (1 + #{b : max_j a*_bj >= a_i}) / (1 + B)
step-down:    p~_(r) = max_{k <= r} (1 + #{b : max_{j in S_k} a*_bj >= a_(k)}) / (1 + B)
```

with `S_k` as in the step-down section above; one `(B, N)` matrix and a
reversed cumulative maximum serve every rank (Romano & Wolf 2016). Counting the
observed sample as one of the draws makes the p-value valid for any `B`
(Davison & Hinkley 1997, chapter 4) and never 0. The price is resolution:
nothing below `1 / (B + 1)`, and the Monte Carlo error of `p~` is
`sqrt(p~ (1 - p~) / B)`, 0.5 points at `p~ = 0.05` with the default
`B = 2,000`. That is enough to grade at 5%; importance sampling, which the
Gaussian version uses for small tails, needs a density and has no counterpart
here.

**Mapping back to a Sharpe ratio.** `bootstrap_haircut_sharpe_ratios` reports
the single-test *bootstrap* p-value `(1 + #{b : a*_bi >= a_i}) / (1 + B)` as the
raw p-value, from the same draws. Since `max_j a*_bj >= a*_bi` in every draw,
the adjusted p-value is never below it. The haircut Sharpe ratio is
`sign(SR_i) c_i se_i`, with `c_i` the largest threshold whose single-test
bootstrap p-value is at least the adjusted one (the `hits_i`-th largest
`a*_bi`), capped at `a_i`. Mapping through the normal quantile instead, as the
Gaussian methods do, would mix two null models: with fat tails the normal
threshold for a bootstrap p-value can exceed `|t_i|`, and the cap would hide
the inconsistency rather than resolve it.

**Block length.** Rows are resampled jointly, so all columns need one length.
The default is the median over columns of the Politis-White length
(`kind="circular"`) of each Sharpe ratio's influence series, the choice the
studentized interval makes for one series. The maximum would let a single
persistent column force long blocks on every column, and long blocks leave few
of them for the block-sum error (see the lead-lag result below); the mean is
pulled by outliers. The length is capped at `T // 2`: with one block every
resample is a rotation of the data, its Sharpe ratio is the observed one and
the block-sum error is exactly 0.

**Cost.** Every resample statistic is a function of the sums of `x` and `x^2`
over the chosen blocks, including the block sums of the influence series
`z_t = v^(-3/2) (m2 (x_t - m1) - m1/2 (x_t^2 - m2))`, which is linear in `x_t`
and `x_t^2` once the resample's moments are known. The sums of all `T`
possible blocks are computed once from cumulative sums of the centred columns
(centred so that the variance is not a difference of large numbers), and a
resample then costs `O((T / b) N)` instead of `O(T N)`. A test checks the result
against the direct computation from resampled rows to `1e-9`. `B = 2,000`, one
core:

| `T` | `N` | `b` | resampled rows | block sums |
|---:|---:|---:|---:|---:|
| 1,000 | 20 | 1 | 0.72 s | 0.54 s |
| 1,000 | 20 | 10 | 0.64 s | 0.05 s |
| 2,000 | 100 | 1 | 5.6 s | 4.1 s |
| 2,000 | 100 | 10 | 4.9 s | 0.44 s |
| 2,520 | 500 | 5 | 24.3 s | 6.5 s |

At `b = 1` the gather of `(B, T, N)` block sums remains and the gain is small.
The Gaussian max-T costs `O(D N^2)` for the draws, so it is the cheaper of the
two for long series and moderate `N`.

**Measured.** `benchmarks/bootstrap_maxt_fwer.py --paths 1000`: 20
configurations of 1,000 bars with correlation 0.5 (lead-lag: 50), every true
Sharpe ratio zero; share of paths on which any configuration has an adjusted
p-value below 0.05. "max-T" uses the default `t = SR sqrt(T)`, "max-T, HAC t"
the HAC-studentized statistics with the per-bar correlation. Bootstrap with
`B = 499` and the data-driven block length.

| family | Holm | max-T | max-T, HAC t | bootstrap max-T |
|---|---:|---:|---:|---:|
| normal | 4.4% | 6.8% | 6.4% | 6.7% |
| overlapping 5-bar returns | 87.7% | 91.7% | 8.9% | 6.4% |
| GARCH(1, 1), t(5) innovations | 3.4% | 4.5% | 5.5% | 4.5% |
| lead-lag, 10 signals x 5 delays | 1.0% | 1.0% | 1.2% | 1.3% |

The Monte Carlo error of each cell is about 0.7 points, and all methods see
the same paths, so their errors move together: on this seed the normal family
came out high for every method at once. Two more seeds (`--seed 12`, `13`)
gave 3.9% / 4.5% / 4.5% / 4.8% and 3.9% / 5.2% / 5.3% / 5.0% in the order of
the table.

- *Overlapping returns.* With the i.i.d. error every method rejects on almost
  every path: the standard error is too small by a factor of about
  `sqrt(5)`. HAC statistics fix most of it; the bootstrap also gets the
  correlation of the Sharpe ratios right (that of the long-run covariance,
  which here differs from the per-bar one) and comes closest to 5%.
- *GARCH with t(5) innovations.* At a zero Sharpe ratio the t-statistic stays
  close to normal even with fat tails, and every method holds 5%; the
  bootstrap matches the Gaussian max-T.
- *Lead-lag.* A signal traded at five delays gives five columns that are
  uncorrelated bar by bar but have almost the same Sharpe ratio, so the family
  is 10 tests, not 50, and an exact procedure would reach 5%. None does. The
  Gaussian max-T sees zero correlation. The bootstrap with the default length
  (1 bar here, since no column is autocorrelated) resamples rows one at a
  time and breaks the lag. Longer blocks keep the lag only within a block, so
  the resampled correlation of delays `l` apart is about `(b - l) / b` (0.59 at
  `b = 10`, 0.91 at `b = 50`, for `l = 4`), and they leave few blocks for the
  block-sum error, whose noise thickens the tails of `t*`: 1.4% at `b = 10`,
  0.3% at `b = 25` and 0.0% at `b = 50` (300 paths for the last two). The test
  stays valid, only conservative. The Gaussian max-T with the long-run
  correlation does better on this family (2.5% against 1.1% on its own
  benchmark, section 2, "Long-run correlation"), though still not 5%.

**When to use which.** The Gaussian max-T for returns close to i.i.d.: it is
cheaper for long series, resolves small tails, and its HAC variant already
handles most autocorrelation. The bootstrap when returns overlap or the
`serial_dependence` check of section 5 fires, since it also gets the
correlation of the Sharpe ratios right.

Alternatives considered:

- *Stationary bootstrap* (random block lengths), as in the percentile
  interval: the block-sum standard error needs blocks of fixed length, and the
  circular block bootstrap estimates variances with a smaller mean squared
  error (Lahiri 1999).
- *Unstudentized differences* `SR*_j - SR_j`: cheaper, but the maximum is then
  driven by the columns with the noisiest Sharpe ratios, and the bootstrap of a
  non-pivotal statistic is only first-order accurate.
- *White's (2000) reality check and Hansen's (2005) SPA test*: they test only
  whether the best configuration beats the benchmark, a single hypothesis.
  The step-down procedure of Romano & Wolf is the multiple-testing extension
  that names every configuration that does.

Limitations: p-values are bounded below by `1 / (B + 1)`; one block length for
all columns; dependence between columns at lags longer than the blocks is lost
(lead-lag above); the bootstrap cannot count configurations whose returns are
not supplied, so `n_trials` larger than `N` is rejected as for the Gaussian
max-T.

## 5. One-call audit (`overfitting.py`)

`audit_overfitting` combines DSR, PBO, the haircut and MinTRL because each
answers a different question and each can be fooled on its own: DSR depends on
the assumed number of trials, PBO on stationarity across blocks, the haircut
on the independence structure, and MinTRL ignores the search entirely.

Grades are `pass` / `warn` / `fail` with thresholds in a `Thresholds` dataclass
(DSR 0.95/0.5, PBO 0.2/0.5 with the shared-edge exception of section 3,
haircut alpha 0.05). They are conventions, not
statistical guarantees; they are visible in the output and easy to change.
The overall grade is the worst individual grade, so one failing check is
enough to flag the strategy. An average was considered and rejected: a
strategy that fails PBO badly should not pass because its DSR is high.

### Trial correlation in the audit

`trial_correlation` and `trial_max_lag` choose the correlation matrix that the
Gaussian max-T haircuts (`"maxt"`, `"maxt_stepdown"`) simulate from: per-bar,
long-run, or long-run after aligning lagged copies (section 2). Decisions:

- *`trial_max_lag` needs `trial_correlation="long_run"`.* The alignment is a
  phase shift inside the kernel estimate; the per-bar correlation has no kernel
  to shift, so the combination is an error rather than silently ignored.
- *Validated even when unused.* The range check (`0 <= L < T / 2`) runs before
  any estimate, also when the haircut method does not read the matrix, so a bad
  value fails at once instead of on the next change of method.
- *Effective trials keep their own settings.* An `EffectiveTrials` passed as
  `n_trials` was estimated by the caller with its own `correlation` and
  `max_lag`; the audit does not re-estimate it or check that it matches, since
  the DSR benchmark and the haircut are separate choices. The command line sets
  both from one pair of options (`--trial-correlation`, `--trial-max-lag`), so
  they agree there.

On the lagged family of `tests/test_overfitting.py` (8 signals at delays 0, 5,
10 and 15 bars, one with a real edge, `T = 1,500`), the selected signal's max-T
adjusted p-value is 0.088 with the plain long-run correlation and 0.029 aligned:
the haircut fails without the alignment and passes with it, where 8 tests is the
right count. The per-bar correlation gives 0.089, as the kernel's few-bar
bandwidth cannot see copies 5 or more bars apart.

### Serial-dependence check

PSR, DSR and MinTRL standardise the Sharpe ratio with the i.i.d. error of
section 2, `se = sqrt(c / (T - 1))` with `c = 1 - g3 SR + (g4 - 1)/4 SR^2`.
When returns are autocorrelated the true error is `r se` for some ratio `r`,
and the three numbers are wrong in a known way:

- the PSR and DSR z-scores are too large by the factor `r`:
  `PSR_true = Phi((SR - SR*) / (r se))`;
- MinTRL solves `PSR(T) = conf` for `T`, giving `T - 1 = c (z / (SR - SR*))^2`.
  Replacing the per-observation variance `c` by `r^2 c` gives
  `MinTRL_r = 1 + r^2 (MinTRL - 1)`: at `r = 1.2` the minimum track record is
  44% longer, at `r = 2` four times as long;
- the haircut's t-statistic `SR sqrt(T)` (section 4) is too large by the
  same factor, so its p-values are too small as well.

`audit_overfitting` estimates `r` as `sharpe_hac_standard_error / se` for the
selected configuration and reports `dsr_hac` and `min_track_record_length_hac`
computed with the HAC error. The `serial_dependence` check warns when
`r > se_ratio_warn` (default 1.2) and passes otherwise; it is skipped below
10 observations, where the HAC estimate is not computed.

`benchmarks/se_ratio.py` gives the distribution of the estimated ratio
(400 paths each, per-period Sharpe ratio 0.05, seed 7):

| process | T | median | p99 | share > 1.2 |
|---|---:|---:|---:|---:|
| i.i.d. normal | 252 | 1.00 | 1.13 | 0.0% |
| i.i.d. normal | 1000 | 1.00 | 1.06 | 0.0% |
| i.i.d. t(4) | 252 | 1.00 | 1.09 | 0.0% |
| i.i.d. t(4) | 1000 | 1.00 | 1.06 | 0.0% |
| GARCH(1, 1) | 252 | 1.00 | 1.11 | 0.0% |
| GARCH(1, 1) | 1000 | 1.00 | 1.08 | 0.0% |
| AR(1), rho = -0.2 | 252 | 0.84 | 0.97 | 0.0% |
| AR(1), rho = -0.2 | 1000 | 0.83 | 0.91 | 0.0% |
| AR(1), rho = 0.1 | 252 | 1.06 | 1.23 | 2.2% |
| AR(1), rho = 0.1 | 1000 | 1.08 | 1.17 | 0.0% |
| AR(1), rho = 0.2 | 252 | 1.16 | 1.36 | 33.2% |
| AR(1), rho = 0.2 | 1000 | 1.19 | 1.30 | 40.2% |
| AR(1), rho = 0.3 | 252 | 1.29 | 1.52 | 81.0% |
| AR(1), rho = 0.3 | 1000 | 1.32 | 1.48 | 98.0% |
| 5-period overlapping | 252 | 2.09 | 2.82 | 100.0% |
| 5-period overlapping | 1000 | 2.19 | 2.69 | 100.0% |

For an AR(1) the population ratio is `sqrt((1 + rho) / (1 - rho))` (1.11,
1.22, 1.36 for `rho` = 0.1, 0.2, 0.3) and for `k` overlapping periods it is
`sqrt(k)` (2.24); the medians sit slightly below, the kernel's downward bias
from section 2. The threshold 1.2 is above the 99th percentile of every
i.i.d. process at 252 observations, so the check practically never fires
on independent returns, and it fires on most series with a first-order
autocorrelation of 0.2 or more. Negative autocorrelation gives `r < 1`: the
i.i.d. error is then conservative and the check passes.

Decisions:

- *Warn, never fail.* The ratio grades the other numbers, not the strategy.
  The report shows DSR and MinTRL with the HAC error, so the reader can see
  whether the conclusion changes; in the test with 5-period overlapping
  returns the DSR passes at 0.97 with the i.i.d. error and is 0.79 with the
  HAC one.
- *HAC grading is opt-in.* `standard_error="hac"` grades PSR, DSR, MinTRL
  and the haircut with the HAC error (and the serial-dependence check then
  passes, since the grades already account for the dependence). It is not
  the default: the HAC estimate is noisy at a few hundred observations (the
  p99 column above), biased downward for persistent series, and changes the
  meaning of the published DSR. On i.i.d. returns both modes give the same
  grades in the tests.
- *Fields in both modes.* `psr`, `dsr`, `min_track_record_length` and the
  haircut hold whatever was graded; `dsr_hac` and
  `min_track_record_length_hac` always hold the HAC numbers, and
  `sharpe_se_iid` / `sharpe_se_hac` both errors, so a report can show the
  comparison either way.
- *Cost.* The haircut needs one HAC error per configuration: an FFT of
  length `2T` each, 0.18 s for 1,000 configurations of 2,000 observations
  (the CSCV in the same audit takes 0.08 s with the compiled kernel). A
  plain loop is enough for an opt-in mode.
- *Bandwidth rule.* `hac_bandwidth` (`"andrews"` by default, or
  `"newey_west"`, section 2) applies to every HAC error the audit computes: the
  selected configuration's, which the serial-dependence check compares in both
  modes, and each configuration's for the haircut. The bootstrap max-T keeps
  the Andrews rule for its observed statistics, because its resampled
  statistics are studentized with block sums (section 4) and switching only
  one side would compare two different errors. `audit_backtest` passes the
  rule to the CPCV ensemble as well.

  What it changes for grading: `benchmarks/psr_size.py` takes the PSR of the
  estimated Sharpe ratio against its own true value, which should exceed 0.95
  on 5% of paths; the excess is how often the audit is more certain than it
  should be (2,000 paths per row, seed 11, Monte Carlo error about 0.5 points):

  | Returns | SR per period | T | i.i.d. | HAC, Andrews | HAC, Newey-West |
  | --- | --- | --- | --- | --- | --- |
  | i.i.d. normal | 0.05 | 1,000 | 4.8% | 4.9% | 5.7% |
  | MA 20 | 0.05 | 1,000 | 36.8% | 7.8% | 7.8% |
  | GARCH(1, 1) | 0.05 | 1,000 | 5.0% | 5.1% | 6.2% |
  | GARCH(1, 1) | 0.5 | 1,000 | 13.1% | 12.7% | 10.8% |
  | GARCH(1, 1) | 0.5 | 5,000 | 13.7% | 13.2% | 8.6% |

  At a per-period Sharpe ratio of 0.5 under GARCH the Andrews HAC error is no
  better than the i.i.d. one with skew and kurtosis: the AR(1) at lag one sees
  almost none of the volatility persistence, so the HAC grading of
  `standard_error="hac"` alone does not help there. The Newey-West rule brings
  the size from 13% to 9% at `T = 5,000` and costs about one point on
  independent returns. The rule also decides whether the serial-dependence
  check sees the problem under the default i.i.d. grading. The same script
  gives the median ratio of the HAC error to the i.i.d. one, and in brackets
  the share of paths where it exceeds 1.2 and the check warns:

  | Returns | SR per period | T | Andrews | Newey-West |
  | --- | --- | --- | --- | --- |
  | i.i.d. normal | 0.05 | 1,000 | 1.00 (0.0%) | 0.97 (1.9%) |
  | MA 20 | 0.05 | 1,000 | 4.15 (100.0%) | 4.14 (100.0%) |
  | GARCH(1, 1) | 0.05 | 1,000 | 1.00 (0.0%) | 0.97 (4.2%) |
  | GARCH(1, 1) | 0.5 | 1,000 | 1.01 (0.4%) | 1.14 (36.3%) |
  | GARCH(1, 1) | 0.5 | 5,000 | 1.02 (0.1%) | 1.26 (69.5%) |

  With the Andrews rule the check practically never warns on GARCH returns,
  even where the graded PSR is overconfident on 13% of paths; with the
  Newey-West rule it warns on 70% of them at `T = 5,000`, and on 2-4% of
  paths whose i.i.d. error is right. The audit does not choose the rule
  itself: that trade-off depends on what the strategy trades (intraday bars
  and market making have large per-period Sharpe ratios, daily strategies
  do not), which the returns alone do not reveal.
- *Lo's (2002) q-lag adjustment* of the annualised Sharpe ratio was
  considered as the estimate of `r`; it needs a choice of `q` and sees only
  autocorrelation of the returns, while the HAC error of the Sharpe ratio's
  influence series also sees dependence between returns and their squares.

## 6. Look-ahead checks (`leakage.py`)

### Future-perturbation test

A pipeline is causal if the signal at time `t` is a function of data at times
`<= t` only. The test checks this directly: perturb all data after a cut-off
`c`, re-run the pipeline, and compare signals for rows `0..c`. Any change is a
proof of look-ahead.

Design decisions:

- **Black box.** The pipeline is a function `data -> signal`. No AST inspection
  or pandas monkey-patching is needed, so it works with any library and with
  bugs that static analysis cannot see (joins on the wrong timestamp, `bfill`).
- **Multiplicative, signed perturbations.** Future rows are multiplied by
  `exp(+|e|)` in even trials and `exp(-|e|)` in odd ones. Multiplying keeps the
  sign of prices and volumes (so logs and ratios stay defined) while changing
  levels, ordering and moments. A fixed direction per trial guarantees that
  threshold leaks (e.g. the sign of tomorrow's return) are triggered in at
  least one trial; additive symmetric noise can miss them by chance.
- **Determinism check first.** The pipeline is run twice on identical data;
  if the outputs differ, the test refuses to run rather than report false
  leaks.
- **Leak horizon.** For each violation the earliest changed row is recorded;
  `cutoff - first_changed + 1` tells the user *how far* the pipeline looks
  ahead (1 for `shift(-1)`, about `w/2` for a centred window of width `w`, the
  whole history for full-sample normalisation), which points straight at the
  bug.

Limitation: the test can prove leakage but not its absence. A leak that only
fires under conditions the perturbations never create will pass. More cut-offs
and trials reduce, but do not remove, that risk.

### Signal-delay profile

When only the finished signal and returns are available, the strategy is
re-run with extra execution delays `-1, 0, 1, ..., max_delay` bars. Delay `0`
is the standard alignment (decide at the close of `t`, earn `t + 1`); delay
`-1` is the same-bar alignment that requires look-ahead.

Two heuristics raise warnings: an annualised Sharpe ratio above a plausibility
ceiling (4 by default) at delay 0, and a significant edge (`t >= 3`) that falls
below a quarter of its value after one extra bar. These are deliberately
called *warnings*: genuine very-short-horizon effects can decay within a bar.

### Survivorship hints

Survivorship bias cannot be proven from prices alone, but it leaves
fingerprints: a long, wide universe where assets join but none ever leave.
`survivorship_hints` reports entries, exits and gaps (ignoring a few rows at
either edge to tolerate ragged data) and warns only for histories of at least
3 years with at least 20 assets, where zero exits is implausible.

## 7. Transaction-cost sensitivity (`costs.py`)

### Timing and units

Positions `w[t]` are decided at the close of bar `t` and earn `r[t + 1]`, the
same alignment as delay 0 in the signal-delay profile, so the two stages agree
on what "the strategy" is. Turnover is `u[t] = sum_i |w[t, i] - w[t-1, i]|`,
starting from cash; the cost of the trade made at `t` is charged to bar
`t + 1`, the bar the new position is held over. The final liquidation is not
charged: it is one trade in the whole history and would only add an edge
effect.

Costs are **one-way, in basis points of traded notional**. One-way is the unit
traders quote (half-spread plus commission), and it composes correctly with a
turnover that counts both legs of a rebalance. Round-trip quoting would
silently halve or double every number depending on who reads it.

### Exact Sharpe ratio at any cost

With a linear cost `c` per unit traded, the net return is `n = g - c u`, where
`g[t] = w[t-1] . r[t]` is the gross P&L and `u` the lagged turnover. Then

```
mean(n) = mean(g) - c mean(u)
var(n)  = var(g) - 2c cov(g, u) + c^2 var(u)
```

so five sample moments give the Sharpe ratio at *every* cost exactly. The
alternative - re-running the backtest once per cost level - is what most
tools do; it is slower, and it only gives values on the grid. Here
`CostSensitivity.at(c)` evaluates any cost, which the report card will use to
look up the Sharpe ratio at a user's own cost estimate.

The break-even cost follows directly: `mean(n) = 0` at

```
c* = mean(g) / mean(u)
```

i.e. the average gross P&L per unit of capital traded. It is clipped at 0 when
the gross mean is not positive and is `inf` for a strategy that never trades.
Break-even is defined on the mean, not the Sharpe ratio, because both cross
zero at the same cost (the volatility is positive).

The covariance term matters. When gross P&L and turnover are positively
correlated (the strategy trades most in the bars where it earns most), costs
also reduce the variance of net returns, so the Sharpe ratio falls more slowly
than the mean; with negative correlation it falls faster. Subtracting an
average cost from the mean return, a common shortcut, misses both effects.

### Missing returns

A universe that changes over time has no return for an asset before it lists
or after it delists. A NaN return is accepted where the position carried into
the bar, `w[t-1]`, is zero: that asset contributes nothing to `g[t]` whatever
the value. Where a position is held, NaN is an error naming the bar and asset.
Treating it as zero would book a delisting as a flat day, and delisting returns
are often large and negative (Shumway 1997); the caller must supply the
delisting return or close the position first. The same rule applies to the
capacity curve and to the standard timing of the signal-delay profile. In the
re-timed variants of the profile a shifted position can land on an unlisted
bar; it could not have been traded, so it earns zero there.

### Holding period

`holding_period = 2 * mean gross exposure / mean turnover`. A position of size
`G` held for `H` bars is bought and sold once, i.e. `2G` of turnover every `H`
bars. This is the standard approximation; it is exact for regular rebalancing
(tested) and an average for anything else.

### Limitations

- Costs are linear in traded notional. Market impact grows faster than
  linearly with trade size, so the linear model is optimistic for large
  capital; section 8 adds size-dependent costs.
- Shorting costs, financing and funding spreads are not modelled.
- Weights are assumed to be rebalanced exactly to target; drift of weights
  between rebalances (from price moves) is ignored, which slightly
  overstates or understates turnover for slowly rebalanced portfolios.

## 8. Market impact and capacity (`slippage.py`)

### Cost model

`SlippageModel` charges each rebalance, per unit of traded notional,

```
fixed + spread / 2 + Y * sigma * (K |dw| / V) ** beta
```

where `K` is capital, `|dw|` the change in an asset's weight, `V` the traded
value in that asset over the bar and `sigma` its volatility over the bar. The
first two terms are the linear costs of `cost_sensitivity` (commission and
crossing half the quoted spread). The third is market impact.

`beta = 0.5` is the square-root law. It is the most robust empirical regularity
in market microstructure: Almgren et al. (2005) estimate an exponent of 0.6 on
US equity metaorders, Toth et al. (2011) find 0.5 across assets, and Bouchaud
et al. (2018) survey the evidence. The prefactor `Y` is of order one; the
default 1 is at the conservative end. `beta = 1` (Kyle's linear impact) is
allowed because it is the textbook alternative and is more punitive for large
trades; exponents above 1 are rejected as unphysical.

Scaling `sigma` and `V` to the bar matters: the law is stated for an order
executed over a horizon, with volume and volatility over that same horizon.
The model assumes each rebalance is executed within one bar. Per unit of
capital, impact cost is `Y sigma |dw| ** (1 + beta) (K / V) ** beta`, so the
cost of a strategy grows like `K ** beta` - capacity exists because of this
term alone.

Parameters can be scalars, per asset, per bar or a full panel, because volume
and volatility vary through time and across a universe and a single number per
asset hides the days the strategy trades into thin markets. Missing market data
is accepted where nothing trades (a delisted asset, a pre-IPO bar) and is an
error where something does: silently treating NaN volume as zero cost would be
the worst possible default.

### Decaying impact

By default the impact of a rebalance is gone by the next bar: every trade is
priced against the unaffected price. That is optimistic for a strategy that
builds a position over several bars, because each later buy is executed
against what the earlier buys left, and pessimistic for one that reverses,
which trades back against its own displacement. `impact_half_life=h` models
this with an exponentially decaying propagator (Bouchaud et al. 2004;
Obizhaeva & Wang 2013). A trade of `dw` in an asset shifts its price by

```
shift[t] = sign(dw[t]) * Y * sigma[t] * (K |dw[t]| / V[t]) ** beta
```

and the shift left at bar `t` by all earlier trades is

```
left[t] = sum over s < t of rho ** (t - s) * shift[s],   rho = 2 ** (-1 / h)
```

The trade at `t` pays its own shift, as in the one-bar model, plus the
displacement it is executed against, per unit of capital:

```
impact[t] = |dw[t]| * |shift[t]| + dw[t] * left[t]
```

`left` is the first-order recursion `left[t] = rho (left[t - 1] + shift[t - 1])`,
computed per asset with `scipy.signal.lfilter` in `O(T N)`. Both terms are
proportional to `Y K ** beta`, so `b[t]` (below) keeps its form, and the
capacity curve, the break-even capital and `with_impact_coef` stay exact. As
`h -> 0` the model is the one-bar model (tested to `1e-12`). Accounting is
implementation shortfall: positions are marked at the unaffected price (the
backtest's returns), and the difference between the execution price and the
unaffected price is the cost. Impact that has not decayed by the end of the
sample is not marked; with `h` much shorter than the sample this is
negligible. Permanent impact (`rho = 1`) is rejected because that term would
not be.

*Sign of the cost.* For linear impact (`beta = 1`) with constant `sigma` and
`V`, write `lam = Y sigma K / V` and `x[t] = dw[t]`. The total impact cost is

```
lam * (sum x[t]^2 + sum over s < t of rho ** (t - s) x[s] x[t])
  = lam / 2 * (x'x + x'Gx),   G[t, s] = rho ** |t - s|
```

and `G` (the covariance matrix of an AR(1)) is positive definite, so no
sequence of trades has a negative impact cost. The tests check the identity
and the sign on random sequences. For `beta < 1` there is no such guarantee:
Gatheral (2010) shows that exponential decay is free of price manipulation
only with linear impact. Here, 20 sells of 5% of a position followed by one
buy of the whole position costs `-1.0e-4` at `beta = 0.3` and `h = 20` bars
(about `-5e-7` at `beta = 0.5`): the small sells push the price down more per
unit than the large buy pushes it up. The audit prices given positions and
does not search for such sequences, but a strategy whose mean impact term is
at or below zero gets an infinite break-even capital instead of the formula
below (which would take a power of a negative number). With decay, use
`beta = 1` if the strategy trades in many small clips followed by large
blocks.

*How much it matters* (`benchmarks/transient_impact.py`): ten assets with 2%
daily volatility and $50m of daily volume, returns partly predicted by an
AR(1) signal (`phi = 0.9`), ten years of daily bars, medians over 10 seeds.
The capacity at a Sharpe ratio of 1, as a multiple of the one-bar figure:

| strategy                          | one-bar capacity | h = 1 | h = 5 | h = 20 |
|-----------------------------------|------------------|-------|-------|--------|
| sign of the signal                | 1.3m             | 1.45  | 2.43  | 3.29   |
| signal, unit gross exposure       | 3.9m             | 1.11  | 1.61  | 2.52   |
| 10-day average of the signal      | 67.7m            | 0.43  | 0.23  | 0.45   |

Break-even capitals move by nearly the same multiples (within 0.01). Decay
is not a conservative setting: the two strategies whose trades flip sign from
bar to bar recover their own displacement and gain capacity, while the
smoothed one, which builds and unwinds positions over about ten bars, keeps a
quarter to a half of it. The effect is not monotone in `h` for the smoothed
strategy: a longer half-life charges more for the build-up and also returns
more on the unwind. The smoothed strategy still has by far the largest
capacity because its trades are smaller (mean daily turnover 0.15, against
0.28 and 0.46) and impact grows faster than linearly in the trade size.

### Power-law decay

Empirical propagators decay as a power of the lag rather than exponentially
(Bouchaud et al. 2004): order signs are long-memory, and a kernel that kept
prices diffusive under them must decay slowly. `impact_decay_exponent=gamma`
replaces `rho ** (t - s)` above with

```
G(lag) = (1 + lag) ** -gamma,   lag = t - s >= 1
left[t] = sum over s < t of G(t - s) * shift[s]
```

The `1 +` keeps `G` finite at the first lag, and makes `gamma = 1` leave half
of a trade's displacement after one bar, like `h = 1`; the two differ in the
tail (after 21 bars, 1/22 against `2 ** -21`). The two options are exclusive.

*Computation.* `G` has no finite recursion, so `left` is a causal convolution
along time, done per asset with `scipy.signal.fftconvolve` in
`O(N T log T)`. It is tested against the direct sum to `1e-10`. Measured on
one machine (`cost()` with random positions, best of three):

| bars x assets | one-bar | exponential | power law (FFT) | direct `O(T^2 N)` matmul |
|---------------|---------|-------------|-----------------|--------------------------|
| 2,520 x 10    | 0.6 ms  | 0.8 ms      | 1.4 ms          | 6.7 ms (51 MB kernel)    |
| 5,040 x 100   | 7.2 ms  | 10.3 ms     | 23 ms           | 115 ms (203 MB kernel)   |
| 5,040 x 500   | 43 ms   | 65 ms       | 169 ms          | -                        |

A capacity curve calls `cost()`'s components once, so the kernel does not
matter for speed in practice; the FFT matters for memory, since the direct
form needs a `T x T` matrix.

*Sign of the cost.* With linear impact the total cost is again
`lam / 2 * (x'x + x'Gx)`, now with the Toeplitz matrix `G[t, s] = (1 + |t -
s|) ** -gamma`. A sequence that is non-negative, decreasing and convex is
positive definite (Polya's criterion, in its form for sequences), so this
`G` is too, and linear impact again admits no trade sequence that earns from
its impact; the tests check the identity and the sign at `gamma = 0.4`. For
concave impact `f(v) ~ v ** beta`, Gatheral (2010) shows that power-law decay
`lag ** -gamma` is free of price manipulation only if `gamma >= 1 - beta`:
`gamma >= 0.5` under the square-root law. The model does not enforce this,
for the same reason as above (it prices given positions), but the docstring
states it, and the infinite break-even guard applies.

*Not marked at the end.* The tail is long: at `gamma = 0.5`, a trade still
weighs `1 / sqrt(T)` of its displacement `T` bars later (2% after ten years
of daily bars). The displacement left by the last trades of the sample is
not charged, as with exponential decay, but this is now a slower-shrinking
effect. It touches only the trades near the end, so its weight in the mean
cost falls like `1 / T`.

*How much it matters* (`benchmarks/transient_impact.py --kernel power`, same
market and strategies as the table above, medians over 10 seeds). Capacity
at a Sharpe ratio of 1 as a multiple of the one-bar figure:

| strategy                          | one-bar capacity | gamma = 0.5 | gamma = 1 | gamma = 2 |
|-----------------------------------|------------------|-------------|-----------|-----------|
| sign of the signal                | 1.3m             | 2.02        | 1.52      | 1.19      |
| signal, unit gross exposure       | 3.9m             | 1.55        | 1.21      | 1.06      |
| 10-day average of the signal      | 67.7m            | 0.43        | 0.44      | 0.64      |

Break-even capitals move by the same multiples to two decimals. The
direction is the same as with exponential decay: reversing strategies gain,
the position builder loses. Against `h = 1`, which leaves the same share
after one bar, `gamma = 1` gives 1.52 instead of 1.45 for the sign strategy
and 0.44 instead of 0.43 for the smoothed one: the tail adds little here,
because these strategies' trades decorrelate within a few bars. A strategy
with long runs of same-signed trades would see more of it.

### Exact Sharpe ratio at any capital

Write the per-bar cost as `a[t] + s b[t]` with `s = K ** beta`, `a` the linear
part and `b` the impact per unit of `s`. With `h = g - a` the P&L after linear
costs, the net return `n = h - s b` has the same structure as in section 7:

```
mean(n) = mean(h) - s mean(b)
var(n)  = var(h) - 2s cov(h, b) + s^2 var(b)
```

so `CapacityCurve` stores five moments and evaluates any capital exactly (the
implementation reuses the moment class from `costs.py`). The break-even capital
solves `mean(n) = 0`:

```
K_be = (mean(h) / mean(b)) ** (1 / beta)
```

and is `0` if the strategy loses money on linear costs alone, `inf` if there is
no impact term.

### Capacity at a target Sharpe ratio

`capacity(theta)` finds the smallest `K` with net Sharpe ratio `theta`.
Squaring `mean(n) = theta sd(n)` gives a quadratic in `s`:

```
(mean(h) - s mean(b))^2 = theta^2 (var(h) - 2s cov(h, b) + s^2 var(b))
```

Squaring admits roots where `mean(n)` has the wrong sign, so each positive root
is checked against the unsquared Sharpe ratio before it is accepted. At
`theta = 0` the quadratic has a double root that round-off can turn into a
complex pair, so that case returns the break-even capital directly. If the
Sharpe ratio at negligible size is already below the target the answer is `0`.

The Sharpe ratio need not be monotone in capital - the covariance term can make
the variance fall faster than the mean for a while - which is why the method
returns the *smallest* crossing rather than bisecting on an assumed monotone
curve. The tests check on 40 random strategies and three targets that the
returned capital hits the target and that the Sharpe ratio stays above it on a
grid of smaller capitals.

### Which capacity?

There is no single definition, so the curve reports three numbers:

- **Break-even capital** - where the expected net return is zero. An upper
  bound nobody should run at.
- **P&L-maximising capital** - where expected dollar P&L
  `K (mean(h) - K ** beta mean(b))` peaks. Setting the derivative to zero gives
  `K_opt = K_be (1 + beta) ** (-1 / beta)`: 44% of break-even under the
  square-root law, 50% under linear impact. Useful for a fund that cares about
  total profit, not return on capital.
- **Capacity at a target Sharpe ratio** - the number a portfolio manager
  usually means ("how much can it run before it stops being worth it").

### Uncertainty in the impact coefficient

`Y` multiplies the only capital-dependent term, so it enters every capacity
through the product `Y K ** beta`. Scaling `Y` by `c` scales `b[t]` by `c`, and
the moments become

```
mean(b) -> c mean(b),   cov(h, b) -> c cov(h, b),   var(b) -> c^2 var(b)
```

with everything else unchanged. `with_impact_coef` applies exactly this, so a
curve under another coefficient costs nothing. It also gives the scaling law:
the net return at `(Y, K)` equals the net return at `(c Y, K c ** (-1 / beta))`,
so *every* capacity - break-even, P&L-maximising, at a target Sharpe ratio -
moves by the same factor `c ** (-1 / beta)`. Under the square-root law the
factor is `c ** -2`: half the coefficient means four times the capacity, 1.5
times means 1/2.25.

How uncertain is `Y`? Published fits put it of order one, mostly 0.5 to 1 for
liquid equities (Almgren et al. 2005; Toth et al. 2011; Bouchaud et al. 2018),
and the value for a given strategy also depends on how well it executes. A
factor of 1.5 either way is a modest calibration error, and under the
square-root law it already spans `1 / 2.25` to `2.25` times the capacity.
`impact_sensitivity()` tabulates 0.5 to 1.5 by default (absolute values, since
the model's default is 1); on the README capacity example the capacity at a
Sharpe ratio of 1 runs from 2.5 to 22 million over that range, against 5.6 at
`Y = 1`.

The report card turns this into a check (section 9). The margin is relative to
the model's coefficient rather than an absolute range, because a user who has
calibrated `Y = 0.6` on their own fills should be asked about 0.9, not 1.5.

A coincidence worth knowing when reading reports: with the square-root law and
a margin of 1.5, the break-even capital at `1.5 Y` equals the P&L-maximising
capital at `Y`, because both are `K_be / 2.25` (`(1 + beta) ** (-1 / beta)` and
`1.5 ** (-1 / beta)` agree at `beta = 0.5`). The README report shows it: 11.3
million twice.

### Per-asset errors in `sigma` and `V`

A common scale error in `sigma` or `V` is a change in `Y` (above), but each
asset's volatility and volume are estimated separately and their errors
differ. `capacity_uncertainty` draws a factor `e_i` on asset `i`'s
volatility and `f_i` on its volume, independent across assets and constant
over time, and reports every capacity in each draw.

**Exact per draw.** Asset `i`'s displacement per unit of `K ** beta` is
`Y sigma_i (|dw_i| / V_i) ** beta`, so the factors scale it by
`c_i = e_i f_i ** -beta`. The cost of the decay kernels is linear in the
displacements and filtered asset by asset, so asset `i`'s impact column
`b_i[t]` scales by `c_i` with or without decay, and a draw's impact series is
`b[t] = sum_i c_i b_i[t]`. Its moments are

```
mean(b)    = c' m          (m_i = mean(b_i))
var(b)     = c' S c        (S = covariance matrix of the b_i)
cov(h, b)  = c' k          (k_i = cov(h, b_i))
```

so one pass over the data gives `m`, `S` and `k`, and each draw costs
`O(N^2)` (or `O(T N)` through `b` directly when there are more assets than
bars) instead of a re-run of the cost model. The tests check draws against
`capacity_curve` with the scaled `volatility` and `dollar_volume`, with no
decay, a half-life and a power law, and that one asset's break-even capital
moves by exactly `c ** (-1 / beta)`.

**Mean-one errors.** The factors are lognormal with `E[e] = E[f] = 1`: the
inputs are taken as unbiased estimates, which is what a forecast of
volatility or average volume aims for. The impact factor is then not mean
one. With log standard deviations `s_sigma` and `s_V`,

```
log c ~ N(mu, s^2),   mu = -s_sigma^2 / 2 + beta s_V^2 / 2,   s^2 = s_sigma^2 + beta^2 s_V^2
E[c]  = exp(mu + s^2 / 2) = exp(beta (1 + beta) s_V^2 / 2)
```

Volatility enters impact linearly, so its errors average out; volume enters
as `V ** -beta`, which is convex, so unbiased volume estimates understate the
expected impact (Jensen's inequality). Median-unbiased factors (`log e` and
`log f` with mean zero) were considered: they make a single asset's capacity
median-unbiased, but on a wide universe the impact averages to `E[c]` either
way, and the mean-one convention states the assumption about the inputs
rather than about the output.

**Wide universes.** With weights `w_i = m_i / sum_j m_j`, the mean impact is
`sum_j m_j * sum_i w_i c_i`. For independent factors the weighted average has
mean `E[c]` and relative variance `(exp(s^2) - 1) sum_i w_i^2`. Writing
`N_eff = 1 / sum_i w_i^2 = (sum m_i)^2 / sum m_i^2` (the inverse Herfindahl
index of the impact cost, reported as `effective_assets`) and taking logs,

```
median K_be  ~ K_be E[c] ** (-1 / beta) = K_be exp(-(1 + beta) s_V^2 / 2)
sd(log K_be) ~ sqrt((exp(s^2) - 1) / N_eff) / beta
```

since `K_be = (mean(h) / mean(b)) ** (1 / beta)` and `mean(h)` does not
depend on the factors. `break_even_approximation()` returns both; on 200
assets it agrees with 4,000 draws to 0.2% on the median and 1-2% on the
spread for `beta` 0.5 and 1.

`benchmarks/capacity_uncertainty.py` measures it on universes of 1 to 500
assets (2,520 bars, volume spread lognormally with log sd 1 across assets,
`s_sigma = 0.25`, `s_V = 0.5`, square-root law, 4,000 draws). Break-even
capital as a multiple of the nominal one:

| `N` | effective assets | median | 5-95% band | approximation |
|----:|-----------------:|-------:|-----------:|--------------:|
| 1   | 1.0   | 0.93 | 0.30 - 3.00 | 0.83, 0.25 - 2.75 |
| 5   | 4.4   | 0.85 | 0.48 - 1.51 | 0.83, 0.47 - 1.47 |
| 20  | 15.5  | 0.84 | 0.62 - 1.13 | 0.83, 0.61 - 1.12 |
| 100 | 82.1  | 0.83 | 0.73 - 0.94 | 0.83, 0.73 - 0.95 |
| 500 | 368.5 | 0.83 | 0.78 - 0.88 | 0.83, 0.78 - 0.88 |

Two things follow. The band narrows like `1 / sqrt(N_eff)`, and `N_eff` is
smaller than `N` when liquidity is spread out (82 of 100), because the
illiquid names carry most of the cost. The shift does not narrow: with 50%
volume errors a diversified strategy's capacity is 17% below its nominal
value at any universe size. For a single asset the approximation is poor
(the median there is `exp(-mu / beta)`, 0.94), which is expected of an
average over one term.

Errors that vary from bar to bar within an asset are not drawn. They would
break the per-asset factorisation (each draw would need the cost model
again, `O(T N)`), and an error that is independent across bars averages out
over a long backtest faster than one that persists; a persistent per-asset
error is the one that moves capacity. Errors correlated across assets (a
whole sector's volume misestimated) sit between the two cases already
covered: the common part acts like `Y`, the rest like independent factors.

### Alternatives considered

- *Re-running the backtest at each capital* gives the same numbers on a grid at
  `O(T N)` per point; the moment form gives every point after one pass.
- *Optimal execution* (Almgren & Chriss 2001) would split large trades over
  several bars and lower the cost. It changes the strategy, so it belongs in
  the user's backtest, not the audit; the audit reports participation instead
  so the user can see when one-bar execution is unrealistic.
- *Only one decay kernel.* The exponential kernel was implemented first
  because the half-life is easy to state and its one-bar limit is the
  existing model. The power-law kernel followed ("Power-law decay" above)
  because it fits order-flow data better (Bouchaud et al. 2004) and is the
  form Gatheral (2010) allows with nonlinear impact. Both parameters are hard
  to calibrate without trade data, so the report treats them as assumptions
  to vary, not estimates. A user-supplied kernel array would cover both, but
  would make the JSON report's impact model an array instead of one number,
  and the two named parameters are what the literature reports.

### Limitations

- By default impact is temporary and independent across bars. With
  `impact_half_life` it decays exponentially; permanent impact is not
  modelled, and the half-life is an input that needs trade data to
  calibrate.
- Participation is reported, not enforced. Above about 10% of bar volume the
  square-root law is an extrapolation and the true cost is likely higher.
- Volume and volatility are exogenous: the model does not account for other
  traders crowding the same signal.
- `Y`, `sigma` and `V` are inputs. The capacity estimate is only as good as
  their calibration. Uncertainty in `Y` is handled exactly (above). A scale
  error common to all of `sigma` acts exactly like one in `Y`, and one common
  to all of `V` moves every capacity by the same factor (capacity is
  proportional to `V`); errors that differ across assets are drawn by
  `capacity_uncertainty` (above), errors that vary from bar to bar are not.

## 9. Report card (`report.py`, `render.py`)

### Sections follow the inputs

`audit_backtest` takes keyword groups rather than a single "backtest" object.
Users arrive with different artefacts: a researcher has the full trial matrix
but maybe not positions; a reviewer of a finished strategy has positions and
returns but no record of the search. Each group enables the sections it can
support, and the report states which ran. A missing section is never graded
as a pass.

### Aggregation

As in section 5, the overall grade is the worst section grade and a section's
grade is the worst of its checks. Two kinds of check are capped at `warn`:

- **Execution timing.** A collapse of the edge after one bar of delay is what
  look-ahead looks like, but it is also what a genuine one-bar effect looks
  like (the README example is an AR(1) return with no leak at all). Only the
  future-perturbation test can prove a leak, and it needs the pipeline, not
  just its output.
- **Survivorship.** A universe that never loses a member is suspicious, not
  wrong; some universes (a fixed set of futures contracts) legitimately never
  shrink.

### Cost grade

The cost check compares the break-even cost `c* = mean(g) / mean(u)` from
section 7 with the cost the user expects to pay, `c`:

| Condition | Grade |
| --- | --- |
| `c* <= c` | fail: expected net return is not positive |
| `c < c* < m c` | warn |
| `c* >= m c` | pass |

with margin `m = 2` by default. A margin is needed because `c` is itself an
estimate: realised costs for the same order flow differ across brokers,
venues and periods, and a strategy that breaks even at 1.2 times the assumed
cost has no room for that error. A second check reports the net Sharpe ratio
at `c` and fails only if it is not positive; it is there so the report shows
the number people ask for first. The default `c = 5` bps is a round number
of the right order for liquid large-cap equities including spread; it is
printed in the report's assumptions so it cannot be missed.

### Capacity grade

With the curve of section 8, the deployed capital `K` is graded against the
two capacity definitions that do not depend on a user-chosen target:

- `K >= K_be` (break-even capital): fail.
- `K_opt < K < K_be`: warn. Above the P&L-maximising capital, adding money
  *reduces* dollar P&L, which no one would do knowingly.
- `K <= K_opt`: pass.

A second check repeats the comparison with `K_opt` under a pessimistic impact
coefficient, `m Y` with `m = impact_margin = 1.5` by default, and warns when
`K` is above it. Under the square-root law that is `K_opt / 2.25`, so a
strategy sized just under its nominal P&L-maximising capital is flagged as
depending on `Y` being right. It is capped at `warn` because the error in `Y`
can go either way, and `m = 1` reduces it to the deployed-capital check. The
HTML chart shades the Sharpe-ratio curve between `Y / m` and `m Y`.

With `volatility_error` or `volume_error` (`--volatility-error`,
`--volume-error`) a third check draws per-asset errors in `sigma` and `V`
(section 8, 1,000 draws from the audit's `seed`) and warns when `K` is above
the P&L-maximising capital in more than `1 - capacity_confidence` of the draws
(5% by default). Its value is that share, and the JSON report carries the
nominal value, median and 90% interval of each capacity.

- *Same yardstick as the coefficient check.* Both ask whether `K` stays below
  the P&L-maximising capital when an input is wrong, so a report reads the
  same way whichever input is in doubt. Grading on the break-even capital was
  rejected for the same reason as above: below break-even is not a bar anyone
  should aim at.
- *Capped at `warn`.* The error sizes are the user's assumption, not an
  estimate, so they qualify the capacity grade rather than fail a strategy
  by themselves.
- *Off by default.* There is no default error that fits every data source,
  and an implicit one would move the capacity numbers in every report:
  mean-one volume errors lower the median capacity by
  `exp(-(1 + beta) s_V^2 / 2)` (17% at `s_V = 0.5`).
- The check is skipped when the model has no impact term: nothing depends on
  `sigma` or `V` then.

A separate check warns when peak single-bar participation at `K` exceeds 10%,
the range the square-root law is fitted on (Almgren et al. 2005). Its value is
exact because participation is linear in capital.

### Sharpe-ratio interval

`interval="percentile" | "studentized"` (`--interval` on the command line) adds
the 95% block-bootstrap interval of section 2 for the selected configuration
to the overfitting section: a line in the text report, a row after the point
estimate in the Markdown and HTML tables, and `sharpe_interval` in the JSON.

- *Reported, not graded.* An interval that includes zero says roughly what a
  PSR below 0.975 says, with a bootstrap error instead of the closed-form one,
  and the audit already grades that through DSR and MinTRL with the search
  taken into account. The interval ignores the search, so grading on it would
  pass a selected configuration that only looks good because it was the best
  of many. It is there to show the uncertainty in the
  number people quote.
- *Off by default.* It costs about 0.3 s for 5,000 resamples of 2,000
  observations, more than the compiled CSCV for a typical search, and most
  audits do not need it.
- *Seed 0 by default.* An audit is a record: the same inputs should print
  the same report, and the README examples are checked against the command's
  output. `seed=None` draws fresh entropy.
- *No method default.* The studentized interval covers better on short or
  autocorrelated series (section 2), the percentile one is the more familiar.
  The caller chooses, and the report names the method.

### Rendering

Both renderers build the same intermediate tables (headers, rows, numeric
columns) and differ only in markup, so Markdown and HTML cannot drift apart.

- *No template engine.* Jinja2 was considered; the output is a handful of
  tables, and string building keeps the runtime dependencies at NumPy and
  SciPy.
- *Self-contained HTML, no scripts.* Reports get archived and attached to
  reviews, so the file must render offline, years later, and be safe to open.
  Every piece of text goes through `html.escape`.
- *Strict JSON.* `to_dict()` writes non-finite values (an infinite MinTRL) as
  `null`, since `NaN` and `Infinity` are not JSON and break other parsers. It
  embeds the overfitting audit's own `to_dict()` (PBO, OOS loss probability,
  standard errors, the interval), the CPCV ensemble's and the capacity
  curve's, so that the JSON carries the numbers, not only the grades. The
  capacity block names the impact model (coefficient, exponent, half-life):
  a decaying-impact capacity can be several times the one-bar figure in
  either direction (section 8), so a capacity without its model is not
  comparable across runs. An infinite break-even capital becomes `null`.

### Charts

The HTML report draws the distribution of the in-sample winner's
out-of-sample rank over the CSCV splits, the Sharpe ratios of the CPCV paths,
and three curves: annualised Sharpe
ratio against extra execution delay, against one-way cost, and against
capital (log axis). Each
sits between the section's checks and its table; the table keeps the exact
numbers and the chart shows the shape: where the edge dies, how far the
assumed cost or the deployed capital is from break-even. Markdown has no
charts, because GitHub strips inline SVG from Markdown.

- *Hand-written SVG (`_svg.py`), not matplotlib or a JS library.* matplotlib
  would be a heavy optional dependency for three line plots, and its SVG
  embeds fonts and absolute colours. A JS library breaks the no-scripts rule.
  About 300 lines cover what the report needs: line and bar charts, linear
  and log axes, 1-2-5 ticks, dashed reference lines and gaps at non-finite
  values. The output is
  plain text, so tests parse it as XML and check coordinates.
- *Colours from CSS classes.* Strokes and fills come from the page's custom
  properties, so the charts follow `prefers-color-scheme` like the tables. The
  SVG has no ids (several charts share a page) and its `<title>` is the
  accessible name.
- *Exact curves, not joined table rows.* `CostSensitivity.at` and
  `CapacityCurve.at` give the Sharpe ratio at any cost or capital (sections 7
  and 8), so the curve is sampled at 97 points and the table's grid is marked
  as dots. Joining the rows would be fine for cost, which is close to linear
  (at most 0.003 off in Sharpe on the bundled example), but not for capacity:
  the square-root impact bends the curve between the five capitals, and
  straight segments on the log axis are up to 0.14 off and put the zero
  crossing at 24.3M instead of the true break-even of 25.5M.
- *Break-even shown when it is near.* The axis is widened to include a
  break-even cost or capital up to 3x the end of the grid. Further out, the
  zero crossing would squeeze the region around the assumed cost or deployed
  capital, which is the part a reviewer reads; the number is in the table
  and the check detail either way.
- *Overfitting: the IS winner's OOS rank, not the logits.* Bailey et al.
  (2017) plot the histogram of the logits `lambda`, and PBO is its mass at or
  below zero. But `lambda` takes only `N` values, `log(r / (N + 1 - r))`, and
  they are not evenly spaced, so uniform bins over them alias: on the bundled
  example (`N = 24`, 24 bins) some bins held two ranks and some none, which
  reads as structure that is not there. The chart instead uses the relative
  rank `omega = r / (N + 1)` on the x axis, with bars of whole ranks grouped
  outward from the median (at most 12 bars per side) and heights in share of
  splits per rank, so a bar's area is its share. Bars at or below the median
  are shaded, and their share is the PBO exactly: for even `N` the median is
  a bar edge, for odd `N` the median rank is the last shaded bar, and
  tie-averaged half ranks are sent to the side the PBO counts them on.
- *CPCV: a histogram of the path Sharpe ratios on round edges.* The usual
  5-9 paths are too few for a density, and a sorted dot plot would need a
  labelled horizontal line for the ensemble, which `_svg.py` does not draw.
  Edges are multiples of a 1-2-5 step, so zero is always an edge and the
  shaded (losing) bars hold exactly the losing share; the step comes from the
  spread of the paths, and the axis then extends to zero and the ensemble
  Sharpe ratio (which can lie outside the paths' range, since averaging lowers
  the volatility) so both reference lines are drawn, unless that takes more
  than 40 bars. The grading itself is in section 11.

Limitations: no hover values (no scripts), so exact numbers stay in the
tables; text is sized in view-box units and shrinks with the chart on narrow
screens; more than two reference lines within 120 px could still crowd their
labels (the report never draws more than two per chart).

### Alternatives considered

- *A single 0-100 score.* Rejected for the same reason as averaging in
  section 5: it lets a strong check hide a failing one, and the number has no
  meaning a reviewer can check.
- *Grading costs against a fixed break-even (say 10 bps).* Rejected: whether
  10 bps is safe depends entirely on what the strategy trades.

## 10. Command line (`cli.py`, `readers.py`)

### File layout

Every input is a "wide" table: one row per bar, one column per asset (or per
trial), and an optional first column of row labels. This is the layout
`audit_backtest` takes as arrays and what `DataFrame.to_csv()` writes, so a
backtest in pandas needs no reshaping. A long layout (date, asset, value) was
considered and rejected for the first version: it needs a pivot with choices
about duplicates and gaps that the user should make, not the tool.

The first column is treated as labels when its header is empty or any of its
cells is not a number. That covers dates, tickers and the unnamed index pandas
writes. The alternative, an explicit `--index-col` option on every file, adds
five flags for a case the heuristic gets right in practice. The one layout it
misreads is a numeric label column with a header (say `bar`), which is read
as data (see the limitations below).

### No silent alignment

Positions and returns are matched by column name, because column order in
exported files is arbitrary and reordering is lossless. Rows are never
aligned: the row counts, and the date labels when both files have them, must
be equal. An inner join on dates would hide exactly the off-by-one errors in
the user's export that cause look-ahead (returns shifted a day relative to
weights), and the timing check would then audit the shifted data. Failing
with the first differing row is more useful.

### Dependencies

CSV is parsed with the `csv` module and NumPy so the package still depends
only on NumPy and SciPy; files of a few thousand rows and a few hundred
columns parse in well under a second (about 0.3 s for ten years of daily data
on 300 assets). Parquet goes through pandas and pyarrow, which are an
optional extra and imported only when a `.parquet` file is read.

### Exit status

`0` below the `--fail-on` grade, `1` at or above it, `2` for bad arguments or
input (argparse's convention for usage errors). Distinguishing "the audit
ran and the strategy failed" from "the audit could not run" matters in CI:
the first is a research finding, the second a broken pipeline. The default
`--fail-on fail` treats warnings as informational, since the timing and
survivorship heuristics warn on legitimate strategies.

### Bundled example

`examples/data` is generated by `examples/make_example.py` and committed, so
the README command runs without a build step and the files can be opened in a
spreadsheet. Synthetic data was chosen over a real price history because it
ships without licensing questions and because the ground truth is known: every
look-back has the same source of edge, which is what makes the example's PBO
result interpretable. The generator is the specification;
`tests/test_example.py` regenerates the files and compares them to the
committed ones within one unit of the last printed digit, so the two cannot
drift apart silently, and it checks that the README shows the command's current
output.

The strategy drops a stock at the close of its last listed bar. That uses the
delisting date one bar early, which is realistic (delistings are announced) and
keeps the example inside the missing-return rule of section 7 rather than
inventing delisting returns.

## 11. Combinatorial purged cross-validation (`cpcv.py`)

The rest of the package audits a search over configurations whose returns are
already known. CPCV is for the step before: validating a *fitted model* whose
out-of-sample returns depend on what it was trained on. It follows Lopez de
Prado (2018), chapter 7 (purging, embargo) and chapter 12 (CPCV).

### Splits and paths

The `T` rows are cut into `N` contiguous groups whose sizes differ by at most one
(the first `T mod N` groups are longer, as `np.array_split` does). Every choice
of `k` test groups is a split, so there are `C(N, k)` of them, enumerated in
lexicographic order. A given group is in the test set of the splits that choose
it plus `k - 1` of the other `N - 1` groups, `C(N - 1, k - 1)` of them.

A backtest path needs one out-of-sample prediction for every group, so the
test sets recombine into

    phi = C(N - 1, k - 1) = k / N * C(N, k)

paths. `path_assignment` gives path `p` the `p`-th split (in lexicographic
order) that tests each group. Any assignment that uses every (split, group) pair
exactly once is valid; this one is the book's figure 12.2 and is deterministic,
which makes the paths reproducible. For `N = 6, k = 2` there are 15 splits and
5 paths; `k = 1` is unshuffled (purged) k-fold, with a single path.

### Purging

Row `i` carries a label span `[i, e_i]`: the rows whose data the label is
computed from (`e_i = i + horizon`, cut at `T - 1`, or an explicit `label_end`,
e.g. where a triple-barrier label resolves). Spans are closed: two spans overlap
if they share a row. For a block of adjacent test groups covering rows `a..b`,
the union of the test spans is `[a, m]` with `m = max(e_a, ..., e_b)`, because
the spans start at consecutive rows. A training row is purged when

    i <= m  and  e_i >= a,

which removes the rows before the block whose labels reach into it and the rows
after it that start before its last label ends. Adjacent test groups are purged
as one block, so the embargo below follows the end of the combined block
instead of falling inside it. The test suite checks the purge against a brute-force pairwise search,
including that it drops *only* overlapping rows.

`label_end` takes row positions, not timestamps, so the module needs no pandas.
A caller with a `t1` series of label end times converts it with
`index.searchsorted(t1, side="right") - 1`.

### Embargo

Purging handles labels. Features can still carry test-period information into
training rows just after a test block (a 50-bar moving average fitted on the
row after the block was computed from test prices). The embargo drops
`embargo` further training rows after `m`, the end of the block's label span,
as in the book's `PurgedKFold`: training resumes at row `m + embargo + 1`. Rows
before a block need no embargo, because their features only look back. The
book suggests about 1% of `T`; the parameter is a row count so the choice is
explicit and does not change with the sample length. Purged and embargoed rows
are counted separately on each split.

### Measured effect

`benchmarks/cpcv_leakage.py` runs a model with no real edge: returns are i.i.d.
normal, row `i`'s label is the sum of the next `h` returns, and the model
predicts each test row with the label of the nearest training row in time,
then trades the next bar on its sign. Any model on a slowly drifting feature
behaves like this. Under plain combinatorial CV, the training rows next to a
test block have labels that contain the traded bar; after purging, no training
label shares a bar with a test label, so the expected Sharpe ratio is exactly
zero. `T = 600`, `N = 10`, `k = 2` (45 splits, 9 paths), 200 samples:

| label horizon | CV | mean path SR (per bar) | losing paths | training rows kept |
|---:|---|---:|---:|---:|
| 5 | plain | 0.021 +/- 0.003 | 30% | 100% |
| 5 | purged | -0.002 +/- 0.003 | 54% | 97% |
| 20 | plain | 0.048 +/- 0.003 | 13% | 100% |
| 20 | purged | -0.001 +/- 0.003 | 51% | 87% |
| 50 | plain | 0.055 +/- 0.002 | 7% | 100% |
| 50 | purged | 0.002 +/- 0.002 | 48% | 68% |

A per-bar Sharpe ratio of 0.05 is about 0.8 annualised, from noise. The cost is
training data: with 50-bar labels and 60-row groups, purging keeps 68% of the
non-test rows. When that is too much, use fewer, longer groups rather than
skipping the purge. `tests/test_cpcv.py` repeats the `h = 20` case over 30
samples as an end-to-end test.

### Grading the paths (report card)

`audit_backtest(cpcv_paths=...)` adds a `cpcv` section with two checks. It
takes a `CPCVPaths` or a `(T, phi)` matrix of path returns
(`CPCVPaths.from_returns`), since paths are often saved by the loop that fitted
the models.

**`cpcv_psr`.** The probabilistic Sharpe ratio (section 2) against zero of the
*path ensemble*, the row-wise mean of the path returns
(`CPCVPaths.mean_returns`). Row `t` is tested by `phi` models, one per path, so
the ensemble is the out-of-sample backtest of an equal-weight blend of them. It
uses each of the `T` rows once, so `T` is the right sample size for the PSR,
and its standard error follows the report's `standard_error` (i.i.d. with skew
and kurtosis, or HAC). Pass at PSR >= 0.95, fail below 0.5, as for the DSR.

**`cpcv_losing_paths`.** The share of paths with a negative Sharpe ratio. Pass
when no path loses, warn up to 30%, fail above. With the usual `phi` of 5-9 this
fails two losing paths of 5 or three of 7-9. It is a robustness check, not a
test: under no edge the paths are strongly correlated, and in 21-23% of the
simulated null samples below no path loses at all.

Measured with `benchmarks/cpcv_grades.py`, 500 samples per row, grades as
pass / warn / fail. A linear model on a slow AR(1) predictor plus eight useless
features (the README example), 10-bar labels, purged CV with `N = 8, k = 2` and
a 5-bar embargo; the second column is the annualised Sharpe ratio of trading
the sign of the predictor with the true coefficient, an upper bound for the
model:

| beta | perfect-sign SR (ann.) | cpcv_psr | cpcv_losing_paths | section |
|---:|---:|---:|---:|---:|
| 0 | 0.00 | 7% / 45% / 49% | 23% / 18% / 59% | 7% / 35% / 59% |
| 0.0001 | 0.41 | 20% / 49% / 31% | 42% / 20% / 38% | 20% / 41% / 39% |
| 0.0002 | 0.81 | 56% / 34% / 10% | 78% / 10% / 13% | 56% / 31% / 13% |
| 0.0004 | 1.62 | 98% / 2% / 0% | 100% / 0% / 0% | 98% / 2% / 0% |

The section grade is the worse of the two. In the same samples the
losing-paths check lowered it in 10% of the null runs, 8% at `beta = 0.0001`
and 2.6% at `beta = 0.0002`, almost always from warn to fail: a PSR between 0.5
and 0.95 with more than 30% losing paths. It turned a passing PSR into a worse
section grade in at most 0.4% of samples, so in practice it decides between
warn and fail for models whose ensemble is not clearly positive.

The section grades what it is given. The leaky nearest-neighbour model of the
previous subsection, on pure noise with 20-bar labels (`T = 600`, `N = 10`,
`k = 2`):

| CV | cpcv_psr | cpcv_losing_paths | section |
|---|---:|---:|---:|
| plain | 36% / 54% / 10% | 71% / 15% / 13% | 36% / 50% / 14% |
| purged | 7% / 40% / 53% | 21% / 18% / 61% | 7% / 32% / 61% |

Without purging the leak passes as skill in 36% of samples; purging restores
the null behaviour. Nothing in the paths themselves can tell the two apart.

**Size.** The null pass rate is 7%, not 5%. Over 2,000 null samples of the
linear model it was 6.7% with the i.i.d. error and 6.7% with the HAC error, and
the ensemble Sharpe ratio had a standard deviation of 0.0295 against the
0.0259 that both errors assume (14% wider). The cause is not serial dependence
but the shared training data of cross-validation: the model that tests group
`g` was fitted on group `g'` and vice versa, so a pattern in the noise of `g'`
both shapes the model used on `g` and is traded on `g'` by a model fitted on
`g`, and the scores of different groups are positively correlated. Bengio and
Grandvalet (2004) show that no unbiased estimator of this variance exists for
k-fold CV. A single path is affected less (5.7% in the same runs) because it
averages fewer correlated models per row. The PSR is therefore slightly
optimistic.

**Nadeau-Bengio correction (opt-in).** `cpcv_correction="nadeau_bengio"`
widens the ensemble's standard error using the disagreement between splits.
Nadeau and Bengio (2003) model the scores `mu_1..mu_J` of `J` train/test
splits as exchangeable with correlation `rho` and show that the variance of
their mean is `(rho + (1 - rho) / J) sigma^2`. The sample variance `s^2` of
the split scores estimates `(1 - rho) sigma^2`, so the variance is
`(1 / J + rho / (1 - rho)) s^2`, and with their approximation
`rho = n_test / n` (the share of the data a test set takes)

```
Var(mean) ~ (1 / J + n_test / n_train) s^2.
```

Here `J = C(N, k)` and `n_test / n_train = k / (N - k)`. The split means are
recovered from the paths (`CPCVPaths.split_mean_returns`: each split's test
set on group `g` sits in exactly one path), and the factor
`f = sqrt(Var(mean)) / (sd(ensemble) / sqrt(T))` compares the result with the
i.i.d. error of the ensemble's mean return. The reported error is
`max(se, f * se_iid)`, with `se` the uncorrected one (i.i.d. or HAC) and
`se_iid` the i.i.d. Sharpe-ratio error. Three choices in that line:

- *Never narrow.* `f` is below 1 in 3-30% of samples (table below), when the
  splits happen to agree. A narrower error than the i.i.d. one has no
  justification: the correction exists to add the between-split dependence,
  not to remove row-level noise the split means average away.
- *Larger of HAC and corrected i.i.d., not their product.* The split means
  already vary with any serial dependence in the returns, so multiplying the
  HAC error by `f` would count it twice.
- *Nominal `k / (N - k)`.* Purging and the embargo make the training sets
  smaller than `(N - k) / N * T`; using the actual sizes changed no pass rate
  in the table by more than 1 point (prototype, 1,000 samples), and the paths
  do not record them.

`benchmarks/cpcv_correction.py`, 1,000 samples per row, share of samples where
`cpcv_psr` passes (PSR >= 0.95). Models as in the grading table above; *sign
of mean* goes long or short by the sign of the mean training label and learns
nothing else:

| model | beta | uncorrected | Nadeau-Bengio | median `f` | `f` < 1 |
|---|---:|---:|---:|---:|---:|
| linear, N = 8, k = 2 | 0 | 6.2% | 3.3% | 1.31 | 10% |
| linear, N = 6, k = 2 | 0 | 5.6% | 3.1% | 1.44 | 9% |
| linear, N = 10, k = 3 | 0 | 6.2% | 2.7% | 1.44 | 3% |
| sign of mean, N = 8, k = 2 | 0 | 10.1% | 7.9% | 1.18 | 30% |
| nearest neighbour, purged | 0 | 6.0% | 3.8% | 1.14 | 27% |
| linear, N = 8, k = 2 | 0.0001 | 17.6% | 12.3% | 1.27 | 16% |
| linear, N = 8, k = 2 | 0.0002 | 53.1% | 42.6% | 1.18 | 25% |
| linear, N = 8, k = 2 | 0.0004 | 97.5% | 94.5% | 1.14 | 30% |
| linear, N = 10, k = 3 | 0.0002 | 52.6% | 43.0% | 1.21 | 17% |

On the models that fit something, the correction overshoots: the null pass
rate falls from 6% to 3-4%, below the nominal 5%, and about 10 points of
power go at a perfect-sign Sharpe ratio of 0.8. The overshoot is the
approximation `rho = n_test / n`, which describes a model that is sensitive
to every training row; the bias is the price of an estimate that needs no
refitting. On *sign of mean* it falls short (10.1% to 7.9%). That model's
score on group `g` is the sign of the other groups' mean times the mean of
`g`, so scores of different groups are correlated through the signs while
each split mean varies little; the split means do not see the dependence.
Bengio and Grandvalet (2004) say no estimator sees all of it.

It stays opt-in for those reasons: it trades a 1-point excess in size for a
1-2-point deficit and lost power on the models measured, and it needs the
split assignment, which a matrix of saved paths (and so the command line)
does not have. Use it when a false pass costs more than a missed edge.

**Rejected.**

- *Deflate the best path* with the DSR over `phi` trials, as first planned. The
  paths are not independent trials (the median pairwise correlation of the
  paths was 0.62 at `beta = 0` and 0.80 at `beta = 0.0002` above), so `phi`
  overstates the number of trials, and the best path is a statement
  about one lucky recombination rather than about the model.
- *Mean path Sharpe ratio with the spread across paths as its error.* The
  spread is not a standard error (the limitation below) and goes to zero for a
  stable model, so it would pass any stable model with a positive mean.
- *Grade only the share of losing paths.* As above, it passes 21-23% of
  no-edge models outright.

The section does not deflate for a search over models: if several models or
hyper-parameter settings were cross-validated and the best one kept, pass each
candidate's ensemble returns as `trials` as well, and the overfitting section
applies the DSR and PBO to that search.

### Alternatives considered

- **Walk-forward only.** One path, so one Sharpe ratio with no idea of its
  spread, and early data is never tested. CPCV keeps the purge and gives `phi`
  paths; walk-forward remains the right check when the model must never see
  the future at all (CPCV trains on groups after the test set).
- **Shuffled k-fold.** Every test row has training neighbours on both sides,
  which maximises the leak above; purging a shuffled split can remove most of
  the data.
- **Embargo as a fraction of `T`.** The book's `pct_embargo`. A row count was
  chosen because the embargo should match a feature look-back, which is in rows.
- **A `cross_val_predict`-style driver that fits the model itself.** It would
  have to know how the model turns predictions into returns. The splitter
  follows the scikit-learn protocol instead (`split`, `get_n_splits`), so it
  works with `cross_validate` and `GridSearchCV`, and `paths` takes the
  per-split test returns from whatever loop the caller runs.

### Limitations

- The paths share training data, so their Sharpe ratios are positively
  correlated: `sharpe_std` is the spread across paths, not a standard error of
  `mean_sharpe`.
- The ensemble PSR's error is i.i.d. or HAC by default and ignores shared
  training data (null pass rate about 6%); the opt-in Nadeau-Bengio
  correction overshoots on fitted models (3-4%) and misses part of the
  dependence for a model that only learns a direction (8%).
- Groups are cut by row count, one row per bar. Panel data with several rows per
  timestamp must be sorted by time and may have a timestamp split across two
  groups; pass `label_end` so the purge still sees the overlap, or aggregate to
  one row per bar.
- Training on groups after the test set is only harmless if the data-generating
  process is stationary enough that the future does not teach the model about
  the past (for example, a regime the model can only learn about later).
- Purging assumes the label span is the only path from test to training data.
  Features with longer look-backs than `embargo` still leak.

## 12. pandas accessor (`accessor.py`)

### Opt-in registration

`import backtest_audit.accessor` registers `df.audit` and `s.audit`; importing
the package does not. pandas stays an optional dependency, the top-level
import stays at NumPy and SciPy (pandas adds about 0.2 s to a 0.6 s import),
and a user who never asked for an accessor gets nothing added to their
DataFrames. Registering
whenever pandas happens to be importable was the alternative; it makes the
accessor appear or vanish depending on what else is installed, which is worse
than one explicit import.

### Labels, not new statistics

Every method forwards to the functional API on `to_numpy()` and attaches the
column labels to the result, so there is one implementation of each statistic
and the tests compare the accessor with it for equality. The accessor adds
three things only: labelled Series and DataFrames for per-configuration
results, `selected=` by label (`get_loc`, which rejects duplicate labels rather
than picking one), and an inferred `periods_per_year`. Result objects with
array fields (`PBOResult.selected`, `OverfittingAudit.selected`) keep column
positions; translating them would mean a second set of result classes.

### Missing values raise

A DataFrame of strategy returns usually has NaN at the start (warm-up of a
look-back) or where a configuration was not trading. Dropping rows would
silently change `T`, and with it every standard error, PSR, DSR and the CSCV
blocks; dropping per column would give each configuration a different `T` and
break the matrix the PBO and the haircut need. The accessor raises like the
functional API and names up to five offending columns. Nullable dtypes
(`Float64`) are converted with `pd.NA` as NaN so they raise the same way.

### Inferring periods per year

`periods_per_year` only annualises Sharpe ratios for display (section 1), but a
wrong value makes the printed numbers wrong by a factor of 2 or more, so the
accessor reads it off a `DatetimeIndex` when not given. `pandas.infer_freq` was
the first choice and is unusable here: it returns `None` for a trading calendar
because holidays break the regular spacing. The estimate is instead

```
k_hat = (n - 1) / ((t_last - t_first) / 365.25 days)
```

the number of intervals per year of span, which a few missing bars move by
well under 1%. `k_hat` is snapped to the nearest of 252, 365, 52, 12, 4 and 1
when within 5%. The tolerance is set by the business-day calendar without
holidays (`pd.bdate_range`): 260.9 bars a year, 3.5% above 252, should read as
daily trading data. Trading days with holidays give 250-253 and calendar days
365.25; the nearest other conventional value is never within 5%. Intraday
bars match none and are returned unrounded (e.g. about 3,400 for 30-minute
bars on business days), because there is no convention to snap to: 6.5 hours of
equities and 24 hours of crypto differ by a factor of 3.7. Without a
`DatetimeIndex` the default of 252 applies, as in the functional API.

## 13. Known limitations (all stages)

- The closed-form inference (PSR, MinTRL, DSR, haircuts) assumes i.i.d.
  returns. Autocorrelated returns (e.g. from overlapping holding periods)
  understate the Sharpe-ratio standard error. `audit_overfitting` measures by
  how much and warns (section 5, "Serial-dependence check"); the DSR, MinTRL
  and haircut grades use the HAC error only with `standard_error="hac"`.
- At large per-period Sharpe ratios, slowly decaying autocorrelation in
  squared returns (GARCH) leaves every standard error here too small; the
  opt-in Newey-West bandwidth closes a third to a half of the gap at
  `T >= 1,000`, and the audit does not use it yet (section 2, "Studentized interval").
- DSR and the haircut need an honest count of trials; the library cannot know
  how many were run. With every configuration in the matrix,
  `effective_number_of_trials` accounts for their correlation in the DSR, not
  in the haircut (section 2, "Correlated trials").
- The CLI reads a first column of numeric bar numbers with a header as data,
  not labels. Write such files without the column, or with an unnamed one.
- CSCV ties trials whose Sharpe ratios differ by at most `tie_tolerance`
  (`1e-9`), anchored at the IS maximum and at the winner's OOS value. Inputs
  with per-period Sharpe ratios far above 1, or more than about `10^5`
  observations with heavy cancellation, may need a larger value (section 3,
  "Tie tolerance").
- CSCV detects a constant half only when values are exactly equal; a rate
  that differs in the last bit between blocks counts as a tiny real variance
  and a very large Sharpe ratio (section 3, "Constant halves").
- CPCV paths share training data, so the spread of their Sharpe ratios is not
  a standard error, and the ensemble PSR passes about 6% of models without an
  edge; the opt-in Nadeau-Bengio correction brings that to 3-4% but not for
  every model. Groups are cut by row count, one row per bar (section 11).
- The perturbation test multiplies every numeric column, including columns
  where scaling is meaningless (dummy variables, IDs). Users should pass only
  the market data the pipeline reads.

## References

- Akaike, H. (1974). A New Look at the Statistical Model Identification.
  *IEEE Transactions on Automatic Control* 19(6).
- Almgren, R. and Chriss, N. (2001). Optimal Execution of Portfolio
  Transactions. *Journal of Risk* 3(2).
- Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005). Direct Estimation of
  Equity Market Impact. *Risk* 18(7).
- Andrews, D. W. K. (1991). Heteroskedasticity and Autocorrelation Consistent
  Covariance Matrix Estimation. *Econometrica* 59(3).
- Andrews, D. W. K. and Monahan, J. C. (1992). An Improved Heteroskedasticity
  and Autocorrelation Consistent Covariance Matrix Estimator. *Econometrica*
  60(4).
- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient
  Frontier. *Journal of Risk* 15(2).
- Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting and Non-Normality.
  *Journal of Portfolio Management* 40(5).
- Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2017). The
  Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Bengio, Y. and Grandvalet, Y. (2004). No Unbiased Estimator of the Variance
  of K-Fold Cross-Validation. *Journal of Machine Learning Research* 5.
- Benjamini, Y. and Yekutieli, D. (2001). The Control of the False Discovery
  Rate in Multiple Testing under Dependency. *Annals of Statistics* 29(4).
- Bouchaud, J.-P., Gefen, Y., Potters, M. and Wyart, M. (2004). Fluctuations
  and Response in Financial Markets: The Subtle Nature of 'Random' Price
  Changes. *Quantitative Finance* 4(2).
- Bouchaud, J.-P., Bonart, J., Donier, J. and Gould, M. (2018). *Trades,
  Quotes and Prices: Financial Markets Under the Microscope*. Cambridge
  University Press.
- Brockwell, P. J. and Davis, R. A. (1991). *Time Series: Theory and
  Methods*, 2nd ed. Springer.
- Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their
  Application*. Cambridge University Press.
- Gatheral, J. (2010). No-Dynamic-Arbitrage and Market Impact. *Quantitative
  Finance* 10(7).
- Gotze, F. and Kunsch, H. R. (1996). Second-Order Correctness of the
  Blockwise Bootstrap for Stationary Observations. *Annals of Statistics* 24(5).
- Hall, P. (1988). On Symmetric Bootstrap Confidence Intervals. *Journal of the
  Royal Statistical Society, Series B* 50(1).
- Harter, H. L. (1961). Expected Values of Normal Order Statistics.
  *Biometrika* 48(1/2).
- Hansen, P. R. (2005). A Test for Superior Predictive Ability. *Journal of
  Business & Economic Statistics* 23(4).
- Harvey, C. R. and Liu, Y. (2015). Backtesting. *Journal of Portfolio
  Management* 42(1).
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*,
  2nd ed. SIAM.
- Hoffmann, M., Rosenbaum, M. and Yoshida, N. (2013). Estimation of the
  Lead-Lag Parameter from Non-Synchronous Data. *Bernoulli* 19(2).
- Hochberg, Y. (1988). A Sharper Bonferroni Procedure for Multiple Tests of
  Significance. *Biometrika* 75(4).
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure.
  *Scandinavian Journal of Statistics* 6(2).
- Kendall, M. G. (1954). Note on Bias in the Estimation of Autocorrelation.
  *Biometrika* 41(3/4).
- Knuth, D. E. (2011). *The Art of Computer Programming, Volume 4A:
  Combinatorial Algorithms, Part 1*. Addison-Wesley. Section 7.2.1.3.
- Kruskal, J. B. (1956). On the Shortest Spanning Subtree of a Graph and the
  Traveling Salesman Problem. *Proceedings of the American Mathematical
  Society* 7(1).
- Kyle, A. S. (1985). Continuous Auctions and Insider Trading.
  *Econometrica* 53(6).
- Lahiri, S. N. (1999). Theoretical Comparisons of Block Bootstrap Methods.
  *Annals of Statistics* 27(1).
- Ledoit, O. and Wolf, M. (2008). Robust Performance Hypothesis Testing with
  the Sharpe Ratio. *Journal of Empirical Finance* 15(5).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts
  Journal* 58(4).
- Loh, W.-Y. (1987). Calibrating Confidence Coefficients. *Journal of the
  American Statistical Association* 82(397).
- Li, J. and Ji, L. (2005). Adjusting Multiple Testing in Multilocus Analyses
  Using the Eigenvalues of a Correlation Matrix. *Heredity* 95(3).
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lopez de Prado, M. (2019). A Data Science Solution to the Multiple-Testing
  Crisis in Financial Research. *Journal of Financial Data Science* 1(1).
- Lopez de Prado, M. and Lewis, M. J. (2019). Detection of False Investment
  Strategies Using Unsupervised Learning Methods. *Quantitative Finance* 19(9).
- Marriott, F. H. C. and Pope, J. A. (1954). Bias in the Estimation of
  Autocorrelations. *Biometrika* 41(3/4).
- Marcus, R., Peritz, E. and Gabriel, K. R. (1976). On Closed Testing
  Procedures with Special Reference to Ordered Analysis of Variance.
  *Biometrika* 63(3).
- Mertens, E. (2002). Comments on Variance of the IID Estimator in Lo (2002).
  Working paper, University of Basel.
- Nadeau, C. and Bengio, Y. (2003). Inference for the Generalization Error.
  *Machine Learning* 52(3), 239-281.
- Newey, W. K. and West, K. D. (1994). Automatic Lag Selection in Covariance
  Matrix Estimation. *Review of Economic Studies* 61(4).
- Nyholt, D. R. (2004). A Simple Correction for Multiple Testing for
  Single-Nucleotide Polymorphisms in Linkage Disequilibrium with Each Other.
  *American Journal of Human Genetics* 74(4).
- Obizhaeva, A. A. and Wang, J. (2013). Optimal Trading Strategy and
  Supply/Demand Dynamics. *Journal of Financial Markets* 16(1).
- Patton, A., Politis, D. N. and White, H. (2009). Correction to "Automatic
  Block-Length Selection for the Dependent Bootstrap". *Econometric Reviews*
  28(4).
- Politis, D. N. and Romano, J. P. (1992). A Circular Block-Resampling
  Procedure for Stationary Data. In LePage, R. and Billard, L. (eds.),
  *Exploring the Limits of Bootstrap*. Wiley.
- Politis, D. N. and Romano, J. P. (1994). The Stationary Bootstrap. *Journal
  of the American Statistical Association* 89(428).
- Politis, D. N. and White, H. (2004). Automatic Block-Length Selection for the
  Dependent Bootstrap. *Econometric Reviews* 23(1).
- Romano, J. P. and Wolf, M. (2005). Stepwise Multiple Testing as Formalized
  Data Snooping. *Econometrica* 73(4).
- Romano, J. P. and Wolf, M. (2016). Efficient Computation of Adjusted p-Values
  for Resampling-Based Stepdown Multiple Testing. *Statistics & Probability
  Letters* 113.
- Sarkar, S. K. (1998). Some Probability Inequalities for Ordered MTP2 Random
  Variables: A Proof of the Simes Conjecture. *Annals of Statistics* 26(2).
- Shumway, T. (1997). The Delisting Bias in CRSP Data. *Journal of Finance* 52(1).
- Sidak, Z. (1967). Rectangular Confidence Regions for the Means of
  Multivariate Normal Distributions. *Journal of the American Statistical
  Association* 62(318).
- Tjostheim, D. and Paulsen, J. (1983). Bias of Some Commonly-Used Time Series
  Estimates. *Biometrika* 70(2).
- Toth, B., Lemperiere, Y., Deremble, C., de Lataillade, J., Kockelkoren, J.
  and Bouchaud, J.-P. (2011). Anomalous Price Impact and the Critical Nature of
  Liquidity in Financial Markets. *Physical Review X* 1(2).
- Westfall, P. H. and Young, S. S. (1993). *Resampling-Based Multiple Testing:
  Examples and Methods for p-Value Adjustment*. Wiley.
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica* 68(5).
