# Roadmap

`backtest-audit` answers one question before capital is committed:
*how much of this backtest should I believe?* The MVP is built in four stages.

Status legend: `[x]` done, `[ ]` planned.

**Next up:** Stage C - slippage models (spread-proportional, square-root market
impact) and a capacity curve (net Sharpe ratio vs capital).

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

## Stage C - Transaction-cost & slippage sensitivity

- [x] Turnover estimation from positions (`turnover`)
- [x] Sharpe / return as a function of per-trade cost (bps) and break-even cost
      (`cost_sensitivity`)
- [ ] Slippage models (fixed bps, spread-proportional, volume-participation)
- [ ] Capacity: net Sharpe ratio as a function of capital under market impact

## Stage D - Report card + CLI

- [ ] `AuditReport` aggregating stages A-C with pass/warn/fail grades
- [ ] Markdown and self-contained HTML renderers
- [ ] `backtest-audit` CLI reading CSV/Parquet returns
- [ ] End-to-end example on bundled synthetic data in the README

## Ideas (post-MVP)

- Combinatorial purged cross-validation (CPCV) helper
- Bootstrap confidence intervals for Sharpe under autocorrelation
- pandas accessor (`df.audit.pbo()`)
- Autocorrelation-adjusted Sharpe t-statistics for the haircut (Harvey & Liu)
- Effective number of trials from clustering the trial correlation matrix
