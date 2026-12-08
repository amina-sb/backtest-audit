# Roadmap

`backtest-audit` answers one question before capital is committed:
*how much of this backtest should I believe?* The MVP is built in four stages.

Status legend: `[x]` done, `[ ]` planned.

**Next up:** Stage B - `backtest_audit.leakage` with the shift test and the
future-perturbation test for user-supplied signal functions.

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

## Stage B - Look-ahead / leakage checks

- [ ] Shift test: re-run a signal function on lagged inputs and flag signals whose
      performance collapses (evidence of same-bar information)
- [ ] Future-perturbation test: perturb data after time t and check that signals
      at time <= t do not change
- [ ] Survivorship hints (universe that never shrinks, no delisted assets)

## Stage C - Transaction-cost & slippage sensitivity

- [ ] Turnover estimation from positions
- [ ] Sharpe / return as a function of per-trade cost (bps) and break-even cost
- [ ] Slippage models (fixed bps, spread-proportional, volume-participation)

## Stage D - Report card + CLI

- [ ] `AuditReport` aggregating stages A-C with pass/warn/fail grades
- [ ] Markdown and self-contained HTML renderers
- [ ] `backtest-audit` CLI reading CSV/Parquet returns
- [ ] End-to-end example on bundled synthetic data in the README

## Ideas (post-MVP)

- Combinatorial purged cross-validation (CPCV) helper
- Bootstrap confidence intervals for Sharpe under autocorrelation
- pandas accessor (`df.audit.pbo()`)
