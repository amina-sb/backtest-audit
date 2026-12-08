# backtest-audit

Audit quantitative backtests before you trust them.

A backtest that looks great is usually the best of many attempts. If you tried
200 parameter combinations and kept the winner, its Sharpe ratio is biased
upward - sometimes entirely. `backtest-audit` turns the published statistics
for this problem into a small, tested Python library:

- **Overfitting** - how likely is it that the selected strategy is a fluke of
  the search? (deflated Sharpe ratio, probability of backtest overfitting,
  minimum track record length, multiple-testing haircuts)
- **Look-ahead leakage** - does the signal secretly use information from the
  future? *(planned)*
- **Cost sensitivity** - does the edge survive realistic trading costs?
  *(planned)*
- **Report card + CLI** - one command, one HTML/Markdown verdict. *(planned)*

> Status: early development. See [ROADMAP.md](ROADMAP.md) for what is done
> and what is next.

## Install

```bash
git clone https://github.com/amina-sb/backtest-audit.git
cd backtest-audit
pip install -e ".[dev]"
```

Requires Python 3.10+, NumPy and SciPy.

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

## Conventions

- Sharpe ratios are **per period and not annualised** (daily returns give a
  daily Sharpe ratio). The inference formulas are stated in these units; use
  `annualize_sharpe` only for display.
- Kurtosis is **non-excess** (Pearson): a normal distribution has kurtosis 3.

## API overview

| Function | Purpose |
| --- | --- |
| `sharpe_ratio(returns, risk_free=0.0)` | Per-period Sharpe ratio |
| `return_moments(returns)` | `T`, Sharpe ratio, skewness, kurtosis |
| `annualize_sharpe` / `deannualize_sharpe` | Unit conversion for reporting |
| `sharpe_standard_error(sr, T, skew, kurtosis)` | Standard error of the Sharpe ratio under non-normal returns |
| `probabilistic_sharpe_ratio(sr, T, benchmark=0)` | P(true SR > benchmark) - PSR |
| `min_track_record_length(sr, benchmark=0, confidence=0.95)` | Observations needed for PSR >= confidence - MinTRL |
| `expected_max_sharpe(N, var)` | Expected best Sharpe ratio of N unskilled trials |
| `deflated_sharpe_ratio(sr, T, n_trials=N, sharpe_variance=var)` | PSR against the expected maximum - DSR |
| `deflated_sharpe_ratio_from_trials(returns_matrix)` | DSR straight from a `(T, N)` matrix of trial returns |

## References

- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
  *Journal of Risk* 15(2).
- Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio
  Management* 40(5).

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

## License

MIT - see [LICENSE](LICENSE).
