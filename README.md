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

```python
import numpy as np
from backtest_audit import annualize_sharpe, return_moments

rng = np.random.default_rng(42)
daily_returns = rng.normal(loc=0.0004, scale=0.01, size=1_000)

m = return_moments(daily_returns)
print(f"T={m.n_obs}  daily SR={m.sharpe:.3f}  annual SR={annualize_sharpe(m.sharpe):.2f}")
print(f"skew={m.skew:.2f}  kurtosis={m.kurtosis:.2f}")
```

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

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

## License

MIT - see [LICENSE](LICENSE).
