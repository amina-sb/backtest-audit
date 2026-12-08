"""backtest-audit: audit quantitative backtests before you trust them.

The package is organised by audit stage:

* :mod:`backtest_audit.stats` - return-series descriptive statistics used by
  every other module (Sharpe ratio, higher moments, annualisation).
"""

from backtest_audit.stats import (
    ReturnMoments,
    annualize_sharpe,
    deannualize_sharpe,
    return_moments,
    sharpe_ratio,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "ReturnMoments",
    "__version__",
    "annualize_sharpe",
    "deannualize_sharpe",
    "return_moments",
    "sharpe_ratio",
]
