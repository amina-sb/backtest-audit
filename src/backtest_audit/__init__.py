"""backtest-audit: audit quantitative backtests before you trust them.

The package is organised by audit stage:

* :mod:`backtest_audit.stats` - return-series descriptive statistics used by
  every other module (Sharpe ratio, higher moments, annualisation).
* :mod:`backtest_audit.sharpe` - inference on Sharpe ratios: probabilistic and
  deflated Sharpe ratio, minimum track record length.
"""

from backtest_audit.sharpe import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_standard_error,
)
from backtest_audit.stats import (
    ReturnMoments,
    annualize_sharpe,
    deannualize_sharpe,
    return_moments,
    sharpe_ratio,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "DeflatedSharpeResult",
    "ReturnMoments",
    "__version__",
    "annualize_sharpe",
    "deannualize_sharpe",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_from_trials",
    "expected_max_sharpe",
    "min_track_record_length",
    "probabilistic_sharpe_ratio",
    "return_moments",
    "sharpe_ratio",
    "sharpe_standard_error",
]
