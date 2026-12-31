"""backtest-audit: audit quantitative backtests before you trust them.

The package is organised by audit stage:

* :mod:`backtest_audit.stats` - return-series descriptive statistics used by
  every other module (Sharpe ratio, higher moments, annualisation).
* :mod:`backtest_audit.sharpe` - inference on Sharpe ratios: probabilistic and
  deflated Sharpe ratio, minimum track record length.
* :mod:`backtest_audit.bootstrap` - block bootstrap for serially dependent
  returns: block-length selection and Sharpe-ratio confidence intervals.
* :mod:`backtest_audit.hac` - HAC (long-run variance) standard errors, including
  the Sharpe ratio's, and the long-run correlation of several return series.
* :mod:`backtest_audit.trials` - effective number of trials for correlated
  configurations.
* :mod:`backtest_audit.pbo` - probability of backtest overfitting (CSCV).
* :mod:`backtest_audit.cpcv` - combinatorial purged cross-validation of a
  model: purged and embargoed splits, and the backtest paths they recombine into.
* :mod:`backtest_audit.haircut` - multiple-testing Sharpe-ratio haircuts.
* :mod:`backtest_audit.haircut_bootstrap` - bootstrap max-T haircuts from the
  return matrix, for fat tails and serial dependence.
* :mod:`backtest_audit.leakage` - look-ahead detection for signal pipelines.
* :mod:`backtest_audit.survivorship` - survivorship-bias hints for asset universes.
* :mod:`backtest_audit.costs` - turnover and transaction-cost sensitivity.
* :mod:`backtest_audit.slippage` - size-dependent costs (spread, market impact)
  and strategy capacity.
* :mod:`backtest_audit.overfitting` - :func:`audit_overfitting`, one graded
  audit of a strategy search.
* :mod:`backtest_audit.report` - :func:`audit_backtest`, a graded report card
  across every stage, rendered by :mod:`backtest_audit.render` as Markdown or
  HTML.
* :mod:`backtest_audit.cli` - the ``backtest-audit`` command, reading files
  through :mod:`backtest_audit.readers`.
"""

from backtest_audit.bootstrap import (
    BlockLengthCalibration,
    SharpeInterval,
    calibrated_block_length,
    circular_block_bootstrap_indices,
    optimal_block_length,
    sharpe_confidence_interval,
    stationary_bootstrap_indices,
)
from backtest_audit.costs import CostSensitivity, cost_sensitivity, turnover
from backtest_audit.cpcv import CombinatorialPurgedCV, CPCVPaths, CPCVSplit
from backtest_audit.hac import (
    lead_lag_offsets,
    long_run_correlation,
    long_run_variance,
    multivariate_bandwidth,
    newey_west_bandwidth,
    sharpe_hac_standard_error,
)
from backtest_audit.haircut import (
    HaircutResult,
    adjust_pvalues,
    haircut_sharpe_ratios,
    maxt_adjusted_pvalues,
    sharpe_pvalues,
)
from backtest_audit.haircut_bootstrap import (
    bootstrap_haircut_sharpe_ratios,
    bootstrap_maxt_adjusted_pvalues,
)
from backtest_audit.leakage import (
    DelayProfile,
    LeakageViolation,
    PerturbationResult,
    future_perturbation_test,
    signal_delay_profile,
)
from backtest_audit.overfitting import (
    Check,
    OverfittingAudit,
    Thresholds,
    audit_overfitting,
)
from backtest_audit.pbo import PBOResult, probability_of_backtest_overfitting
from backtest_audit.report import (
    AuditReport,
    CPCVAudit,
    ReportThresholds,
    Section,
    audit_backtest,
)
from backtest_audit.sharpe import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_effective,
    deflated_sharpe_ratio_from_trials,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_standard_error,
)
from backtest_audit.slippage import (
    CapacityCurve,
    CapacityUncertainty,
    ImpactSensitivity,
    SlippageModel,
    capacity_curve,
    capacity_uncertainty,
)
from backtest_audit.stats import (
    ReturnMoments,
    annualize_sharpe,
    deannualize_sharpe,
    return_moments,
    sharpe_ratio,
)
from backtest_audit.survivorship import (
    SurvivorshipReport,
    UniverseHint,
    survivorship_hints,
)
from backtest_audit.trials import (
    EffectiveTrials,
    effective_number_of_trials,
    expected_max_normal,
)

__version__ = "0.10.0"

__all__ = [
    "AuditReport",
    "BlockLengthCalibration",
    "CPCVAudit",
    "CPCVPaths",
    "CPCVSplit",
    "CapacityCurve",
    "CapacityUncertainty",
    "Check",
    "CombinatorialPurgedCV",
    "CostSensitivity",
    "DeflatedSharpeResult",
    "DelayProfile",
    "EffectiveTrials",
    "HaircutResult",
    "ImpactSensitivity",
    "LeakageViolation",
    "OverfittingAudit",
    "PBOResult",
    "PerturbationResult",
    "ReportThresholds",
    "ReturnMoments",
    "Section",
    "SharpeInterval",
    "SlippageModel",
    "SurvivorshipReport",
    "Thresholds",
    "UniverseHint",
    "__version__",
    "adjust_pvalues",
    "annualize_sharpe",
    "audit_backtest",
    "audit_overfitting",
    "bootstrap_haircut_sharpe_ratios",
    "bootstrap_maxt_adjusted_pvalues",
    "calibrated_block_length",
    "capacity_curve",
    "capacity_uncertainty",
    "circular_block_bootstrap_indices",
    "cost_sensitivity",
    "deannualize_sharpe",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_effective",
    "deflated_sharpe_ratio_from_trials",
    "effective_number_of_trials",
    "expected_max_normal",
    "expected_max_sharpe",
    "future_perturbation_test",
    "haircut_sharpe_ratios",
    "lead_lag_offsets",
    "long_run_correlation",
    "long_run_variance",
    "maxt_adjusted_pvalues",
    "min_track_record_length",
    "multivariate_bandwidth",
    "newey_west_bandwidth",
    "optimal_block_length",
    "probabilistic_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "return_moments",
    "sharpe_confidence_interval",
    "sharpe_hac_standard_error",
    "sharpe_pvalues",
    "sharpe_ratio",
    "sharpe_standard_error",
    "signal_delay_profile",
    "stationary_bootstrap_indices",
    "survivorship_hints",
    "turnover",
]
