// Per-period Sharpe ratio (ddof = 1) from a count n, a sum s1 and a sum of
// squares s2, and an order key that compares like it without a square root.
//
// CSCV needs the Sharpe ratio of every trial in each half only to pick the
// in-sample winner and to rank it out of sample; just two values per split are
// reported. See docs/design.md, section 3.

#pragma once

#include <cmath>

namespace backtest_audit {

// Same operations and round-off guard as _sharpe_from_sums in pbo.py. Not
// finite when the variance is zero (or rounds to below zero).
inline double sharpe_from_sums(double n, double s1, double s2) {
  const double mean = s1 / n;
  const double var = (s2 - n * mean * mean) / (n - 1.0);
  return mean / std::sqrt(var < 0.0 ? 0.0 : var);
}

// sign(SR) SR^2 / (n - 1). Strictly increasing in the Sharpe ratio for a
// fixed n, so it may only be compared between trials with the same count (as
// all trials in one half of a split are). The variance is computed as above,
// so the key is not finite when the Sharpe ratio is not, except at extremes:
// |SR| above about 1e154, or a variance below the smallest normal double.
inline double sharpe_order_key(double n, double s1, double s2) {
  const double mean = s1 / n;
  const double var = s2 - n * mean * mean;
  return mean * std::abs(mean) / (var < 0.0 ? 0.0 : var);
}

// The two directions of the map between a Sharpe ratio and its order key for
// a count n. Used to turn a tolerance on Sharpe ratios into bounds on keys, so
// ties can be resolved without a square root per trial.
inline double order_key_from_sharpe(double n, double sr) { return sr * std::abs(sr) / (n - 1.0); }

inline double sharpe_from_order_key(double n, double key) {
  return std::copysign(std::sqrt(std::abs(key) * (n - 1.0)), key);
}

}  // namespace backtest_audit
