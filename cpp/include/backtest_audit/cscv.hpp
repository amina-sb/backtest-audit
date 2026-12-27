// Combinatorially symmetric cross-validation (CSCV) for the Sharpe-ratio metric.
//
// The Python package cuts a (T, N) matrix of trial returns into S row blocks and
// reduces each block to its row count, column sums and column sums of squares.
// This kernel takes those block statistics and evaluates every one of the
// C(S, S/2) in-sample / out-of-sample splits; see docs/design.md, section 3.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace backtest_audit {

// Sufficient statistics of S row blocks of an (T, N) trial matrix. `sum` and
// `sum_sq` are row-major (S, N); `count` holds the S block lengths.
//
// `min` and `max`, also (S, N), are optional (both empty or both given). They
// let the kernel detect exactly a half in which a trial is constant at any
// value; without them only halves of all-zero blocks (sum of squares exactly
// zero) are detected.
struct BlockStats {
  std::span<const double> count;
  std::span<const double> sum;
  std::span<const double> sum_sq;
  std::size_t n_blocks = 0;
  std::size_t n_trials = 0;
  std::span<const double> min = {};
  std::span<const double> max = {};
};

// One entry per split, in the lexicographic order of the in-sample block sets
// (the order of Python's itertools.combinations(range(S), S / 2)).
struct SplitResults {
  std::span<double> logit;            // log(w / (1 - w)) of the selected trial's OOS rank
  std::span<double> is_performance;   // IS Sharpe ratio of the selected trial
  std::span<double> oos_performance;  // OOS Sharpe ratio of the selected trial
  std::span<std::int64_t> selected;   // column index of the IS winner (first on ties)
};

// Two Sharpe ratios tie when they differ by at most this much. The IS winner
// is the first trial within the tolerance of the largest IS Sharpe ratio, and
// OOS Sharpe ratios within the tolerance of the winner's share its rank.
// 0 compares exactly. See docs/design.md, section 3, "Tie tolerance".
struct TieTolerance {
  double sharpe = 0.0;
};

// C(n_blocks, n_blocks / 2). Throws std::invalid_argument if n_blocks is odd,
// below 2, or the count does not fit in 64 bits.
std::uint64_t n_combinations(std::size_t n_blocks);

// Evaluate every split, on up to n_threads threads (0: one per hardware
// thread). Each thread takes a contiguous range of the splits; the results do
// not depend on the number of threads, bit for bit. Throws
// std::invalid_argument on inconsistent sizes or a negative or non-finite
// tolerance, and std::domain_error if a trial has zero variance inside an IS
// or OOS half: a non-finite Sharpe ratio, or a half in which the trial is
// constant (see BlockStats).
void cscv_sharpe(const BlockStats& stats, const SplitResults& out, TieTolerance tol = {},
                 std::size_t n_threads = 1);

}  // namespace backtest_audit
