#include "backtest_audit/cscv.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backtest_audit/combinations.hpp"
#include "backtest_audit/sharpe_sums.hpp"

namespace backtest_audit {
namespace {

// True if every value is finite. Kept separate from the loops that produce the
// values so those stay branch-free and vectorise.
bool all_finite(const std::vector<double>& values) {
  bool ok = true;
  for (const double v : values) {
    ok &= std::abs(v) <= std::numeric_limits<double>::max();  // false for inf and NaN
  }
  return ok;
}

// The in-sample sums are updated with one block swap per split and rebuilt
// from the blocks every kRefresh splits, which bounds the round-off a long
// chain of updates can accumulate (docs/design.md, section 3).
constexpr std::uint64_t kRefresh = 64;

constexpr const char* kZeroVariance =
    "a configuration has zero variance inside an IS/OOS split; "
    "Sharpe ratio is undefined - drop constant columns or use fewer splits";

void check_size(std::size_t actual, std::size_t expected, const char* name) {
  if (actual != expected) {
    throw std::invalid_argument(std::string(name) + " has " + std::to_string(actual) +
                                " entries, expected " + std::to_string(expected));
  }
}

// Order-key bounds of the Sharpe ratios within `tol` of the one with key
// `key`, for trials with count n. The key is increasing in the Sharpe ratio,
// so `lo <= k <= hi` holds exactly when the Sharpe ratio behind k is within
// `tol` (up to the rounding of the two conversions, a few ulps of the Sharpe
// ratio). With tol = 0 both bounds are the key itself, so no conversion
// round-off enters exact comparisons.
struct KeyBounds {
  double lo;
  double hi;
};

KeyBounds tie_bounds(double n, double key, double tol) {
  if (tol == 0.0) {
    return {key, key};
  }
  const double sr = sharpe_from_order_key(n, key);
  return {order_key_from_sharpe(n, sr - tol), order_key_from_sharpe(n, sr + tol)};
}

// Size of the largest group of blocks on which trial j is constant at one
// value. Constant means min == max, or, without minima and maxima, a sum of
// squares of exactly zero (only zeros; underflow below 1e-162 is ignored).
// S is small (C(S, S / 2) must fit in 64 bits), so O(S^2) per trial is fine.
std::size_t largest_constant_group(const BlockStats& s, std::size_t j) {
  const std::size_t n = s.n_trials;
  const bool have_range = !s.min.empty();
  auto constant = [&](std::size_t b) {
    const std::size_t i = b * n + j;
    return have_range ? s.min[i] == s.max[i] : s.sum_sq[i] == 0.0;
  };
  auto value = [&](std::size_t b) { return have_range ? s.min[b * n + j] : 0.0; };
  std::size_t largest = 0;
  for (std::size_t b = 0; b < s.n_blocks; ++b) {
    if (!constant(b)) {
      continue;
    }
    std::size_t size = 0;
    for (std::size_t c = 0; c < s.n_blocks; ++c) {
      size += static_cast<std::size_t>(constant(c) && value(c) == value(b));
    }
    largest = std::max(largest, size);
  }
  return largest;
}

// True if a trial is constant in some half. A constant half is S / 2 blocks
// constant at one value, and a trial with that many such blocks has a split
// with S / 2 of them on one side, so this is decided once, before the splits:
// the sums cannot decide it, since round-off leaves a constant half with a
// variance of either sign (docs/design.md, section 3, "Constant halves").
bool has_constant_half(const BlockStats& s) {
  for (std::size_t j = 0; j < s.n_trials; ++j) {
    if (largest_constant_group(s, j) >= s.n_blocks / 2) {
      return true;
    }
  }
  return false;
}

// Inputs shared by every range of splits.
struct Problem {
  Problem(const BlockStats& s, double tol)
      : stats(s),
        n_total(std::accumulate(s.count.begin(), s.count.end(), 0.0)),
        total_s1(s.n_trials, 0.0),
        total_s2(s.n_trials, 0.0),
        ranker(s.n_blocks, s.n_blocks / 2),
        tie_tolerance(tol) {
    for (std::size_t b = 0; b < s.n_blocks; ++b) {
      for (std::size_t j = 0; j < s.n_trials; ++j) {
        total_s1[j] += s.sum[b * s.n_trials + j];
        total_s2[j] += s.sum_sq[b * s.n_trials + j];
      }
    }
  }

  const BlockStats& stats;
  double n_total;
  std::vector<double> total_s1;
  std::vector<double> total_s2;
  LexRanker ranker;
  double tie_tolerance;
};

// Evaluate the splits at positions [begin, end) of the revolving-door order.
// The sums are rebuilt at begin and at every multiple of kRefresh, so a range
// that starts at a multiple of kRefresh computes each split with exactly the
// operations a single pass over all splits would.
void evaluate_range(const Problem& problem, const SplitResults& out, std::uint64_t begin,
                    std::uint64_t end) {
  const BlockStats& stats = problem.stats;
  const std::size_t n_trials = stats.n_trials;
  const double tol = problem.tie_tolerance;
  std::vector<double> is_s1(n_trials);
  std::vector<double> is_s2(n_trials);
  std::vector<double> is_key(n_trials);
  std::vector<double> oos_key(n_trials);
  RevolvingDoor door(stats.n_blocks, stats.n_blocks / 2, begin);
  const double rank_scale = 1.0 / (static_cast<double>(n_trials) + 1.0);
  double n_is = 0.0;

  for (std::uint64_t step = begin; step < end; ++step) {
    if (step > begin) {
      door.next();
    }
    if (step == begin || step % kRefresh == 0) {
      std::fill(is_s1.begin(), is_s1.end(), 0.0);
      std::fill(is_s2.begin(), is_s2.end(), 0.0);
      n_is = 0.0;
      for (const std::size_t b : door.current()) {
        n_is += stats.count[b];
        const double* s1 = stats.sum.data() + b * n_trials;
        const double* s2 = stats.sum_sq.data() + b * n_trials;
        for (std::size_t j = 0; j < n_trials; ++j) {
          is_s1[j] += s1[j];
          is_s2[j] += s2[j];
        }
      }
    } else {
      const std::size_t added = door.added();
      const std::size_t removed = door.removed();
      n_is += stats.count[added] - stats.count[removed];  // integers: exact
      const double* s1_in = stats.sum.data() + added * n_trials;
      const double* s1_out = stats.sum.data() + removed * n_trials;
      const double* s2_in = stats.sum_sq.data() + added * n_trials;
      const double* s2_out = stats.sum_sq.data() + removed * n_trials;
      for (std::size_t j = 0; j < n_trials; ++j) {
        is_s1[j] += s1_in[j] - s1_out[j];
        is_s2[j] += s2_in[j] - s2_out[j];
      }
    }
    const double n_oos = problem.n_total - n_is;

    for (std::size_t j = 0; j < n_trials; ++j) {
      is_key[j] = sharpe_order_key(n_is, is_s1[j], is_s2[j]);
      oos_key[j] =
          sharpe_order_key(n_oos, problem.total_s1[j] - is_s1[j], problem.total_s2[j] - is_s2[j]);
    }
    if (!all_finite(is_key) || !all_finite(oos_key)) {
      throw std::domain_error(kZeroVariance);
    }

    // First maximum, like numpy.argmax; then the first trial tied with it.
    std::size_t best = 0;
    for (std::size_t j = 1; j < n_trials; ++j) {
      if (is_key[j] > is_key[best]) {
        best = j;
      }
    }
    if (tol > 0.0) {
      const double threshold = tie_bounds(n_is, is_key[best], tol).lo;
      for (std::size_t j = 0; j < best; ++j) {
        if (is_key[j] >= threshold) {
          best = j;
          break;
        }
      }
    }

    // Average rank (1 = lowest) of the winner's OOS Sharpe ratio, ties shared.
    const KeyBounds bounds = tie_bounds(n_oos, oos_key[best], tol);
    std::size_t below = 0;
    std::size_t not_above = 0;
    for (const double v : oos_key) {
      below += static_cast<std::size_t>(v < bounds.lo);
      not_above += static_cast<std::size_t>(v <= bounds.hi);
    }
    const auto tied = static_cast<double>(not_above - below);
    const double rank = static_cast<double>(below) + (tied + 1.0) / 2.0;
    const double omega = rank * rank_scale;

    // Results go where itertools.combinations would put this half-set.
    const std::uint64_t split = problem.ranker.rank(door.current());
    out.logit[split] = std::log(omega / (1.0 - omega));
    out.is_performance[split] = sharpe_from_sums(n_is, is_s1[best], is_s2[best]);
    out.oos_performance[split] = sharpe_from_sums(n_oos, problem.total_s1[best] - is_s1[best],
                                                  problem.total_s2[best] - is_s2[best]);
    out.selected[split] = static_cast<std::int64_t>(best);
  }
}

}  // namespace

std::uint64_t n_combinations(std::size_t n_blocks) {
  if (n_blocks < 2 || n_blocks % 2 != 0) {
    throw std::invalid_argument("n_blocks must be an even integer >= 2");
  }
  const std::uint64_t k = n_blocks / 2;
  std::uint64_t c = 1;
  // After step i, c = C(n_blocks - k + i, i). i divides c * factor, so dividing
  // c by g = gcd(c, i) first leaves i / g dividing factor: the step is exact and
  // overflows only if the result itself does not fit.
  for (std::uint64_t i = 1; i <= k; ++i) {
    const std::uint64_t factor = n_blocks - k + i;
    const std::uint64_t g = std::gcd(c, i);
    const std::uint64_t lhs = c / g;
    const std::uint64_t rhs = factor / (i / g);
    if (lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
      throw std::invalid_argument("C(n_blocks, n_blocks / 2) does not fit in 64 bits");
    }
    c = lhs * rhs;
  }
  return c;
}

void cscv_sharpe(const BlockStats& stats, const SplitResults& out, TieTolerance tol,
                 std::size_t n_threads) {
  if (!(tol.sharpe >= 0.0 && tol.sharpe <= std::numeric_limits<double>::max())) {
    throw std::invalid_argument("tie tolerance must be finite and >= 0");
  }
  const std::size_t n_blocks = stats.n_blocks;
  const std::size_t n_trials = stats.n_trials;
  if (n_trials < 2) {
    throw std::invalid_argument("need at least 2 trials");
  }
  const std::uint64_t n_splits = n_combinations(n_blocks);
  check_size(stats.count.size(), n_blocks, "count");
  check_size(stats.sum.size(), n_blocks * n_trials, "sum");
  check_size(stats.sum_sq.size(), n_blocks * n_trials, "sum_sq");
  if (!stats.min.empty() || !stats.max.empty()) {
    check_size(stats.min.size(), n_blocks * n_trials, "min");
    check_size(stats.max.size(), n_blocks * n_trials, "max");
  }
  check_size(out.logit.size(), n_splits, "logit");
  check_size(out.is_performance.size(), n_splits, "is_performance");
  check_size(out.oos_performance.size(), n_splits, "oos_performance");
  check_size(out.selected.size(), n_splits, "selected");

  if (has_constant_half(stats)) {
    throw std::domain_error(kZeroVariance);
  }
  const Problem problem(stats, tol.sharpe);

  // Ranges are whole runs of kRefresh splits, so every split is computed as in
  // a single pass. Uneven run counts differ by at most one run per thread.
  const std::uint64_t n_runs = (n_splits + kRefresh - 1) / kRefresh;
  if (n_threads == 0) {
    n_threads = std::max(1u, std::thread::hardware_concurrency());
  }
  const auto n_ranges = static_cast<std::size_t>(std::min<std::uint64_t>(n_threads, n_runs));
  if (n_ranges == 1) {
    evaluate_range(problem, out, 0, n_splits);
    return;
  }
  auto range_start = [&](std::size_t i) {
    return std::min(n_splits, n_runs * i / n_ranges * kRefresh);
  };
  std::vector<std::exception_ptr> errors(n_ranges);
  auto work = [&](std::size_t i) {
    try {
      evaluate_range(problem, out, range_start(i), range_start(i + 1));
    } catch (...) {
      errors[i] = std::current_exception();
    }
  };
  {
    std::vector<std::jthread> workers;
    workers.reserve(n_ranges - 1);
    for (std::size_t i = 1; i < n_ranges; ++i) {
      workers.emplace_back(work, i);
    }
    work(0);
  }  // joins
  // The first range's error is the one a single pass would have hit first.
  for (const std::exception_ptr& error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

}  // namespace backtest_audit
