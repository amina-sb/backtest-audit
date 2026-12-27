#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backtest_audit/cscv.hpp"

namespace {

using backtest_audit::BlockStats;
using backtest_audit::cscv_sharpe;
using backtest_audit::n_combinations;
using backtest_audit::SplitResults;
using backtest_audit::TieTolerance;

// A (T, N) return matrix, row-major, cut into contiguous blocks the way
// numpy.array_split does: the first T % S blocks get one extra row.
struct Trials {
  std::size_t n_obs;
  std::size_t n_trials;
  std::vector<double> values;

  double at(std::size_t t, std::size_t j) const { return values[t * n_trials + j]; }

  std::vector<std::size_t> block_starts(std::size_t n_blocks) const {
    std::vector<std::size_t> starts{0};
    for (std::size_t b = 0; b < n_blocks; ++b) {
      starts.push_back(starts.back() + n_obs / n_blocks + (b < n_obs % n_blocks ? 1 : 0));
    }
    return starts;
  }
};

struct Stats {
  std::vector<double> count, sum, sum_sq, min, max;
};

Stats block_stats(const Trials& m, std::size_t n_blocks) {
  const auto starts = m.block_starts(n_blocks);
  const std::size_t size = n_blocks * m.n_trials;
  Stats s{std::vector<double>(n_blocks), std::vector<double>(size, 0.0),
          std::vector<double>(size, 0.0),
          std::vector<double>(size, std::numeric_limits<double>::infinity()),
          std::vector<double>(size, -std::numeric_limits<double>::infinity())};
  for (std::size_t b = 0; b < n_blocks; ++b) {
    s.count[b] = static_cast<double>(starts[b + 1] - starts[b]);
    for (std::size_t t = starts[b]; t < starts[b + 1]; ++t) {
      for (std::size_t j = 0; j < m.n_trials; ++j) {
        const std::size_t i = b * m.n_trials + j;
        s.sum[i] += m.at(t, j);
        s.sum_sq[i] += m.at(t, j) * m.at(t, j);
        s.min[i] = std::min(s.min[i], m.at(t, j));
        s.max[i] = std::max(s.max[i], m.at(t, j));
      }
    }
  }
  return s;
}

struct Output {
  std::vector<double> logit, is_perf, oos_perf;
  std::vector<std::int64_t> selected;

  explicit Output(std::size_t n) : logit(n), is_perf(n), oos_perf(n), selected(n) {}

  SplitResults view() { return {logit, is_perf, oos_perf, selected}; }
};

// Runs the kernel with block minima and maxima, as the Python package does.
Output run(const Trials& m, std::size_t n_blocks, double tol = 0.0, std::size_t n_threads = 1) {
  const Stats s = block_stats(m, n_blocks);
  Output out(n_combinations(n_blocks));
  cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, n_blocks, m.n_trials, s.min, s.max}, out.view(),
              TieTolerance{tol}, n_threads);
  return out;
}

// Same without minima and maxima: only all-zero halves are detected exactly.
Output run_without_range(const Trials& m, std::size_t n_blocks) {
  const Stats s = block_stats(m, n_blocks);
  Output out(n_combinations(n_blocks));
  cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, n_blocks, m.n_trials}, out.view());
  return out;
}

// Sets trial j to `value` on rows [first, last).
void set_rows(Trials& m, std::size_t j, std::size_t first, std::size_t last, double value) {
  for (std::size_t t = first; t < last; ++t) {
    m.values[t * m.n_trials + j] = value;
  }
}

Trials random_trials(std::size_t n_obs, std::size_t n_trials, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> noise(0.0005, 0.01);
  Trials m{n_obs, n_trials, std::vector<double>(n_obs * n_trials)};
  for (double& v : m.values) {
    v = noise(rng);
  }
  return m;
}

// Two-pass Sharpe ratio of trial j over the given rows.
double direct_sharpe(const Trials& m, const std::vector<std::size_t>& rows, std::size_t j) {
  double mean = 0.0;
  for (const std::size_t t : rows) {
    mean += m.at(t, j);
  }
  mean /= static_cast<double>(rows.size());
  double ss = 0.0;
  for (const std::size_t t : rows) {
    ss += (m.at(t, j) - mean) * (m.at(t, j) - mean);
  }
  return mean / std::sqrt(ss / static_cast<double>(rows.size() - 1));
}

void each_half(std::size_t n, std::size_t k, std::size_t first, std::vector<std::size_t>& chosen,
               std::vector<std::vector<std::size_t>>& out) {
  if (chosen.size() == k) {
    out.push_back(chosen);
    return;
  }
  for (std::size_t b = first; b < n; ++b) {
    chosen.push_back(b);
    each_half(n, k, b + 1, chosen, out);
    chosen.pop_back();
  }
}

// Reference CSCV straight from the definition: rows of each half, two-pass
// Sharpe ratios, a full average-rank of the OOS row. Sharpe ratios within
// `tol` of the maximum (IS) or of the winner's (OOS) count as tied with it.
Output reference(const Trials& m, std::size_t n_blocks, double tol = 0.0) {
  const auto starts = m.block_starts(n_blocks);
  std::vector<std::vector<std::size_t>> halves;
  std::vector<std::size_t> chosen;
  each_half(n_blocks, n_blocks / 2, 0, chosen, halves);

  Output out(halves.size());
  for (std::size_t i = 0; i < halves.size(); ++i) {
    std::vector<std::size_t> is_rows, oos_rows;
    for (std::size_t b = 0; b < n_blocks; ++b) {
      auto& rows =
          std::find(halves[i].begin(), halves[i].end(), b) != halves[i].end() ? is_rows : oos_rows;
      for (std::size_t t = starts[b]; t < starts[b + 1]; ++t) {
        rows.push_back(t);
      }
    }
    std::vector<double> is_sr(m.n_trials), oos_sr(m.n_trials);
    for (std::size_t j = 0; j < m.n_trials; ++j) {
      is_sr[j] = direct_sharpe(m, is_rows, j);
      oos_sr[j] = direct_sharpe(m, oos_rows, j);
    }
    const double is_max = *std::max_element(is_sr.begin(), is_sr.end());
    const auto best = static_cast<std::size_t>(
        std::find_if(is_sr.begin(), is_sr.end(), [&](double v) { return v >= is_max - tol; }) -
        is_sr.begin());
    std::vector<double> sorted = oos_sr;
    std::sort(sorted.begin(), sorted.end());
    const double value = oos_sr[best];
    const auto lo = std::lower_bound(sorted.begin(), sorted.end(), value - tol) - sorted.begin();
    const auto hi = std::upper_bound(sorted.begin(), sorted.end(), value + tol) - sorted.begin();
    const double rank = static_cast<double>(lo + 1 + hi) / 2.0;
    const double omega = rank / (static_cast<double>(m.n_trials) + 1.0);
    out.logit[i] = std::log(omega / (1.0 - omega));
    out.is_perf[i] = is_sr[best];
    out.oos_perf[i] = oos_sr[best];
    out.selected[i] = static_cast<std::int64_t>(best);
  }
  return out;
}

TEST(NCombinations, CentralBinomialCoefficients) {
  EXPECT_EQ(n_combinations(2), 2u);
  EXPECT_EQ(n_combinations(4), 6u);
  EXPECT_EQ(n_combinations(16), 12'870u);
  EXPECT_EQ(n_combinations(20), 184'756u);
  EXPECT_EQ(n_combinations(66), 7'219'428'434'016'265'740u);  // largest that fits
}

TEST(NCombinations, RejectsOddTooSmallAndOverflowing) {
  EXPECT_THROW(n_combinations(0), std::invalid_argument);
  EXPECT_THROW(n_combinations(7), std::invalid_argument);
  EXPECT_THROW(n_combinations(68), std::invalid_argument);
}

TEST(CscvSharpe, HandWorkedTwoBlockExample) {
  // Trial 0 beats trial 1 in both halves, so it is selected and ranks first OOS
  // in both splits: w = 2 / 3, logit = log 2.
  const Trials m{4, 2, {1.0, 0.0, 3.0, 1.0, 2.0, 1.0, 4.0, 4.0}};
  const Output out = run(m, 2);
  ASSERT_EQ(out.logit.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(out.selected[i], 0);
    EXPECT_DOUBLE_EQ(out.logit[i], std::log(2.0));
  }
  EXPECT_DOUBLE_EQ(out.is_perf[0], std::sqrt(2.0));         // rows {1, 3}: mean 2, sd sqrt 2
  EXPECT_DOUBLE_EQ(out.oos_perf[0], 3.0 / std::sqrt(2.0));  // rows {2, 4}: mean 3, sd sqrt 2
  EXPECT_DOUBLE_EQ(out.is_perf[1], out.oos_perf[0]);
  EXPECT_DOUBLE_EQ(out.oos_perf[1], out.is_perf[0]);
}

TEST(CscvSharpe, MatchesDirectComputation) {
  for (const auto [n_obs, n_trials, n_blocks] :
       {std::tuple{40u, 3u, 2u}, std::tuple{97u, 7u, 6u}, std::tuple{250u, 25u, 10u}}) {
    const Trials m = random_trials(n_obs, n_trials, 1234 + n_obs);
    const Output got = run(m, n_blocks);
    const Output want = reference(m, n_blocks);
    ASSERT_EQ(got.logit.size(), want.logit.size());
    for (std::size_t i = 0; i < got.logit.size(); ++i) {
      ASSERT_EQ(got.selected[i], want.selected[i]) << "split " << i;
      EXPECT_NEAR(got.logit[i], want.logit[i], 1e-12);
      EXPECT_NEAR(got.is_perf[i], want.is_perf[i], 1e-10);
      EXPECT_NEAR(got.oos_perf[i], want.oos_perf[i], 1e-10);
    }
  }
}

// IS and OOS Sharpe ratios of each split's selected trial from block sums
// added up from scratch, in lexicographic order: what the kernel computed
// before it updated the sums incrementally.
std::pair<std::vector<double>, std::vector<double>> from_scratch_sharpe(
    const Stats& s, std::size_t n_blocks, std::size_t n_trials,
    const std::vector<std::int64_t>& selected) {
  std::vector<std::vector<std::size_t>> halves;
  std::vector<std::size_t> chosen;
  each_half(n_blocks, n_blocks / 2, 0, chosen, halves);
  const auto sharpe = [](double n, double s1, double s2) {
    const double mean = s1 / n;
    return mean / std::sqrt((s2 - n * mean * mean) / (n - 1.0));
  };
  std::vector<double> is_sr(halves.size()), oos_sr(halves.size());
  for (std::size_t i = 0; i < halves.size(); ++i) {
    const auto j = static_cast<std::size_t>(selected[i]);
    double n[2] = {0.0, 0.0}, s1[2] = {0.0, 0.0}, s2[2] = {0.0, 0.0};
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const bool is = std::find(halves[i].begin(), halves[i].end(), b) != halves[i].end();
      n[is] += s.count[b];
      s1[is] += s.sum[b * n_trials + j];
      s2[is] += s.sum_sq[b * n_trials + j];
    }
    is_sr[i] = sharpe(n[1], s1[1], s2[1]);
    oos_sr[i] = sharpe(n[0], s1[0], s2[0]);
  }
  return {is_sr, oos_sr};
}

TEST(CscvSharpe, LongUpdateChainsStayAccurate) {
  // S = 20: 184,756 splits. Round-off in the incremental updates grows with
  // the length of the chain since the last rebuild; with a rebuild every 64
  // splits the error stays below 1e-15, without one it reaches about 1e-12 on
  // this data. Absolute, not relative: near-zero Sharpe ratios differ in
  // relative terms even between two from-scratch summation orders.
  const std::size_t n_blocks = 20;
  const Trials m = random_trials(400, 8, 42);
  const Stats s = block_stats(m, n_blocks);
  Output out(n_combinations(n_blocks));
  cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, n_blocks, m.n_trials}, out.view());
  const auto [is_sr, oos_sr] = from_scratch_sharpe(s, n_blocks, m.n_trials, out.selected);
  for (std::size_t i = 0; i < is_sr.size(); ++i) {
    ASSERT_NEAR(out.is_perf[i], is_sr[i], 1e-14) << "split " << i;
    ASSERT_NEAR(out.oos_perf[i], oos_sr[i], 1e-14) << "split " << i;
  }
}

TEST(CscvSharpe, TiesSelectFirstTrialAndShareTheRank) {
  // Trials 0 and 1 are identical and profitable; trial 2 mirrors them. The IS
  // winner is trial 0, which shares ranks 2 and 3 OOS with trial 1: rank 2.5.
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> gain(0.5, 1.5);
  Trials m{24, 3, {}};
  for (std::size_t t = 0; t < m.n_obs; ++t) {
    const double v = gain(rng);
    m.values.insert(m.values.end(), {v, v, -v});
  }
  const Output out = run(m, 4);
  for (std::size_t i = 0; i < out.logit.size(); ++i) {
    EXPECT_EQ(out.selected[i], 0);
    EXPECT_DOUBLE_EQ(out.logit[i], std::log(0.625 / 0.375));
  }
}

// A tolerance far above round-off, so that many splits contain trials that
// tie only because of it, in the IS argmax and in the OOS rank alike.
TEST(CscvSharpe, MatchesDirectComputationWithATolerance) {
  const double tol = 0.02;
  for (const auto [n_obs, n_trials, n_blocks] :
       {std::tuple{97u, 7u, 6u}, std::tuple{250u, 25u, 10u}}) {
    const Trials m = random_trials(n_obs, n_trials, 99 + n_obs);
    const Output got = run(m, n_blocks, tol);
    const Output want = reference(m, n_blocks, tol);
    const Output exact = reference(m, n_blocks);
    std::size_t moved = 0;
    for (std::size_t i = 0; i < got.logit.size(); ++i) {
      ASSERT_EQ(got.selected[i], want.selected[i]) << "split " << i;
      EXPECT_NEAR(got.logit[i], want.logit[i], 1e-12);
      EXPECT_NEAR(got.is_perf[i], want.is_perf[i], 1e-10);
      EXPECT_NEAR(got.oos_perf[i], want.oos_perf[i], 1e-10);
      moved += static_cast<std::size_t>(got.selected[i] != exact.selected[i] ||
                                        got.logit[i] != exact.logit[i]);
    }
    EXPECT_GT(moved, got.logit.size() / 10) << "the tolerance should change many splits";
  }
}

// A copy scaled by 1.5 has the same Sharpe ratio as the original, but the
// computed values differ in the last bits. With a tolerance it must behave
// exactly like an identical copy: same winners, same shared OOS ranks.
TEST(CscvSharpe, RescaledCopyTiesLikeAnIdenticalCopy) {
  Trials rescaled = random_trials(600, 5, 21);
  Trials identical = rescaled;
  for (std::size_t t = 0; t < rescaled.n_obs; ++t) {
    const double v = rescaled.values[t * rescaled.n_trials];
    rescaled.values[t * rescaled.n_trials + 1] = 1.5 * v;
    identical.values[t * identical.n_trials + 1] = v;
  }
  const Output got = run(rescaled, 12, 1e-9);
  const Output want = run(identical, 12, 1e-9);
  for (std::size_t i = 0; i < got.logit.size(); ++i) {
    ASSERT_EQ(got.selected[i], want.selected[i]) << "split " << i;
    ASSERT_EQ(got.logit[i], want.logit[i]) << "split " << i;
  }
}

TEST(CscvSharpe, RejectsNegativeOrNonFiniteTolerance) {
  const Trials m = random_trials(20, 3, 5);
  EXPECT_THROW(run(m, 4, -1e-9), std::invalid_argument);
  EXPECT_THROW(run(m, 4, std::numeric_limits<double>::infinity()), std::invalid_argument);
  EXPECT_THROW(run(m, 4, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(CscvSharpe, ZeroVarianceIsAnError) {
  Trials m = random_trials(20, 3, 3);
  for (std::size_t t = 0; t < m.n_obs; ++t) {
    m.values[t * m.n_trials + 1] = 0.001;
  }
  EXPECT_THROW(run(m, 4), std::domain_error);
}

TEST(CscvSharpe, FlatHalfIsAnErrorWhateverTheUpdateRoundOff) {
  // A trial that does not trade on blocks 3-8 of 12 has zero variance when
  // those blocks form one half. Its IS sums there come from block swaps, which
  // need not cancel to exactly zero, so the check cannot rely on them. The
  // sums of squares alone identify all-zero blocks.
  for (std::uint64_t seed = 0; seed < 20; ++seed) {
    Trials m = random_trials(120, 4, seed);
    set_rows(m, 2, 30, 90, 0.0);
    EXPECT_THROW(run(m, 12), std::domain_error) << "seed " << seed;
    EXPECT_THROW(run_without_range(m, 12), std::domain_error) << "seed " << seed;
  }
}

TEST(CscvSharpe, HalfConstantAtANonZeroValueIsAnError) {
  // A fixed rate on blocks 3-8 of 12: the variance from the sums is round-off
  // of either sign, and without minima and maxima the kernel returned Sharpe
  // ratios near 1e7 for 11 of 20 seeds at 0.1.
  for (const double value : {0.003, -0.0007, 0.1, 1.0 / 3.0}) {
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
      Trials m = random_trials(120, 4, seed);
      set_rows(m, 2, 30, 90, value);
      for (const std::size_t n_threads : {1u, 4u}) {
        EXPECT_THROW(run(m, 12, 0.0, n_threads), std::domain_error)
            << value << ", seed " << seed << ", " << n_threads << " threads";
      }
    }
  }
}

TEST(CscvSharpe, HalvesMixingConstantValuesMatchTheReference) {
  // Constant on every block at three values in rotation, and on 5 of 12
  // blocks at one value: no half is constant, so the results are the
  // reference's.
  Trials m = random_trials(120, 4, 5);
  for (std::size_t b = 0; b < 12; ++b) {
    set_rows(m, 1, 10 * b, 10 * (b + 1), 0.001 * static_cast<double>(b % 3));
  }
  set_rows(m, 3, 0, 50, 0.002);
  const Output got = run(m, 12);
  const Output want = reference(m, 12);
  for (std::size_t i = 0; i < got.logit.size(); ++i) {
    ASSERT_EQ(got.selected[i], want.selected[i]) << "split " << i;
    ASSERT_NEAR(got.is_perf[i], want.is_perf[i], 1e-9) << "split " << i;
    ASSERT_NEAR(got.oos_perf[i], want.oos_perf[i], 1e-9) << "split " << i;
  }
}

TEST(CscvSharpe, TwoConstantGroupsOfHalfTheBlocksAreAnError) {
  // 6 blocks at one value and 6 at another: the split with the first six IS
  // is constant on both sides, whichever group the kernel marks.
  for (const auto& [first, second] : {std::pair{0.002, -0.001}, std::pair{-0.001, 0.002}}) {
    Trials m = random_trials(120, 3, 2);
    set_rows(m, 0, 0, 60, first);
    set_rows(m, 0, 60, 120, second);
    EXPECT_THROW(run(m, 12), std::domain_error) << first << ", " << second;
  }
}

TEST(CscvSharpe, ThreadCountDoesNotChangeResults) {
  // Every range starts where a single pass rebuilds its sums, so each split is
  // computed with the same operations: the outputs agree bit for bit. 0 asks
  // for one thread per hardware thread; 64 is more than S = 12 has ranges.
  const Trials m = random_trials(1'003, 9, 11);
  for (const std::size_t n_blocks : {2u, 8u, 12u, 16u}) {
    for (const double tol : {0.0, 1e-9}) {
      const Output single = run(m, n_blocks, tol);
      for (const std::size_t n_threads : {2u, 3u, 5u, 8u, 64u, 0u}) {
        const Output multi = run(m, n_blocks, tol, n_threads);
        EXPECT_EQ(multi.logit, single.logit) << n_blocks << " blocks, " << n_threads;
        EXPECT_EQ(multi.is_perf, single.is_perf) << n_blocks << " blocks, " << n_threads;
        EXPECT_EQ(multi.oos_perf, single.oos_perf) << n_blocks << " blocks, " << n_threads;
        EXPECT_EQ(multi.selected, single.selected) << n_blocks << " blocks, " << n_threads;
      }
    }
  }
}

TEST(CscvSharpe, ZeroVarianceIsAnErrorOnAnyThread) {
  // Trial 1 is flat on blocks 3-8 of 12, so only the two splits with exactly
  // those blocks on one side fail, wherever they fall among the ranges.
  Trials m = random_trials(120, 3, 3);
  for (std::size_t t = 30; t < 90; ++t) {
    m.values[t * m.n_trials + 1] = 0.0;
  }
  for (std::size_t n_threads = 1; n_threads <= 8; ++n_threads) {
    EXPECT_THROW(run(m, 12, 0.0, n_threads), std::domain_error) << n_threads << " threads";
  }
}

TEST(CscvSharpe, RejectsInconsistentSizes) {
  const Trials m = random_trials(20, 3, 5);
  const Stats s = block_stats(m, 4);
  Output out(n_combinations(4));
  EXPECT_THROW(cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, 4, 4}, out.view()),
               std::invalid_argument);
  Output short_out(n_combinations(4) - 1);
  EXPECT_THROW(cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, 4, 3}, short_out.view()),
               std::invalid_argument);
  EXPECT_THROW(cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, 3, 3}, out.view()),
               std::invalid_argument);
  const std::vector<double> short_min(s.min.begin(), s.min.end() - 1);
  EXPECT_THROW(
      cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, 4, 3, short_min, s.max}, out.view()),
      std::invalid_argument);
  EXPECT_THROW(cscv_sharpe(BlockStats{s.count, s.sum, s.sum_sq, 4, 3, s.min, {}}, out.view()),
               std::invalid_argument);
}

}  // namespace
