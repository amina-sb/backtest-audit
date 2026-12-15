#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "backtest_audit/sharpe_sums.hpp"

namespace {

using backtest_audit::order_key_from_sharpe;
using backtest_audit::sharpe_from_order_key;
using backtest_audit::sharpe_from_sums;
using backtest_audit::sharpe_order_key;

struct Sums {
  double n, s1, s2;
};

Sums sums_of(const std::vector<double>& x) {
  Sums s{static_cast<double>(x.size()), 0.0, 0.0};
  for (const double v : x) {
    s.s1 += v;
    s.s2 += v * v;
  }
  return s;
}

int sign(double v) { return (v > 0.0) - (v < 0.0); }

TEST(SharpeFromSums, MatchesTwoPassFormula) {
  const std::vector<double> x{0.01, -0.02, 0.015, 0.003, -0.004, 0.02};
  double mean = 0.0;
  for (const double v : x) mean += v;
  mean /= static_cast<double>(x.size());
  double ss = 0.0;
  for (const double v : x) ss += (v - mean) * (v - mean);
  const double expected = mean / std::sqrt(ss / static_cast<double>(x.size() - 1));
  const Sums s = sums_of(x);
  EXPECT_NEAR(sharpe_from_sums(s.n, s.s1, s.s2), expected, 1e-14);
}

TEST(SharpeOrderKey, IsSignedSquaredSharpeOverNMinusOne) {
  const Sums s = sums_of({0.01, -0.02, 0.015, 0.003, -0.004, 0.02});
  const double sr = sharpe_from_sums(s.n, s.s1, s.s2);
  EXPECT_NEAR(sharpe_order_key(s.n, s.s1, s.s2), sr * std::abs(sr) / (s.n - 1.0), 1e-15);
  const Sums neg = sums_of({-0.01, 0.02, -0.015, -0.003, 0.004, -0.02});
  EXPECT_LT(sharpe_order_key(neg.n, neg.s1, neg.s2), 0.0);
}

// Pairs of return series with the same length, Sharpe ratios spread around
// zero: the key must order every pair like the Sharpe ratio unless the two
// computed Sharpe ratios are within a few ulps of each other.
TEST(SharpeOrderKey, OrdersLikeSharpeRatioOutsideLastBitNearTies) {
  std::mt19937_64 rng(11);
  std::normal_distribution<double> noise(0.0, 0.01);
  std::uniform_real_distribution<double> drift(-0.003, 0.003);
  std::uniform_int_distribution<int> length(4, 300);
  constexpr double kUlps = 8.0;
  int compared = 0;
  for (int pair = 0; pair < 20000; ++pair) {
    const auto n = static_cast<std::size_t>(length(rng));
    std::vector<double> a(n), b(n);
    const double mu_a = drift(rng);
    const double mu_b = drift(rng);
    for (std::size_t t = 0; t < n; ++t) {
      a[t] = mu_a + noise(rng);
      b[t] = mu_b + noise(rng);
    }
    const Sums sa = sums_of(a);
    const Sums sb = sums_of(b);
    const double sr_a = sharpe_from_sums(sa.n, sa.s1, sa.s2);
    const double sr_b = sharpe_from_sums(sb.n, sb.s1, sb.s2);
    const double tol =
        kUlps * std::numeric_limits<double>::epsilon() * std::max(std::abs(sr_a), std::abs(sr_b));
    if (std::abs(sr_a - sr_b) <= tol) continue;
    ++compared;
    const double key_a = sharpe_order_key(sa.n, sa.s1, sa.s2);
    const double key_b = sharpe_order_key(sb.n, sb.s1, sb.s2);
    ASSERT_EQ(sign(key_a - key_b), sign(sr_a - sr_b)) << "pair " << pair << ", n = " << n;
  }
  EXPECT_GT(compared, 19900);
}

TEST(SharpeOrderKey, IdenticalInputsGiveIdenticalKeys) {
  const Sums s = sums_of({0.004, -0.001, 0.007, 0.002});
  EXPECT_EQ(sharpe_order_key(s.n, s.s1, s.s2), sharpe_order_key(s.n, s.s1, s.s2));
  // Scaling by a power of two is exact, so a 2x copy ties exactly as well.
  EXPECT_EQ(sharpe_order_key(s.n, 2.0 * s.s1, 4.0 * s.s2), sharpe_order_key(s.n, s.s1, s.s2));
}

TEST(SharpeOrderKey, NotFiniteForZeroVarianceLikeSharpeRatio) {
  const Sums flat = sums_of({0.001, 0.001, 0.001, 0.001, 0.001});
  EXPECT_EQ(std::isfinite(sharpe_order_key(flat.n, flat.s1, flat.s2)),
            std::isfinite(sharpe_from_sums(flat.n, flat.s1, flat.s2)));
  EXPECT_FALSE(std::isfinite(sharpe_order_key(4.0, 0.0, 0.0)));
  EXPECT_FALSE(std::isfinite(sharpe_from_sums(4.0, 0.0, 0.0)));
}

TEST(SharpeFromOrderKey, InvertsTheKey) {
  for (const auto& x : {std::vector<double>{0.01, -0.02, 0.015, 0.003, -0.004, 0.02},
                        std::vector<double>{-0.01, 0.02, -0.015, -0.003, 0.004, -0.02},
                        std::vector<double>{0.5, 0.7, 0.6, 0.55, 0.65}}) {
    const Sums s = sums_of(x);
    const double sr = sharpe_from_sums(s.n, s.s1, s.s2);
    const double key = sharpe_order_key(s.n, s.s1, s.s2);
    EXPECT_NEAR(sharpe_from_order_key(s.n, key), sr, 1e-14 * std::max(1.0, std::abs(sr)));
    EXPECT_NEAR(order_key_from_sharpe(s.n, sr), key, 1e-14 * std::max(1.0, std::abs(key)));
  }
  EXPECT_EQ(sharpe_from_order_key(10.0, 0.0), 0.0);
  EXPECT_EQ(order_key_from_sharpe(10.0, 0.0), 0.0);
}

TEST(OrderKeyFromSharpe, IsIncreasing) {
  double previous = order_key_from_sharpe(50.0, -3.0);
  for (double sr = -2.99; sr <= 3.0; sr += 0.01) {
    const double key = order_key_from_sharpe(50.0, sr);
    EXPECT_GT(key, previous) << "sr = " << sr;
    previous = key;
  }
}

}  // namespace
