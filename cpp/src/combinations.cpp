#include "backtest_audit/combinations.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace backtest_audit {

BinomialTable::BinomialTable(std::size_t n, std::size_t k) : k_(k), table_((n + 1) * (k + 1), 0) {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  for (std::size_t a = 0; a <= n; ++a) {
    table_[a * (k + 1)] = 1;
    for (std::size_t b = 1; b <= std::min(a, k); ++b) {
      const std::uint64_t x = table_[(a - 1) * (k + 1) + b - 1];
      const std::uint64_t y = b < a ? table_[(a - 1) * (k + 1) + b] : 0;
      table_[a * (k + 1) + b] = x > kMax - y ? kMax : x + y;
    }
  }
}

LexRanker::LexRanker(std::size_t n, std::size_t k) : n_(n), k_(k), binom_(n, k) {
  if (k < 1 || k > n) {
    throw std::invalid_argument("need 1 <= k <= n");
  }
  // Entries that saturate are larger than C(n, k) can be once it fits, so
  // rank() never reads them.
  if (count() == std::numeric_limits<std::uint64_t>::max()) {
    throw std::invalid_argument("C(n, k) does not fit in 64 bits");
  }
}

std::uint64_t LexRanker::rank(std::span<const std::size_t> combination) const {
  // Map each set c to its "reflection" n - 1 - c_i; lexicographic order of c is
  // reverse colexicographic order of the reflection, whose colex rank is
  // sum_i C(n - 1 - c_i, k - i) (combinatorial number system, TAOCP 7.2.1.3).
  std::uint64_t colex = 0;
  for (std::size_t i = 0; i < k_; ++i) {
    colex += binom_(n_ - 1 - combination[i], k_ - i);
  }
  return count() - 1 - colex;
}

RevolvingDoor::RevolvingDoor(std::size_t n, std::size_t k) : k_(k), c_(k + 1) {
  if (k < 1 || k >= n) {
    throw std::invalid_argument("need 1 <= k < n");
  }
  std::iota(c_.begin(), c_.begin() + static_cast<std::ptrdiff_t>(k), std::size_t{0});
  c_[k] = n;
}

RevolvingDoor::RevolvingDoor(std::size_t n, std::size_t k, std::uint64_t position)
    : RevolvingDoor(n, k) {
  const LexRanker sizes(n, k);  // checks that C(n, k) fits
  if (position >= sizes.count()) {
    throw std::invalid_argument("position must be below C(n, k)");
  }
  // The order satisfies R(m, t) = R(m - 1, t), then R(m - 1, t - 1) reversed
  // with m - 1 added to each set (TAOCP 7.2.1.3). So the largest
  // element of the set at position r of R(m, t) is the largest c with
  // C(c, t) <= r, and the rest of the set sits at position
  // C(c, t - 1) - 1 - (r - C(c, t)) of R(c, t - 1). Every coefficient read is
  // at most C(n, k), so none has saturated.
  const BinomialTable binom(n, k);
  std::uint64_t r = position;
  std::size_t bound = n;
  for (std::size_t t = k; t >= 1; --t) {
    std::size_t c = t - 1;
    while (c + 1 < bound && binom(c + 1, t) <= r) {
      ++c;
    }
    c_[t - 1] = c;
    r = binom(c, t - 1) - 1 - (r - binom(c, t));
    bound = c;
  }
}

bool RevolvingDoor::next() {
  // Knuth's c_j is c_[j - 1] here; c_[k_] is his sentinel c_{t+1} = n.
  auto& c = c_;
  // Step R3: move the smallest element when there is room.
  if (k_ % 2 == 1) {
    if (c[0] + 1 < c[1]) {
      removed_ = c[0]++;
      added_ = c[0];
      return true;
    }
  } else if (c[0] > 0) {
    removed_ = c[0]--;
    added_ = c[0];
    return true;
  }
  // Steps R4 (try to decrease c_j) and R5 (try to increase c_j), alternating.
  bool decrease = k_ % 2 == 1;
  for (std::size_t j = 2; j <= k_; ++j, decrease = !decrease) {
    if (decrease) {
      if (c[j - 1] >= j) {  // here c_j = c_{j-1} + 1
        removed_ = c[j - 1];
        added_ = j - 2;
        c[j - 1] = c[j - 2];
        c[j - 2] = j - 2;
        return true;
      }
    } else if (c[j - 1] + 1 < c[j]) {  // here c_{j-1} = j - 2
      removed_ = c[j - 2];
      added_ = c[j - 1] + 1;
      c[j - 2] = c[j - 1];
      ++c[j - 1];
      return true;
    }
  }
  return false;
}

}  // namespace backtest_audit
