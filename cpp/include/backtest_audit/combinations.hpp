// k-subsets of {0, ..., n - 1}: lexicographic ranks and revolving-door order.
//
// CSCV evaluates every half-set of S blocks. Visiting them in revolving-door
// order changes one block per step, which lets the kernel update its in-sample
// sums instead of rebuilding them; ranking each set in lexicographic order puts
// its results where itertools.combinations would. See docs/design.md, section 3.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace backtest_audit {

// Position of an ascending k-subset of {0, ..., n - 1} in lexicographic order,
// from binomial coefficients up to C(n, k). O(k) per call.
class LexRanker {
 public:
  // Throws std::invalid_argument unless 1 <= k <= n and C(n, k) fits in 64 bits.
  LexRanker(std::size_t n, std::size_t k);

  std::uint64_t count() const { return binom(n_, k_); }

  // `combination` must hold k strictly increasing values below n (unchecked).
  std::uint64_t rank(std::span<const std::size_t> combination) const;

 private:
  std::uint64_t binom(std::size_t a, std::size_t b) const {
    return b > a ? 0 : table_[a * (k_ + 1) + b];
  }

  std::size_t n_;
  std::size_t k_;
  std::vector<std::uint64_t> table_;  // C(a, b) for a <= n, b <= k
};

// The k-subsets of {0, ..., n - 1} in revolving-door order (Knuth, TAOCP 4A,
// Algorithm 7.2.1.3R): each set differs from the previous one by one element
// removed and one added. The first set is {0, ..., k - 1}.
class RevolvingDoor {
 public:
  // Throws std::invalid_argument unless 1 <= k < n.
  RevolvingDoor(std::size_t n, std::size_t k);

  // The current set, ascending.
  std::span<const std::size_t> current() const { return {c_.data(), k_}; }

  // Step to the next set and record the swap in added() / removed(). Returns
  // false, leaving the state unspecified, once every set has been visited.
  bool next();

  std::size_t added() const { return added_; }
  std::size_t removed() const { return removed_; }

 private:
  std::size_t k_;
  std::vector<std::size_t> c_;  // k ascending values, then the sentinel n
  std::size_t added_ = 0;
  std::size_t removed_ = 0;
};

}  // namespace backtest_audit
