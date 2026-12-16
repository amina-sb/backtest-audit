#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "backtest_audit/combinations.hpp"

namespace {

using backtest_audit::LexRanker;
using backtest_audit::RevolvingDoor;
using Set = std::vector<std::size_t>;

// All k-subsets of {0, ..., n - 1} in lexicographic order.
std::vector<Set> lexicographic(std::size_t n, std::size_t k) {
  std::vector<Set> out;
  Set c(k);
  for (std::size_t i = 0; i < k; ++i) {
    c[i] = i;
  }
  while (true) {
    out.push_back(c);
    std::size_t i = k;
    while (i-- > 0 && c[i] == i + n - k) {
    }
    if (i == static_cast<std::size_t>(-1)) {
      return out;
    }
    ++c[i];
    for (std::size_t j = i + 1; j < k; ++j) {
      c[j] = c[j - 1] + 1;
    }
  }
}

TEST(LexRanker, RanksMatchLexicographicPositions) {
  for (std::size_t n = 1; n <= 12; ++n) {
    for (std::size_t k = 1; k <= n; ++k) {
      const LexRanker ranker(n, k);
      const auto all = lexicographic(n, k);
      ASSERT_EQ(ranker.count(), all.size()) << n << " choose " << k;
      for (std::size_t i = 0; i < all.size(); ++i) {
        ASSERT_EQ(ranker.rank(all[i]), i) << n << " choose " << k;
      }
    }
  }
}

TEST(LexRanker, LastSetOfTheLargestCentralCoefficient) {
  const LexRanker ranker(66, 33);
  EXPECT_EQ(ranker.count(), 7'219'428'434'016'265'740u);
  Set last(33);
  for (std::size_t i = 0; i < 33; ++i) {
    last[i] = 33 + i;
  }
  EXPECT_EQ(ranker.rank(last), ranker.count() - 1);
}

TEST(LexRanker, RejectsBadArguments) {
  EXPECT_THROW(LexRanker(5, 0), std::invalid_argument);
  EXPECT_THROW(LexRanker(5, 6), std::invalid_argument);
  EXPECT_THROW(LexRanker(68, 34), std::invalid_argument);
}

TEST(RevolvingDoor, VisitsEverySetOnceWithOneSwapPerStep) {
  for (std::size_t n = 2; n <= 12; ++n) {
    for (std::size_t k = 1; k < n; ++k) {
      RevolvingDoor door(n, k);
      Set prev(door.current().begin(), door.current().end());
      std::set<Set> seen{prev};
      for (std::size_t i = 0; i < k; ++i) {
        ASSERT_EQ(prev[i], i);
      }
      while (door.next()) {
        const Set cur(door.current().begin(), door.current().end());
        ASSERT_TRUE(std::is_sorted(cur.begin(), cur.end()));
        ASSERT_TRUE(seen.insert(cur).second) << n << " choose " << k << ": repeated set";
        std::set<std::size_t> expected(prev.begin(), prev.end());
        ASSERT_EQ(expected.erase(door.removed()), 1u);
        ASSERT_TRUE(expected.insert(door.added()).second);
        ASSERT_EQ(std::set<std::size_t>(cur.begin(), cur.end()), expected);
        prev = cur;
      }
      EXPECT_EQ(seen.size(), LexRanker(n, k).count()) << n << " choose " << k;
    }
  }
}

TEST(RevolvingDoor, StartsAtAnyPositionOfTheOrder) {
  for (std::size_t n = 2; n <= 12; ++n) {
    for (std::size_t k = 1; k < n; ++k) {
      std::vector<Set> order;
      RevolvingDoor door(n, k);
      do {
        order.emplace_back(door.current().begin(), door.current().end());
      } while (door.next());
      for (std::size_t r = 0; r < order.size(); ++r) {
        RevolvingDoor started(n, k, r);
        ASSERT_EQ(Set(started.current().begin(), started.current().end()), order[r])
            << n << " choose " << k << " at " << r;
        // The state is the set alone, so stepping on follows the same order.
        if (r + 1 < order.size()) {
          ASSERT_TRUE(started.next());
          ASSERT_EQ(Set(started.current().begin(), started.current().end()), order[r + 1]);
        } else {
          ASSERT_FALSE(started.next());
        }
      }
    }
  }
}

TEST(RevolvingDoor, LastSetOfTheLargestCentralCoefficient) {
  // R(n, k) ends with the first set of R(n - 1, k - 1) plus n - 1.
  const std::uint64_t count = LexRanker(66, 33).count();
  RevolvingDoor door(66, 33, count - 1);
  Set last(33);
  for (std::size_t i = 0; i < 32; ++i) {
    last[i] = i;
  }
  last[32] = 65;
  EXPECT_EQ(Set(door.current().begin(), door.current().end()), last);
  EXPECT_FALSE(door.next());
}

TEST(RevolvingDoor, RejectsBadArguments) {
  EXPECT_THROW(RevolvingDoor(4, 0), std::invalid_argument);
  EXPECT_THROW(RevolvingDoor(4, 4), std::invalid_argument);
  EXPECT_THROW(RevolvingDoor(4, 2, 6), std::invalid_argument);
  EXPECT_THROW(RevolvingDoor(68, 34, 0), std::invalid_argument);
}

}  // namespace
