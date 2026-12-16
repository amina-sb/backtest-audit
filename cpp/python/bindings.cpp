// Python module backtest_audit._cscv. The caller allocates the outputs, so no
// array ownership crosses the boundary; pbo.py validates inputs beforehand.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "backtest_audit/cscv.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
using Vector = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
std::span<T> as_span(const Vector<T>& a) {
  return {a.data(), a.shape(0)};
}

void cscv_sharpe(const Vector<const double>& count, const Matrix& sum, const Matrix& sum_sq,
                 const Vector<double>& logit, const Vector<double>& is_performance,
                 const Vector<double>& oos_performance, const Vector<std::int64_t>& selected,
                 double tie_tolerance, std::size_t n_threads) {
  if (sum.shape(0) != sum_sq.shape(0) || sum.shape(1) != sum_sq.shape(1)) {
    throw std::invalid_argument("sum and sum_sq must have the same shape");
  }
  const backtest_audit::BlockStats stats{
      as_span(count), {sum.data(), sum.size()}, {sum_sq.data(), sum_sq.size()}, sum.shape(0),
      sum.shape(1),
  };
  const backtest_audit::SplitResults out{as_span(logit), as_span(is_performance),
                                         as_span(oos_performance), as_span(selected)};
  nb::gil_scoped_release release;
  backtest_audit::cscv_sharpe(stats, out, backtest_audit::TieTolerance{tie_tolerance}, n_threads);
}

}  // namespace

NB_MODULE(_cscv, m) {
  m.doc() = "Compiled CSCV loop for the Sharpe-ratio metric.";
  m.def("n_combinations", &backtest_audit::n_combinations, nb::arg("n_blocks"));
  m.def("cscv_sharpe", &cscv_sharpe, nb::arg("count"), nb::arg("sum"), nb::arg("sum_sq"),
        nb::arg("logit"), nb::arg("is_performance"), nb::arg("oos_performance"),
        nb::arg("selected"), nb::arg("tie_tolerance") = 0.0, nb::arg("n_threads") = 1,
        "Fill the per-split outputs from per-block counts, sums and sums of squares.");
}
