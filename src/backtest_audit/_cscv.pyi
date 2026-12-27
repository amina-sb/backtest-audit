import numpy as np
from numpy.typing import NDArray

def n_combinations(n_blocks: int) -> int: ...
def cscv_sharpe(
    count: NDArray[np.float64],
    sum: NDArray[np.float64],
    sum_sq: NDArray[np.float64],
    min: NDArray[np.float64],
    max: NDArray[np.float64],
    logit: NDArray[np.float64],
    is_performance: NDArray[np.float64],
    oos_performance: NDArray[np.float64],
    selected: NDArray[np.int64],
    tie_tolerance: float = 0.0,
    n_threads: int = 1,
) -> None: ...
