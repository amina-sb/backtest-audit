import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-kernel",
        action="store_true",
        help="fail instead of skipping the compiled-kernel tests when the C++ core is missing",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--require-kernel"):
        from backtest_audit import pbo

        if pbo._cscv is None:
            raise pytest.UsageError("--require-kernel: built without the C++ core")
