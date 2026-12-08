# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Project skeleton: `src/` layout, `pyproject.toml`, MIT license, GitHub Actions CI.
- `backtest_audit.stats`: per-period Sharpe ratio, return moments (skewness and
  non-excess kurtosis), annualisation helpers and input validation.
- `backtest_audit.sharpe`: Sharpe-ratio standard error under skew and fat tails,
  probabilistic Sharpe ratio (PSR), minimum track record length (MinTRL),
  expected maximum Sharpe ratio of N trials and the deflated Sharpe ratio (DSR),
  including `deflated_sharpe_ratio_from_trials` for a `(T, N)` matrix of trial returns.
