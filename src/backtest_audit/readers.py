"""Read return, position and price tables from CSV or Parquet files.

The command-line interface works on files, so it needs a reader that turns a
table into a float matrix plus its column names and row labels. CSV is read
with the standard library and NumPy, so the core package keeps its two
dependencies; Parquet is read through pandas and needs pandas and pyarrow
installed (``pip install "backtest-audit[parquet]"``).

Layout expected in both formats: one row per bar in time order, one column
per asset (or per trial configuration), and an optional first column of row
labels such as dates. Empty cells and ``NaN``/``NA`` are read as NaN; any
other non-numeric cell is an error rather than being dropped.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["Table", "read_table"]

_MISSING = frozenset({"", "nan", "na", "n/a", "null", "none"})


@dataclass(frozen=True, eq=False)
class Table:
    """A numeric table read from a file.

    Attributes
    ----------
    values:
        ``(T, N)`` float matrix, NaN where a cell was missing.
    columns:
        Column names, one per column of ``values``.
    index:
        Row labels from the first column (usually dates), or ``None`` when
        the file has no label column.
    source:
        The path the table was read from, used in error messages.
    """

    values: NDArray[np.float64]
    columns: tuple[str, ...]
    index: tuple[str, ...] | None
    source: str

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]))

    def column(self, key: str) -> int:
        """Position of a column given by name, or by 0-based number if no name matches."""
        if key in self.columns:
            return self.columns.index(key)
        try:
            pos = int(key)
        except ValueError:
            raise KeyError(f"{self.source}: no column {key!r}") from None
        if not 0 <= pos < len(self.columns):
            raise KeyError(
                f"{self.source}: column number {pos} out of range 0..{self.shape[1] - 1}"
            )
        return pos

    def _check_rows_match(self, other: Table) -> None:
        if self.shape[0] != other.shape[0]:
            raise ValueError(
                f"{self.source} has {self.shape[0]} rows but {other.source} has {other.shape[0]}"
            )
        if self.index is not None and other.index is not None and self.index != other.index:
            pairs = zip(self.index, other.index, strict=True)
            row = next(i for i, (a, b) in enumerate(pairs) if a != b)
            raise ValueError(
                f"row labels of {self.source} and {other.source} differ at row {row}: "
                f"{self.index[row]!r} vs {other.index[row]!r}"
            )

    def aligned_to(self, other: Table, *, check_rows: bool = True) -> Table:
        """This table with columns reordered to match ``other``.

        Rows must already correspond: the row counts and, when both tables
        have row labels, the labels themselves must be equal. Nothing is
        dropped or filled in, because silently aligning two misaligned
        backtest files is how look-ahead bugs are made. ``check_rows=False``
        matches columns only, for per-asset constants stored as one row.
        """
        if check_rows:
            self._check_rows_match(other)
        if self.columns == other.columns:
            return self
        if set(self.columns) != set(other.columns) or len(self.columns) != len(other.columns):
            missing = _preview(set(other.columns) - set(self.columns))
            extra = _preview(set(self.columns) - set(other.columns))
            raise ValueError(
                f"columns of {self.source} do not match {other.source} "
                f"(missing {missing}, unexpected {extra})"
            )
        order = [self.columns.index(c) for c in other.columns]
        return Table(self.values[:, order], other.columns, self.index, self.source)


def _preview(names: set[str], k: int = 5) -> str:
    """Up to ``k`` sorted names, with a count of the rest."""
    first = sorted(names)[:k]
    more = len(names) - len(first)
    return f"{first} and {more} more" if more else str(first)


def _parse_float(cell: str) -> float:
    s = cell.strip()
    if s.lower() in _MISSING:
        return math.nan
    return float(s)


def _is_number(cell: str) -> bool:
    try:
        _parse_float(cell)
    except ValueError:
        return False
    return True


def _read_csv(path: Path) -> Table:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect: Any = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = [r for r in csv.reader(fh, dialect) if r]
    if not rows:
        raise ValueError(f"{path}: file is empty")
    header, body = [h.strip() for h in rows[0]], rows[1:]
    if not body:
        raise ValueError(f"{path}: no data rows below the header")
    for lineno, r in enumerate(body, start=2):
        if len(r) != len(header):
            raise ValueError(
                f"{path}, line {lineno}: expected {len(header)} fields, found {len(r)}"
            )

    # The first column holds row labels if it is unnamed or not entirely numeric.
    has_index = header[0] == "" or not all(_is_number(r[0]) for r in body)
    start = 1 if has_index else 0
    columns = tuple(header[start:])
    if not columns:
        raise ValueError(f"{path}: no data columns")
    if len(set(columns)) != len(columns):
        dupes = sorted({c for c in columns if columns.count(c) > 1})
        raise ValueError(f"{path}: duplicate column names {dupes}")

    values = np.empty((len(body), len(columns)))
    for i, r in enumerate(body):
        for j, cell in enumerate(r[start:]):
            try:
                values[i, j] = _parse_float(cell)
            except ValueError:
                raise ValueError(
                    f"{path}, line {i + 2}, column {columns[j]!r}: not a number: {cell!r}"
                ) from None
    index = tuple(r[0].strip() for r in body) if has_index else None
    return Table(values, columns, index, str(path))


def _read_parquet(path: Path) -> Table:
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(
            'reading Parquet needs pandas and pyarrow: pip install "backtest-audit[parquet]"'
        ) from None
    df = pd.read_parquet(path)
    index: tuple[str, ...] | None = None
    if not isinstance(df.index, pd.RangeIndex):
        index = tuple(str(v) for v in df.index)
    elif df.shape[1] and not pd.api.types.is_numeric_dtype(df.dtypes.iloc[0]):
        index = tuple(str(v) for v in df.iloc[:, 0])
        df = df.iloc[:, 1:]
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError(f"{path}: no data")
    non_numeric = [str(c) for c, t in df.dtypes.items() if not pd.api.types.is_numeric_dtype(t)]
    if non_numeric:
        raise ValueError(f"{path}: non-numeric columns {non_numeric}")
    columns = tuple(str(c) for c in df.columns)
    if len(set(columns)) != len(columns):
        raise ValueError(f"{path}: duplicate column names")
    return Table(df.to_numpy(dtype=np.float64), columns, index, str(path))


def read_table(path: str | Path) -> Table:
    """Read a numeric table from a ``.csv`` (or ``.tsv``/``.txt``) or ``.parquet`` file.

    The first row of a CSV file is the header. The first column is taken as
    row labels when its header is empty or any of its cells is not a number
    (dates, tickers); otherwise every column is data. The delimiter (comma,
    semicolon or tab) is detected from the file.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return _read_parquet(p)
    if suffix in (".csv", ".tsv", ".txt"):
        return _read_csv(p)
    raise ValueError(f"{p}: unsupported file type {suffix!r}; use .csv or .parquet")
