import math

import numpy as np
import pytest

from backtest_audit.readers import Table, read_table


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_csv_with_date_index(tmp_path):
    p = write(tmp_path, "r.csv", "date,AAA,BBB\n2024-01-02,0.01,-0.02\n2024-01-03,0.0,0.03\n")
    t = read_table(p)
    assert t.columns == ("AAA", "BBB")
    assert t.index == ("2024-01-02", "2024-01-03")
    np.testing.assert_array_equal(t.values, [[0.01, -0.02], [0.0, 0.03]])


def test_csv_without_index(tmp_path):
    t = read_table(write(tmp_path, "r.csv", "a,b\n1,2\n3,4\n"))
    assert t.index is None
    assert t.shape == (2, 2)


def test_unnamed_numeric_first_column_is_index(tmp_path):
    # what pandas.DataFrame.to_csv writes for a default RangeIndex
    t = read_table(write(tmp_path, "r.csv", ",a,b\n0,1,2\n1,3,4\n"))
    assert t.columns == ("a", "b")
    assert t.index == ("0", "1")


def test_missing_cells_are_nan(tmp_path):
    t = read_table(write(tmp_path, "p.csv", "d,a,b\nx,1,\ny,NaN,NA\nz,2,3\n"))
    assert math.isnan(t.values[0, 1]) and np.isnan(t.values[1]).all()
    assert t.values[2].tolist() == [2.0, 3.0]


def test_semicolon_and_tab_delimiters(tmp_path):
    a = read_table(write(tmp_path, "a.csv", "d;x;y\n1;0.5;0.25\n2;1;2\n"))
    b = read_table(write(tmp_path, "b.tsv", "d\tx\ty\n1\t0.5\t0.25\n2\t1\t2\n"))
    for t in (a, b):
        assert t.columns == ("d", "x", "y")
        assert t.values[0].tolist() == [1.0, 0.5, 0.25]


def test_bom_is_ignored(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_bytes("﻿a,b\n1,2\n".encode())
    assert read_table(p).columns == ("a", "b")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "empty"),
        ("a,b\n", "no data rows"),
        ("a,b\n1,2\n3\n", "line 3: expected 2 fields, found 1"),
        ("d,a\nx,1\ny,oops\n", "line 3, column 'a': not a number"),
        ("a,a\n1,2\n", "duplicate column names"),
        ("d\nx\n", "no data columns"),
    ],
)
def test_malformed_csv(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        read_table(write(tmp_path, "bad.csv", text))


def test_unsupported_extension(tmp_path):
    with pytest.raises(ValueError, match="unsupported file type"):
        read_table(write(tmp_path, "r.xlsx", "a\n1\n"))


def test_column_lookup_by_name_then_number():
    t = Table(np.zeros((2, 3)), ("x", "0", "z"), None, "t.csv")
    assert t.column("z") == 2
    assert t.column("0") == 1  # a column literally named "0" wins over position 0
    assert t.column("2") == 2
    with pytest.raises(KeyError, match="no column 'w'"):
        t.column("w")
    with pytest.raises(KeyError, match="out of range"):
        t.column("3")


def test_align_reorders_columns():
    a = Table(np.array([[1.0, 2.0]]), ("x", "y"), ("d0",), "a.csv")
    b = Table(np.array([[20.0, 10.0]]), ("y", "x"), ("d0",), "b.csv")
    out = b.aligned_to(a)
    assert out.columns == ("x", "y")
    assert out.values.tolist() == [[10.0, 20.0]]
    assert a.aligned_to(a) is a


def test_align_rejects_mismatches():
    a = Table(np.zeros((2, 2)), ("x", "y"), ("d0", "d1"), "a.csv")
    with pytest.raises(ValueError, match="has 3 rows"):
        Table(np.zeros((3, 2)), ("x", "y"), None, "b.csv").aligned_to(a)
    with pytest.raises(ValueError, match="differ at row 1: 'd2' vs 'd1'"):
        Table(np.zeros((2, 2)), ("x", "y"), ("d0", "d2"), "b.csv").aligned_to(a)
    with pytest.raises(ValueError, match=r"missing \['y'\], unexpected \['z'\]"):
        Table(np.zeros((2, 2)), ("x", "z"), None, "b.csv").aligned_to(a)


def test_parquet_round_trip(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    idx = pd.date_range("2024-01-01", periods=3, name="date")
    df = pd.DataFrame({"a": [0.1, np.nan, 0.3], "b": [1, 2, 3]}, index=idx)
    df.to_parquet(tmp_path / "x.parquet")
    t = read_table(tmp_path / "x.parquet")
    assert t.columns == ("a", "b")
    assert t.index is not None and t.index[0].startswith("2024-01-01")
    np.testing.assert_array_equal(t.values, df.to_numpy(dtype=float))

    # a date column rather than an index is also used as row labels
    df.reset_index().to_parquet(tmp_path / "y.parquet", index=False)
    t2 = read_table(tmp_path / "y.parquet")
    assert t2.columns == ("a", "b") and t2.index == t.index


def test_long_column_mismatch_is_abbreviated():
    a = Table(np.zeros((1, 2)), ("x", "y"), None, "a.csv")
    b = Table(np.zeros((1, 9)), tuple(f"c{i}" for i in range(9)), None, "b.csv")
    with pytest.raises(ValueError, match=r"unexpected \['c0', 'c1', 'c2', 'c3', 'c4'\] and 4 more"):
        b.aligned_to(a)


def test_align_columns_only():
    a = Table(np.zeros((3, 2)), ("x", "y"), None, "a.csv")
    one_row = Table(np.array([[2.0, 1.0]]), ("y", "x"), None, "c.csv")
    assert one_row.aligned_to(a, check_rows=False).values.tolist() == [[1.0, 2.0]]
