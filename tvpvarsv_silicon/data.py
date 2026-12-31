"""Ordered numeric panels for VAR estimation."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np


def _number(value):
    if value is None or str(value).strip().lower() in {
        "",
        "na",
        "n/a",
        "nan",
        ".",
        "null",
    }:
        return np.nan
    if isinstance(value, bool):
        raise TypeError("Boolean series are not numeric observations")
    return float(value)


def load_panel(
    path: str | Path, columns=None, missing="raise", transform="levels"
) -> np.ndarray:
    """Read ordered CSV or JSON rows, optionally gzip-compressed, without joining across gaps."""
    path = Path(path)
    compressed = path.suffix.lower() == ".gz"
    suffix = (path.with_suffix("") if compressed else path).suffix.lower()
    with (gzip.open if compressed else open)(
        path, "rt", encoding="utf-8-sig", newline=""
    ) as stream:
        if suffix == ".json":
            rows = json.load(stream)
            if not isinstance(rows, list) or not rows:
                raise ValueError("Expected a nonempty JSON array of records or arrays")
        elif suffix == ".csv":
            rows = [row for row in csv.reader(stream) if row]
            if not rows:
                raise ValueError("Empty CSV")
        else:
            raise ValueError("Expected .csv, .json, .csv.gz or .json.gz")

    names = None
    records = isinstance(rows[0], dict)
    if records:
        names = list(rows[0])
        if not all(isinstance(row, dict) for row in rows):
            raise ValueError("Mixed JSON row types")
    elif not all(isinstance(row, list) and len(row) == len(rows[0]) for row in rows):
        raise ValueError("Expected a rectangular array")
    elif suffix == ".csv":
        try:
            [_number(x) for x in rows[0]]
        except ValueError:
            names = [x.strip() for x in rows.pop(0)]
            if len(set(names)) != len(names) or not all(names):
                raise ValueError("Empty or duplicate CSV headers")
    if names is not None:
        keys = (
            list(columns)
            if columns is not None
            else [
                x
                for x in names
                if x.lower() not in {"date", "quarter", "observation_date", "time"}
            ]
        )
        if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(names):
            raise ValueError(f"Select distinct existing series from {names}")
        if records:
            rows = [[row.get(k) for k in keys] for row in rows]
        else:
            indices = [names.index(k) for k in keys]
            rows = [[row[j] for j in indices] for row in rows]
    elif columns is not None:
        raise ValueError("Named columns require a header or JSON records")
    if not rows or not rows[0]:
        raise ValueError("No numeric observations")
    y = np.array([[_number(x) for x in row] for row in rows], dtype=float)
    if missing not in {"raise", "interpolate"} or np.isinf(y).any():
        raise ValueError("Expected finite data and missing='raise' or 'interpolate'")
    if np.isnan(y).any():
        if missing == "raise" or np.isnan(y[[0, -1]]).any():
            raise ValueError(
                "Missing observations. Only interior gaps can be interpolated explicitly"
            )
        for col in y.T:
            known = np.flatnonzero(~np.isnan(col))
            gaps = np.flatnonzero(np.isnan(col))
            col[gaps] = np.interp(gaps, known, col[known])
    if transform == "log-growth":
        if np.any(y <= 0) or len(y) < 2:
            raise ValueError("Log growth requires two or more strictly positive rows")
        return 100 * np.diff(np.log(y), axis=0)
    if transform != "levels":
        raise ValueError(f"Unknown transform {transform}")
    return y
