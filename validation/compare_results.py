"""Bandingkan dua direktori results/ (lama vs baru) tanpa kolom waktu.

Jalankan:
    python validation/compare_results.py <results_lama> <results_baru> [--out ringkasan.csv]

Perbedaan numerik dianggap berarti bila |a-b| > atol + rtol*|b| (default 1e-12).
Kolom yang mengandung "time_ms" selalu diabaikan karena bergantung pada perangkat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def same_values(a: pd.Series, b: pd.Series) -> np.ndarray:
    if a.dtype.kind in "if" and b.dtype.kind in "if":
        return np.isclose(a.to_numpy(float), b.to_numpy(float),
                          rtol=1e-12, atol=1e-12, equal_nan=True)
    return (a.eq(b) | (a.isna() & b.isna())).to_numpy()


def compare_file(path_old: Path, path_new: Path) -> dict:
    a = pd.read_csv(path_old)
    b = pd.read_csv(path_new)
    result = dict(file=path_old.name, rows_old=len(a), rows_new=len(b),
                  cols_old=len(a.columns), cols_new=len(b.columns),
                  compared_columns="", n_diff_cells=0, max_abs_diff=0.0,
                  status="")
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        result["status"] = "STRUKTUR BERBEDA"
        return result

    compared = [c for c in a.columns if "time_ms" not in c.lower()]
    result["compared_columns"] = ",".join(compared)
    max_abs = 0.0
    n_diff = 0
    for c in compared:
        same = same_values(a[c], b[c])
        if not same.all():
            n_diff += int((~same).sum())
            if a[c].dtype.kind in "if" and b[c].dtype.kind in "if":
                max_abs = max(max_abs, float(np.nanmax(np.abs(
                    a[c].to_numpy(float) - b[c].to_numpy(float)))))
    result["n_diff_cells"] = n_diff
    result["max_abs_diff"] = max_abs
    result["status"] = "IDENTIK" if n_diff == 0 else "BEDA"
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = [compare_file(f, args.new / f.name) for f in sorted(args.old.glob("*.csv"))]
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    if args.out:
        report.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
