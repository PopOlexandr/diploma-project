
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  

from core import data_loader as d  

OUT = Path(__file__).resolve().parent.parent / "datasets"

FULL = ("iris", "wine", "breast_cancer", "swiss_roll", "s_curve", "digits")
SAMPLE = {"mnist": 100}


def export_one(key: str, n_rows: int | None = None) -> str:
    ds = d.load_builtin(key)
    df = ds.X.copy()
    if ds.target is not None:
        if ds.target_names is not None:
            df["target"] = [ds.target_names[int(t)] for t in ds.target]
        else:
            df["target"] = ds.target  
    if n_rows is not None:
        df = df.head(n_rows)
    path = OUT / f"{key}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return f"{key:14s} -> {path.name:22s} {df.shape[0]} рядків × {df.shape[1]} стовпців"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    print("Експорт наборів у", OUT)
    for key in FULL:
        print(" ", export_one(key))
    for key, n in SAMPLE.items():
        print(" ", export_one(key, n_rows=n), "(вибірка)")
    print("Готово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
