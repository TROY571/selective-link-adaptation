"""Run-level summary table (plan §7.7): one row per run, appended to CSV."""
from __future__ import annotations

import os

import pandas as pd


def append_summary(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
