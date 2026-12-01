"""Мониторинг изменения распределений числовых признаков через PSI."""
from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(
    reference: pd.Series, current: pd.Series, bins: int = 10
) -> float:
    """Рассчитать PSI по квантильным интервалам эталонной выборки."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("Для расчёта PSI нужно минимум два непустых значения.")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(float(ref.min()) - 1e-6, float(ref.max()) + 1e-6, bins + 1)
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    epsilon = 1e-6
    ref_pct = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def build_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    rows = []
    for column in columns:
        psi = population_stability_index(reference[column], current[column])
        status = "Норма" if psi < 0.10 else "Наблюдать" if psi < 0.25 else "Проверить"
        rows.append({"признак": column, "psi": psi, "статус": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
