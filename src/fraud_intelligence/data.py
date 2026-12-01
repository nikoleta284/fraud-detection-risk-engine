"""Генерация воспроизводимых синтетических транзакций."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "amount", "hour", "day_of_week", "account_age_days", "tx_count_1h",
    "tx_count_24h", "country_mismatch", "device_new", "card_present",
    "merchant_category", "channel",
]
NUMERIC_FEATURES = [
    "amount", "hour", "day_of_week", "account_age_days", "tx_count_1h",
    "tx_count_24h", "country_mismatch", "device_new", "card_present",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]


def generate_transactions(n: int = 30_000, seed: int = 42) -> pd.DataFrame:
    """Создать поток транзакций с временными и поведенческими признаками."""
    if n < 500:
        raise ValueError("Для обучения и временной проверки требуется не менее 500 строк.")

    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01 00:00:00")
    minute_offsets = np.sort(rng.integers(0, 120 * 24 * 60, size=n))
    timestamps = start + pd.to_timedelta(minute_offsets, unit="min")
    hour = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()

    customer_num = rng.integers(1, max(100, n // 12), size=n)
    amount = np.clip(rng.lognormal(mean=3.35, sigma=0.85, size=n), 1, 15_000)
    account_age = rng.integers(1, 2500, size=n)
    tx_1h = np.clip(rng.poisson(1.0, size=n), 0, 12)
    tx_24h = np.clip(tx_1h + rng.poisson(3.0, size=n), 0, 35)
    mismatch = rng.binomial(1, 0.035, size=n)
    device_new = rng.binomial(1, 0.11, size=n)
    card_present = rng.binomial(1, 0.42, size=n)
    merchant = rng.choice(
        ["grocery", "electronics", "travel", "digital_goods", "fuel", "fashion"],
        size=n, p=[0.26, 0.12, 0.08, 0.18, 0.16, 0.20],
    )
    channel = rng.choice(
        ["pos", "ecommerce", "mobile"], size=n, p=[0.43, 0.37, 0.20]
    )

    logit = (
        -5.15
        + 0.00022 * amount
        + 0.82 * mismatch
        + 0.78 * device_new
        + 0.105 * np.maximum(tx_1h - 2, 0)
        + 0.045 * np.maximum(tx_24h - 5, 0)
        + 0.55 * (channel == "ecommerce")
        + 0.45 * (merchant == "digital_goods")
        + 0.35 * (merchant == "electronics")
        + 0.45 * (hour <= 4)
        - 0.00035 * account_age
        - 0.40 * card_present
        + rng.normal(0, 0.42, size=n)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    fraud = rng.binomial(1, probability)

    result = pd.DataFrame({
        "transaction_id": [f"T{i:09d}" for i in range(1, n + 1)],
        "timestamp": timestamps,
        "customer_id": [f"U{x:06d}" for x in customer_num],
        "amount": amount.round(2),
        "hour": hour,
        "day_of_week": day_of_week,
        "account_age_days": account_age,
        "tx_count_1h": tx_1h,
        "tx_count_24h": tx_24h,
        "country_mismatch": mismatch,
        "device_new": device_new,
        "card_present": card_present,
        "merchant_category": merchant,
        "channel": channel,
        "is_fraud": fraud,
    })
    return result.sort_values("timestamp").reset_index(drop=True)


def validate_transactions(frame: pd.DataFrame, require_target: bool = True) -> None:
    """Проверить наличие обязательных признаков и корректность целевой переменной."""
    required = set(FEATURE_COLUMNS)
    if require_target:
        required.add("is_fraud")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"В таблице отсутствуют обязательные столбцы: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Получен пустой датасет.")
    if frame[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("В признаках обнаружены пропуски.")
    if require_target and not set(frame["is_fraud"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Целевая переменная is_fraud должна содержать только 0 и 1.")
