"""Понятные локальные причины риска и глобальные факторы модели."""
from __future__ import annotations

import pandas as pd

REASON_RULES = [
    ("country_mismatch", 1, "Страна операции отличается от обычной географии клиента"),
    ("device_new", 1, "Используется новое для клиента устройство"),
    ("tx_count_1h", 3, "Высокая частота операций за последний час"),
    ("tx_count_24h", 8, "Повышенная активность за последние 24 часа"),
    ("account_age_days", 30, "Аккаунт недавно создан"),
    ("amount", 500, "Сумма заметно выше типичного небольшого платежа"),
    ("card_present", 0, "Операция выполнена без физического присутствия карты"),
]


def explain_transaction(row: pd.Series) -> list[str]:
    """Сформировать прозрачные rule-based сигналы для карточки операции."""
    reasons: list[str] = []
    for feature, condition, message in REASON_RULES:
        if feature not in row:
            continue
        value = row[feature]
        if feature == "country_mismatch" and value == condition:
            reasons.append(message)
        elif feature == "device_new" and value == condition:
            reasons.append(message)
        elif feature in {"tx_count_1h", "tx_count_24h", "account_age_days", "amount"}:
            if (feature == "account_age_days" and value <= condition) or (
                feature != "account_age_days" and value >= condition
            ):
                reasons.append(message)
        elif feature == "card_present" and value == condition:
            reasons.append(message)
    return reasons or ["По заданным правилам явных факторов риска не выявлено"]


def add_reason_codes(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["причины_риска"] = result.apply(
        lambda row: "; ".join(explain_transaction(row)), axis=1
    )
    return result
