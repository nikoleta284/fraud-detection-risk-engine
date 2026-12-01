"""Пакетная оценка транзакций сохранённой моделью."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from fraud_intelligence.data import FEATURE_COLUMNS, validate_transactions
from fraud_intelligence.explain import add_reason_codes


def score_transactions(
    frame: pd.DataFrame,
    model_path: str | Path = "models/fraud_pipeline.joblib",
    metadata_path: str | Path = "models/metadata.json",
) -> pd.DataFrame:
    """Вернуть риск-скор, категорию риска и понятные причины для каждой операции."""
    validate_transactions(frame, require_target=False)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    probabilities = model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
    threshold = float(metadata["threshold"])

    result = frame.copy()
    result["вероятность_мошенничества"] = probabilities
    result["уровень_риска"] = pd.cut(
        probabilities,
        bins=[-0.001, 0.10, 0.30, 0.60, 1.001],
        labels=["Низкий", "Умеренный", "Высокий", "Критический"],
    ).astype(str)
    result["рекомендация"] = result["уровень_риска"].map({
        "Низкий": "Стандартная обработка",
        "Умеренный": "Дополнительная проверка",
        "Высокий": "Передать аналитику",
        "Критический": "Приоритетная ручная проверка",
    })
    result["флаг_модели"] = (probabilities >= threshold).astype(int)
    result = add_reason_codes(result)
    return result.sort_values("вероятность_мошенничества", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка риска транзакций сохранённой моделью.")
    parser.add_argument("--input", required=True, help="Путь к CSV с признаками операций.")
    parser.add_argument("--output", default="reports/scored_transactions.csv")
    args = parser.parse_args()
    scored = score_transactions(pd.read_csv(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output, index=False)
    print(f"Оценено операций: {len(scored):,}. Результат: {output}")


if __name__ == "__main__":
    main()
