"""Воспроизводимое обучение, оценка и сохранение fraud detection pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from fraud_intelligence.data import FEATURE_COLUMNS, NUMERIC_FEATURES, generate_transactions
from fraud_intelligence.modeling import train_and_evaluate


def run_training(
    rows: int = 30_000,
    seed: int = 42,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 20.0,
) -> dict:
    root = Path.cwd()
    data_dir, model_dir, report_dir = root / "data", root / "models", root / "reports"
    for directory in (data_dir, model_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    transactions = generate_transactions(rows, seed)
    result = train_and_evaluate(
        transactions,
        seed=seed,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    joblib.dump(result.model, model_dir / "fraud_pipeline.joblib", compress=3)
    metadata = {
        "model_name": result.model_name,
        "threshold": result.threshold,
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "validation_pr_auc": result.validation_scores,
        "test_metrics": result.metrics,
        "false_positive_cost": false_positive_cost,
        "false_negative_cost": false_negative_cost,
        "rows": rows,
        "seed": seed,
        "synthetic_data": True,
    }
    transactions.to_csv(data_dir / "transactions.csv", index=False)
    reference_size = int(rows * 0.60)
    transactions.iloc[:reference_size][NUMERIC_FEATURES].sample(
        n=min(1500, reference_size), random_state=seed
    ).to_csv(model_dir / "reference_features.csv", index=False)
    result.importance.to_csv(report_dir / "feature_importance.csv", index=False)
    result.predictions.to_csv(report_dir / "test_predictions.csv", index=False)
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (report_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение модели обнаружения мошенничества.")
    parser.add_argument("--rows", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp-cost", type=float, default=1.0)
    parser.add_argument("--fn-cost", type=float, default=20.0)
    args = parser.parse_args()
    metrics = run_training(args.rows, args.seed, args.fp_cost, args.fn_cost)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
