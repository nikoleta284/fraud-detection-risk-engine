"""Временное обучение моделей и оценка стоимости ошибок."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_intelligence.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)


@dataclass
class TrainingResult:
    model: Pipeline
    model_name: str
    threshold: float
    metrics: dict[str, float | list[list[int]]]
    validation_scores: dict[str, float]
    importance: pd.DataFrame
    predictions: pd.DataFrame


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def candidate_models(seed: int = 42) -> dict[str, object]:
    """Вернуть кандидатов, пригодных для табличной бинарной классификации."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=220, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.07, max_leaf_nodes=15,
            l2_regularization=2.0, random_state=seed,
        ),
    }


def select_cost_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 20.0,
) -> float:
    """Подобрать порог по стоимости FP/FN только на validation-выборке."""
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    actual = np.asarray(y_true, dtype=int)
    for threshold in thresholds:
        predicted = probabilities >= threshold
        fp = int(np.sum((predicted == 1) & (actual == 0)))
        fn = int(np.sum((predicted == 0) & (actual == 1)))
        costs.append(fp * false_positive_cost + fn * false_negative_cost)
    return float(thresholds[int(np.argmin(costs))])


def evaluate_model(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 20.0,
) -> dict[str, float | list[list[int]]]:
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    total_cost = fp * false_positive_cost + fn * false_negative_cost
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "threshold": float(threshold),
        "alert_rate": float(np.mean(predicted)),
        "cost_total": float(total_cost),
        "cost_per_1000": float(total_cost / max(len(y_true), 1) * 1000),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": matrix.tolist(),
    }


def chronological_split(
    frame: pd.DataFrame, train_fraction: float = 0.60, validation_fraction: float = 0.20
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    train_end = int(len(ordered) * train_fraction)
    validation_end = int(len(ordered) * (train_fraction + validation_fraction))
    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Невозможно сформировать временные выборки.")
    return train, validation, test


def train_and_evaluate(
    frame: pd.DataFrame,
    seed: int = 42,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 20.0,
) -> TrainingResult:
    train, validation, test = chronological_split(frame)
    X_train, y_train = train[FEATURE_COLUMNS], train["is_fraud"].astype(int)
    X_valid, y_valid = validation[FEATURE_COLUMNS], validation["is_fraud"].astype(int)
    X_test, y_test = test[FEATURE_COLUMNS], test["is_fraud"].astype(int)

    scores: dict[str, float] = {}
    fitted: dict[str, Pipeline] = {}
    for name, estimator in candidate_models(seed).items():
        pipeline = Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_valid)[:, 1]
        scores[name] = float(average_precision_score(y_valid, probabilities))
        fitted[name] = pipeline

    model_name = max(scores, key=scores.get)
    model = fitted[model_name]
    valid_probabilities = model.predict_proba(X_valid)[:, 1]
    threshold = select_cost_threshold(
        y_valid, valid_probabilities, false_positive_cost, false_negative_cost
    )

    test_probabilities = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_model(
        y_test, test_probabilities, threshold, false_positive_cost, false_negative_cost
    )
    importance_result = permutation_importance(
        model, X_test, y_test, n_repeats=4, random_state=seed, scoring="average_precision"
    )
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_mean": importance_result.importances_mean,
        "importance_std": importance_result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    predictions = test[["transaction_id", "timestamp", "amount", "merchant_category", "channel"]].copy()
    predictions["actual_fraud"] = y_test.to_numpy()
    predictions["fraud_probability"] = test_probabilities
    predictions["risk_flag"] = (test_probabilities >= threshold).astype(int)

    return TrainingResult(model, model_name, threshold, metrics, scores, importance, predictions)
