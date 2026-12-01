import numpy as np
import pandas as pd
import pytest

from fraud_intelligence.data import FEATURE_COLUMNS, generate_transactions, validate_transactions
from fraud_intelligence.explain import explain_transaction
from fraud_intelligence.modeling import chronological_split, select_cost_threshold
from fraud_intelligence.monitoring import population_stability_index


def test_generator_is_reproducible_and_time_ordered():
    first = generate_transactions(1200, seed=7)
    second = generate_transactions(1200, seed=7)
    pd.testing.assert_frame_equal(first, second)
    validate_transactions(first)
    assert first["timestamp"].is_monotonic_increasing
    assert first["transaction_id"].is_unique
    assert len(FEATURE_COLUMNS) == 11


def test_generator_rejects_small_dataset():
    with pytest.raises(ValueError):
        generate_transactions(100)


def test_chronological_split_does_not_shuffle_future_into_train():
    frame = generate_transactions(1200, seed=9)
    train, validation, test = chronological_split(frame)
    assert train["timestamp"].max() <= validation["timestamp"].min()
    assert validation["timestamp"].max() <= test["timestamp"].min()


def test_cost_threshold_is_valid():
    y = pd.Series([0, 0, 1, 1, 0, 1, 0, 0])
    probabilities = np.array([0.05, 0.20, 0.80, 0.65, 0.1, 0.45, 0.2, 0.1])
    threshold = select_cost_threshold(y, probabilities, 1.0, 20.0)
    assert 0.01 <= threshold <= 0.99


def test_local_reason_codes_are_human_readable():
    row = pd.Series({
        "country_mismatch": 1, "device_new": 1, "tx_count_1h": 5,
        "tx_count_24h": 10, "account_age_days": 5, "amount": 900,
        "card_present": 0,
    })
    reasons = explain_transaction(row)
    assert len(reasons) >= 5
    assert all(isinstance(reason, str) for reason in reasons)


def test_psi_detects_distribution_shift():
    reference = pd.Series(np.linspace(0, 100, 1000))
    assert population_stability_index(reference, reference) < 1e-8
    assert population_stability_index(reference, reference + 80) > 0.1


def test_schema_validation_detects_missing_column():
    frame = generate_transactions(600).drop(columns=["channel"])
    with pytest.raises(ValueError, match="отсутствуют"):
        validate_transactions(frame)
