import numpy as np
import pandas as pd
import pytest

from src.model_a2 import (
    FEATURES,
    RECALL_FLOOR,
    TARGET,
    check_air_temperature,
    choose_threshold,
    feature_transformer,
    test_set_metrics as evaluate,
    tune,
)


@pytest.fixture(scope="session")
def tuned():
    return tune()


@pytest.fixture(scope="module")
def processed():
    return pd.read_csv("data/processed/test.csv")


def test_feature_pipeline_drops_identifiers(processed):
    rows = processed.head(8).drop(columns=TARGET)
    transformer = feature_transformer().fit(rows)
    transformed = transformer.transform(rows.assign(UDI=123, **{"Product ID": "L00000"}))
    assert transformed.shape == (8, 9)
    np.testing.assert_array_equal(transformed, transformer.transform(rows))


def test_threshold_respects_precision_constraint():
    labels = np.array([1, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.6, 0.5, 0.4, 0.3])
    threshold, precision, recall = choose_threshold(labels, scores)
    assert (threshold, precision, recall) == pytest.approx((0.5, 0.5, 1.0))


def test_processed_schema_and_kelvin_range(processed):
    assert set(processed.columns) == {*FEATURES, TARGET}
    assert set(processed[TARGET].unique()) == {0, 1}
    check_air_temperature(processed)


def test_celsius_sensor_batch_is_rejected(processed):
    broken = processed.copy()
    broken["Air temperature [K]"] -= 273.15
    with pytest.raises(ValueError, match="295–305 K"):
        check_air_temperature(broken)


def test_model_recall_floor(tuned):
    observed = evaluate(tuned.model, tuned.test)["test_recall"]
    assert observed > RECALL_FLOOR, f"Held-out recall {observed:.4f} must exceed {RECALL_FLOOR:.2f}"


def test_predictions_invariant_to_identifiers(tuned):
    rows = tuned.test[FEATURES].head(50)
    original = rows.assign(UDI=1, **{"Product ID": "L00001"})
    changed = rows.assign(UDI=9999, **{"Product ID": "H99999"})
    np.testing.assert_array_equal(tuned.model.predict(original), tuned.model.predict(changed))
    np.testing.assert_allclose(tuned.model.predict_proba(original), tuned.model.predict_proba(changed),
                               rtol=0, atol=1e-12)


def test_torque_and_tool_wear_are_directional(tuned):
    rows = tuned.test[FEATURES]
    raised = rows.copy()
    raised["Torque [Nm]"] += 8.0
    raised["Tool wear [min]"] += 20
    original = tuned.model.predict_proba(rows)[:, 1]
    changed = tuned.model.predict_proba(raised)[:, 1]
    assert np.all(changed >= original - 1e-12)
