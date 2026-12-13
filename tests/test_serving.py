import pytest
from pydantic import ValidationError

from src.api import PredictionInput


VALID = {
    "Type": "M", "Air temperature [K]": 300, "Process temperature [K]": 310,
    "Rotational speed [rpm]": 1450, "Torque [Nm]": 42, "Tool wear [min]": 120,
}


def test_valid_payload_uses_training_feature_names():
    assert PredictionInput.model_validate(VALID).model_dump(mode="json", by_alias=True) == VALID


@pytest.mark.parametrize("column,value", [
    ("Torque [Nm]", -4), ("Air temperature [K]", 25), ("Tool wear [min]", 301),
    ("Rotational speed [rpm]", 999), ("Type", "XL"),
])
def test_day1_contract_rejects_bad_inputs(column, value):
    with pytest.raises(ValidationError):
        PredictionInput.model_validate({**VALID, column: value})
