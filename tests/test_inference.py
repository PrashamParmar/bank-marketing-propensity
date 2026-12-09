import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app
from features import INPUT_FEATURES
from predict import InvalidRecord, load_model, predict

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def model_and_threshold():
    model, meta = load_model()
    return model, meta["threshold"]


@pytest.fixture
def customer():
    return json.loads((EXAMPLES / "high_propensity.json").read_text())


def test_returns_label_and_probability(customer, model_and_threshold):
    result = predict(customer, *model_and_threshold)[0]
    assert result["prediction"] in {"yes", "no"}
    assert 0.0 <= result["probability"] <= 1.0


def test_example_files_score_as_expected(model_and_threshold):
    high = json.loads((EXAMPLES / "high_propensity.json").read_text())
    low = json.loads((EXAMPLES / "low_propensity.json").read_text())
    high_result, low_result = predict([high, low], *model_and_threshold)
    assert high_result["prediction"] == "yes"
    assert low_result["prediction"] == "no"


def test_duration_is_not_needed(customer, model_and_threshold):
    assert "duration" not in INPUT_FEATURES
    without = predict(customer, *model_and_threshold)[0]
    with_duration = predict({**customer, "duration": 3000}, *model_and_threshold)[0]
    assert without == with_duration


def test_unseen_categories_do_not_crash(model_and_threshold):
    record = json.loads((EXAMPLES / "unseen_categories.json").read_text())
    result = predict(record, *model_and_threshold)[0]
    assert result["unseen_categories"] == {"job": "freelancer", "month": "jan"}
    assert 0.0 <= result["probability"] <= 1.0


def test_missing_field_is_rejected(customer, model_and_threshold):
    del customer["euribor3m"]
    with pytest.raises(InvalidRecord, match="euribor3m"):
        predict(customer, *model_and_threshold)


def test_non_numeric_value_is_rejected(customer, model_and_threshold):
    customer["age"] = "sixty"
    with pytest.raises(InvalidRecord, match="age"):
        predict(customer, *model_and_threshold)


def test_api_predict(customer, model_and_threshold):
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/predict", json=customer)
        assert response.status_code == 200
        assert response.json() == predict(customer, *model_and_threshold)[0]

        incomplete = {k: v for k, v in customer.items() if k != "poutcome"}
        assert client.post("/predict", json=incomplete).status_code == 422
