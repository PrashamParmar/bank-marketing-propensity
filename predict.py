import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd

from features import CATEGORICAL_FEATURES, INPUT_FEATURES, LEAKY_COLUMNS, META_PATH, MODEL_PATH, NUMERIC_FEATURES


class InvalidRecord(ValueError):
    pass


def load_model(model_path=MODEL_PATH, meta_path=META_PATH):
    model = joblib.load(model_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    return model, meta


def known_categories(model):
    encoder = model.named_steps["prep"].named_transformers_["cat"]
    return {col: set(values) for col, values in zip(CATEGORICAL_FEATURES, encoder.categories_)}


def to_frame(records):
    frame = pd.DataFrame(records)
    missing = [col for col in INPUT_FEATURES if col not in frame.columns]
    if missing:
        raise InvalidRecord(f"missing required fields: {', '.join(missing)}")

    frame = frame[INPUT_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        values = pd.to_numeric(frame[col], errors="coerce")
        if values.isna().any():
            raise InvalidRecord(f"'{col}' must be a number")
        frame[col] = values
    for col in CATEGORICAL_FEATURES:
        if frame[col].isna().any():
            raise InvalidRecord(f"'{col}' must not be empty")
        frame[col] = frame[col].astype(str).str.strip().str.lower()
    return frame


def as_records(data):
    records = [data] if isinstance(data, dict) else data
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise InvalidRecord("expected a JSON object or a non-empty list of objects")
    return records


def predict(data, model, threshold):
    frame = to_frame(as_records(data))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        proba = model.predict_proba(frame)[:, 1]

    categories = known_categories(model)
    results = []
    for (_, row), p in zip(frame.iterrows(), proba):
        result = {
            "prediction": "yes" if p >= threshold else "no",
            "probability": round(float(p), 4),
            "threshold": threshold,
        }
        unseen = {col: row[col] for col in CATEGORICAL_FEATURES if row[col] not in categories[col]}
        if unseen:
            result["unseen_categories"] = unseen
        results.append(result)
    return results


def read_input(source):
    if source == "-":
        return json.load(sys.stdin)
    with open(source, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Predict term deposit subscription for customer records.")
    parser.add_argument("input", help="JSON file with one record or a list of records ('-' reads stdin)")
    parser.add_argument("--threshold", type=float, help="override the threshold saved at training time")
    args = parser.parse_args()

    try:
        data = read_input(args.input)
        records = as_records(data)
    except (OSError, json.JSONDecodeError, InvalidRecord) as err:
        sys.exit(f"could not read input: {err}")

    ignored = sorted({col for row in records for col in LEAKY_COLUMNS if col in row})
    if ignored:
        print(f"note: ignoring {', '.join(ignored)} - not known before the call", file=sys.stderr)

    model, meta = load_model()
    threshold = args.threshold if args.threshold is not None else meta["threshold"]

    try:
        results = predict(records, model, threshold)
    except InvalidRecord as err:
        sys.exit(f"invalid record: {err}")

    print(json.dumps(results if isinstance(data, list) else results[0], indent=2))


if __name__ == "__main__":
    main()
