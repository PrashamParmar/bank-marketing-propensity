from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bank-additional.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"

TARGET = "y"
LEAKY_COLUMNS = ["duration"]

NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

NEVER_CONTACTED_PDAYS = 999


def load_data(path=DATA_PATH):
    return pd.read_csv(path, sep=";")


def add_contact_history(X):
    X = X.copy()
    contacted = X["pdays"] != NEVER_CONTACTED_PDAYS
    X["contacted_before"] = contacted.astype(int)
    X["pdays"] = X["pdays"].where(contacted, 0)
    return X
