"""Reproducible population resistance forecasting experiment (not clinical prediction)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ecdc_2016_2020.json"
KEYS = ["country", "pathogen", "drug"]
NUMS = ["lag1", "lag2", "change"]
FEATURES = KEYS + NUMS
SEED = 42

def load_data():
    return pd.read_json(DATA).sort_values(KEYS + ["year"]).reset_index(drop=True)

def make_features(data):
    """Use ONLY previous consecutive years: predict y_t from y_(t-1), y_(t-2)."""
    df = data.sort_values(KEYS + ["year"]).copy()
    groups = df.groupby(KEYS)
    df["lag1"] = groups.rate.shift(1)
    df["lag2"] = groups.rate.shift(2)
    df["previous_year"] = groups.year.shift(1)
    df["previous2_year"] = groups.year.shift(2)
    df = df[(df.year - df.previous_year == 1) &
            (df.year - df.previous2_year == 2)].copy()
    df["change"] = df.lag1 - df.lag2
    return df.reset_index(drop=True)

def candidates():
    return {
        "Ridge regression": make_pipeline(
            ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KEYS),
                               ("numeric", StandardScaler(), NUMS)]),
            Ridge(alpha=10.0)),
        "Random forest": make_pipeline(
            ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KEYS)],
                              remainder="passthrough"),
            RandomForestRegressor(n_estimators=180, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
    }

def score(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred)))}

def predict(model, rows):
    return np.clip(model.predict(rows[FEATURES]), 0, 100)

def train(data=None):
    if data is None:
        data = load_data()
    df = make_features(data)
    development, validation, test = (df[df.year == y].copy() for y in (2018, 2019, 2020))
    # Pre-register the candidates above. Select based on 2019 only, no test tuning.
    validation_scores = {"Persistence": score(validation.rate, validation.lag1)}
    for name, estimator in candidates().items():
        estimator.fit(development[FEATURES], development.rate)
        validation_scores[name] = score(validation.rate, predict(estimator, validation))
    chosen = min(validation_scores, key=lambda k: validation_scores[k]["mae"])
    best_ml = min((k for k in validation_scores if k != "Persistence"),
                  key=lambda k: validation_scores[k]["mae"])

    train_rows = pd.concat([development, validation], ignore_index=True)
    predictions = {"Persistence": test.lag1.to_numpy()}
    for name, estimator in candidates().items():
        estimator.fit(train_rows[FEATURES], train_rows.rate)
        predictions[name] = predict(estimator, test)
    test_scores = {name: score(test.rate, pred) for name, pred in predictions.items()}
    ledger = test[KEYS + ["year", "n", "rate", "lag1", "lag2", "change"]].copy()
    for name, pred in predictions.items():
        ledger[name] = pred
        ledger[name + " absolute error"] = abs(ledger.rate - pred)
    report = {
        "raw_rows": len(data), "countries": int(data.country.nunique()),
        "development_rows": len(development), "validation_rows": len(validation),
        "refit_rows": len(train_rows), "test_rows": len(test),
        "validation_year": 2019, "test_year": 2020,
        "best_ml_by_validation": best_ml, "selected_by_validation": chosen,
        "validation": validation_scores, "test": test_scores,
        "ml_beats_baseline_on_test": test_scores[best_ml]["mae"] < test_scores["Persistence"]["mae"],
        "seed": SEED, "scope": "Historical EARS-Net population-level invasive-isolate resistance percentages"
    }
    return report, ledger

def save_results():
    report, ledger = train()
    (ROOT / "data" / "model_report.json").write_text(json.dumps(report, indent=2))
    ledger.to_csv(ROOT / "data" / "model_holdout.csv", index=False)
    return report

if __name__ == "__main__":
    print(json.dumps(save_results(), indent=2))
