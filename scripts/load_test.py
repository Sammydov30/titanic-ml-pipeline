"""
Load the saved bundle in a FRESH process and predict on one raw dict.

Run from the repo root:  python -m scripts.load_test

This works because `add_features` lives in the importable module src.features,
so joblib can resolve the pickled reference. Move add_features into src/train.py
and this load raises AttributeError / ModuleNotFoundError — the section-3 gotcha.
"""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


def main():
    bundle = joblib.load(MODEL_PATH)        # <- unpickles src.features.add_features
    model = bundle["model"]
    print("loaded bundle created:", bundle["created_utc"])
    print("library versions     :", bundle["versions"])
    print("test metrics         :", bundle["metrics"])

    passenger = {
        "pclass": 3, "sex": "male", "age": 22.0,
        "sibsp": 1, "parch": 0, "fare": 7.25, "embarked": "S",
    }
    row = pd.DataFrame([passenger])[bundle["raw_columns"]]
    proba = float(model.predict_proba(row)[0, 1])
    print(f"\nraw input: {passenger}")
    print(f"survival probability = {proba:.3f} -> "
          f"{'SURVIVED' if proba >= 0.5 else 'DIED'}")


if __name__ == "__main__":
    main()
