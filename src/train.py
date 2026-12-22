"""
Train, tune, and package the Titanic survival model.

Steps (Chapter 11 drill):
  1. cross_val_score on the pipeline + print get_feature_names_out()
  2. RandomizedSearchCV over TWO model types and their model__ params
  3. score the best estimator on the test set ONCE (honest reporting)
  4. joblib.dump a bundle: model + library versions + metrics

Run:  python -m src.train
"""
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import (RandomizedSearchCV, cross_val_score,
                                     train_test_split)

from src.features import RAW_COLUMNS, build_pipeline, load_data

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # --- 1. cross-val + feature names --------------------------------------
    base = build_pipeline(LogisticRegression(max_iter=1000))
    cv = cross_val_score(base, X_train, y_train, cv=5, scoring="roc_auc")
    print(f"baseline logistic CV ROC-AUC = {cv.mean():.4f} (+/- {cv.std():.4f})")
    base.fit(X_train, y_train)
    names = base[:-1].get_feature_names_out()
    print(f"\nget_feature_names_out() -> {len(names)} features:")
    print(list(names))

    # --- 2. RandomizedSearchCV over two model types ------------------------
    search = RandomizedSearchCV(
        build_pipeline(LogisticRegression(max_iter=1000)),
        param_distributions=[
            {"model": [LogisticRegression(max_iter=1000)],
             "model__C": loguniform(1e-2, 1e2)},
            {"model": [RandomForestClassifier(random_state=42)],
             "model__n_estimators": randint(100, 400),
             "model__max_depth": [3, 5, 8, None]},
        ],
        n_iter=20, scoring="roc_auc", cv=5, random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print(f"\nbest model: {best['model'].__class__.__name__}")
    print(f"best params: {search.best_params_}")
    print(f"CV ROC-AUC (best): {search.best_score_:.4f}")

    # --- 3. score on the test set ONCE -------------------------------------
    proba = best.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, proba)
    test_acc = accuracy_score(y_test, best.predict(X_test))
    print(f"\nHONEST TEST SCORE  ROC-AUC = {test_auc:.4f}  accuracy = {test_acc:.4f}")
    print(f"(CV {search.best_score_:.3f} -> test {test_auc:.3f})")

    # --- 4. package a bundle -----------------------------------------------
    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "model": best,
        "raw_columns": RAW_COLUMNS,
        "feature_names": list(best[:-1].get_feature_names_out()),
        "metrics": {"cv_roc_auc": float(search.best_score_),
                    "test_roc_auc": float(test_auc),
                    "test_accuracy": float(test_acc)},
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nsaved bundle -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
