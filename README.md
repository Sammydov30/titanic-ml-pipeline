# Titanic Survival — Production ML Pipeline

> A raw-rows-in, predictions-out ML service: leakage-safe `Pipeline` +
> `ColumnTransformer`, tuned across two model families, packaged with joblib,
> served behind a validated FastAPI, and shipped with Docker + CI (quality
> gate + drift check).
>
> **Result:** tuned model scores **ROC-AUC 0.85** on a held-out test set
> (CV 0.87 → test 0.85), served as a Dockerized API with a CI quality gate at
> **AUC ≥ 0.80**.

> ⚠️ **Scope:** this is a *skills / structure* demo on the public Titanic
> dataset — it shows the Chapter-11 production workflow end to end. It is **not**
> a real business deployment, and the numbers are model metrics, not business
> outcomes. (For the business-framed version on simulated order data, see the
> `delivery-delay-prediction` project.)

## Problem
Given the facts known at check-in — class, sex, age, family aboard, fare, port —
predict whether a passenger survived. The point here is the *engineering*: a
single pipeline that takes raw records and returns calibrated predictions, with
no training/serving skew and no leakage.

## Data
Titanic, 891 passengers, columns `survived, pclass, sex, age, sibsp, parch,
fare, embarked`. Committed under [`data/`](data/) (tiny, for reproducible CI);
see [data/README.md](data/README.md) for source and the "don't commit big data"
note.

## Approach
- **One pipeline, raw → prediction.** `add_features` (family_size, is_alone) →
  `ColumnTransformer`:
  - numeric: `SimpleImputer(median, add_indicator=True)` → `StandardScaler`
  - categorical: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`
  - then the model. Imputers/encoders **learn inside each CV fold**, so there is
    no leakage and no train/serve skew.
- **Model selection.** `RandomizedSearchCV` over **two model families** in one
  search — Logistic Regression (`C`) and Random Forest (`n_estimators`,
  `max_depth`) — scored on ROC-AUC.
- **Honest evaluation.** The test set is scored **once**, after tuning.

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Test accuracy |
|---|---:|---:|---:|
| Baseline (majority class) | — | 0.50 | ~0.62 |
| Logistic Regression | 0.856 | — | — |
| **Random Forest (tuned, winner)** | **0.872** | **0.847** | **0.816** |

CV 0.872 → test 0.847: a small, honest gap — the pipeline generalizes.

## Key decisions
- **No leakage:** every transform (impute, scale, encode) lives *inside* the
  pipeline, so statistics are learned on training folds only.
- **Unknown categories survive:** `OneHotEncoder(handle_unknown="ignore")` means
  an unseen `embarked` value at serve time returns all-zeros instead of crashing.
- **Missingness is a signal:** `add_indicator=True` keeps a `was-age-missing`
  flag column.
- **Model files out of Git:** `models/` is git-ignored; the image trains the
  bundle at build time. In production this would be a model registry.
- **The pickle gotcha:** `add_features` lives in [`src/features.py`](src/features.py),
  an importable module. joblib pickles it *by reference*; move it into
  `train.py` (`__main__`) and a fresh process can't unpickle the bundle. See the
  docstring in `features.py`.

## Run it

```bash
pip install -r requirements.txt

# Train + tune + package a bundle (models/model.joblib)
python -m src.train

# Load the bundle in a fresh process and predict on one raw dict
python -m scripts.load_test

# Drift: PSI of age, train vs test, then vs test+15 years
python -m scripts.drift

# Serve — Swagger UI at http://localhost:8000/docs
uvicorn src.app:app --reload
```

With Docker:

```bash
docker build -t titanic-api .
docker run -p 8000:8000 titanic-api
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass":1,"sex":"female","age":38,"sibsp":1,"parch":0,"fare":71.3,"embarked":"C"}'
# -> {"survived": true, "probability": 0.9x}
```

Invalid input (e.g. `pclass: 5`) is rejected by Pydantic with `422`.

## Repo structure
```
├── src/
│   ├── features.py   # pipeline + add_features (imported by train AND app)
│   ├── train.py      # cross-val, RandomizedSearchCV, test-once, joblib bundle
│   └── app.py        # FastAPI + Pydantic, model loaded once at startup
├── scripts/
│   ├── load_test.py  # fresh-process load + predict (the pickle gotcha)
│   └── drift.py      # Population Stability Index
├── tests/            # schema tests + quality gate (AUC >= 0.80)
├── data/             # tiny committed CSV + download note
├── Dockerfile
└── .github/workflows/ci.yml
```

## Limitations & next steps
- **Tiny, static dataset.** 891 rows; real monitoring/retraining needs volume
  and a time axis. There is no temporal split here because Titanic has no time.
- **No calibration.** Probabilities are uncalibrated; add `CalibratedClassifierCV`
  if thresholds drive decisions.
- **Drift is feature-only.** PSI watches input drift; true monitoring also needs
  *concept* drift (join predictions to outcomes later) and prediction-drift alerts.
- **No registry.** The bundle is a local file; production would use MLflow or a
  model registry with versioning and rollback.
- **Next:** calibrated probabilities, a cost-based threshold, logging every
  prediction for later outcome-join, and an automated retrain-and-promote gate.
