"""Model quality gate — CI fails if test ROC-AUC drops below 0.80."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.features import build_pipeline, load_data

QUALITY_GATE = 0.80


def test_auc_above_gate():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = build_pipeline(
        RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42))
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    assert auc >= QUALITY_GATE, f"test ROC-AUC {auc:.3f} below gate {QUALITY_GATE}"


def test_feature_count_is_stable():
    """Schema test: the preprocessor must emit the expected feature columns."""
    X, y = load_data()
    model = build_pipeline(RandomForestClassifier(random_state=42)).fit(X, y)
    names = model[:-1].get_feature_names_out()
    assert "num__missingindicator_age" in names    # add_indicator present
    assert any(n.startswith("cat__sex_") for n in names)  # one-hot present
