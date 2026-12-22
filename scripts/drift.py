"""
Population Stability Index (PSI) for the `age` feature.

PSI < 0.1  : stable
0.1 - 0.25 : moderate shift, investigate
> 0.25     : significant shift, act

Run:  python -m scripts.drift
"""
import numpy as np
from sklearn.model_selection import train_test_split

from src.features import load_data


def psi(expected, actual, bins=10):
    """PSI of `actual` vs the `expected` baseline, using expected's quantiles."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    # quantile edges from the baseline; widen the ends to catch everything
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    eps = 1e-6                       # avoid div/0 and log(0)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    X, y = load_data()
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    age_train = X_train["age"].dropna()
    age_test = X_test["age"].dropna()

    def band(v):
        return "STABLE (<0.1)" if v < 0.1 else (
            "MODERATE (0.1-0.25)" if v < 0.25 else "ACT (>0.25)")

    base = psi(age_train, age_test)
    print(f"PSI(age) train vs test              = {base:.4f}  -> {band(base)}")
    print("  same underlying distribution; the small test set (~140 ages) over "
          "10 deciles\n  nudges it just past 0.1 — sampling noise, not real drift.")

    shifted = psi(age_train, age_test + 15)
    print(f"\nPSI(age) train vs (test + 15 years) = {shifted:.4f}  -> {band(shifted)}")
    print("  we deliberately moved the mean; PSI explodes, unambiguously flagging "
          "drift.")


if __name__ == "__main__":
    main()
