"""Checking and scoring the predictions the agent produces.

These run on OUR side, outside the sandbox. The agent never sees the true
test labels, so it cannot grade its own homework.
"""
import pandas as pd
from sklearn.metrics import f1_score, r2_score


def _as_comparable(values):
    """Make labels comparable: 1, 1.0 and "1" should all count as the same class."""
    s = pd.Series(values)
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(float)
    return s.astype(str).str.strip()


def check_predictions(pred_path, n_test, task, train_target):
    """Return a list of problems with predictions.csv (empty list = all good)."""
    if not pred_path.exists():
        return ["No /output/predictions.csv was written."]
    try:
        pred = pd.read_csv(pred_path)
    except Exception as e:  # unreadable or empty file
        return [f"/output/predictions.csv could not be read: {e}"]

    if "prediction" not in pred.columns:
        return [f"predictions.csv must have a column named 'prediction'; "
                f"found columns {list(pred.columns)[:10]}."]
    p = pred["prediction"]
    problems = []
    if len(p) != n_test:
        problems.append(f"predictions.csv has {len(p)} rows but test.csv has {n_test} rows.")
    if p.isna().any():
        problems.append(f"{int(p.isna().sum())} predictions are empty (NaN).")
    if task == "classification" and not p.isna().any():
        unknown = set(_as_comparable(p)) - set(_as_comparable(train_target.dropna()))
        if unknown:
            problems.append(f"Predicted labels {sorted(map(str, unknown))[:5]} never appear in the "
                            f"training target. Predict the original class labels.")
    if task == "regression" and pd.to_numeric(p, errors="coerce").isna().any():
        problems.append("Some regression predictions are not numbers.")
    return problems


def score(task, y_true, y_pred):
    """Macro F1 for classification, R² for regression (higher is better)."""
    if task == "classification":
        return float(f1_score(_as_comparable(y_true), _as_comparable(y_pred), average="macro"))
    return float(r2_score(pd.to_numeric(pd.Series(y_true)), pd.to_numeric(pd.Series(y_pred))))
