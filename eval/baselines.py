"""Tuned scikit-learn baselines: the yardstick the agent is compared against.

Run:  python -m eval.baselines

For every dataset, a standard, well-tuned "AutoML-lite" recipe:
  * preprocessing: median-impute + scale numbers; most-frequent-impute +
    one-hot encode text/category columns (rare categories grouped)
  * three model families, each tuned with RandomizedSearchCV (5-fold CV):
      classification: LogisticRegression, RandomForest, HistGradientBoosting
      regression:     Ridge,              RandomForest, HistGradientBoosting
  * the family with the best cross-validated score is refit on all the
    training data and scored ONCE on the hidden test set.
No LLM is involved. Same split, same metric as the agent, so the
comparison is like-for-like.
"""
import time

import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autoanalyst.metrics import score
from eval.datasets import DATASETS, EVAL_DIR

PROJECT_ROOT = EVAL_DIR.parent
SEED = 42


def make_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    other = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   max_categories=30, sparse_output=False))]), other),
    ])


def candidates(task):
    """(name, model, hyper-parameter search space, number of settings to try)."""
    if task == "classification":
        return [
            ("LogisticRegression", LogisticRegression(max_iter=3000),
             {"model__C": loguniform(1e-3, 1e2)}, 10),
            ("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=1),
             {"model__n_estimators": [100, 300], "model__max_depth": [None, 6, 12, 20],
              "model__min_samples_leaf": [1, 2, 5], "model__max_features": ["sqrt", 0.5]}, 10),
            ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=SEED),
             {"model__learning_rate": loguniform(0.02, 0.3), "model__max_leaf_nodes": [15, 31, 63],
              "model__min_samples_leaf": [5, 20, 50], "model__l2_regularization": [0.0, 0.1, 1.0]}, 10),
        ]
    return [
        ("Ridge", Ridge(), {"model__alpha": loguniform(1e-3, 1e3)}, 10),
        ("RandomForest", RandomForestRegressor(random_state=SEED, n_jobs=1),
         {"model__n_estimators": [100, 300], "model__max_depth": [None, 6, 12, 20],
          "model__min_samples_leaf": [1, 2, 5], "model__max_features": [1.0, 0.5, "sqrt"]}, 10),
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=SEED),
         {"model__learning_rate": loguniform(0.02, 0.3), "model__max_leaf_nodes": [15, 31, 63],
          "model__min_samples_leaf": [5, 20, 50], "model__l2_regularization": [0.0, 0.1, 1.0]}, 10),
    ]


def run_baseline(d):
    data_dir = PROJECT_ROOT / "data" / d["name"]
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    y_test = pd.read_csv(EVAL_DIR / "labels" / f"{d['name']}.csv")[d["target"]]
    X, y = train.drop(columns=[d["target"]]), train[d["target"]]
    # True/False columns -> 1/0 (scikit-learn's imputer rejects the bool type).
    for df in (X, test):
        for c in df.select_dtypes("bool").columns:
            df[c] = df[c].astype(int)

    if d["task"] == "classification":
        cv, scoring = StratifiedKFold(5, shuffle=True, random_state=SEED), "f1_macro"
    else:
        cv, scoring = KFold(5, shuffle=True, random_state=SEED), "r2"

    started = time.time()
    best = None
    for name, model, space, n_iter in candidates(d["task"]):
        pipe = Pipeline([("prep", make_preprocessor(X)), ("model", model)])
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv, scoring=scoring,
                                    random_state=SEED, n_jobs=-1, refit=True)
        search.fit(X, y)
        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)

    name, search = best
    test_score = score(d["task"], y_test, search.predict(test))
    return {"dataset": d["name"], "task": d["task"],
            "metric": "macro F1" if d["task"] == "classification" else "R²",
            "baseline_model": name, "baseline_cv_score": round(search.best_score_, 4),
            "baseline_test_score": round(test_score, 4),
            "baseline_seconds": round(time.time() - started, 1)}


def main():
    rows = []
    for d in DATASETS:
        rows.append(run_baseline(d))
        r = rows[-1]
        print(f"{r['dataset']:15s} {r['baseline_model']:22s} CV={r['baseline_cv_score']:.4f} "
              f"test={r['baseline_test_score']:.4f} ({r['baseline_seconds']}s)")
    out = PROJECT_ROOT / "results" / "baselines.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
