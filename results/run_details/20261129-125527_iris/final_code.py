import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from joblib import dump

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    target_col = "species"
    
    # Drop useless columns if any (none identified here besides target)
    X = df_train.drop(columns=[target_col])
    y = df_train[target_col]
    
    X_test = df_test.copy()
    
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    
    models = {
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
        "RandomForest": RandomForestClassifier(random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -1
    best_model_name = ""
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])
        
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1_macro", n_jobs=1)
        mean_score = scores.mean()
        
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model = pipeline
            
    print(f"CV_SCORE: {best_score:.4f}")
    
    # Train on all training data
    best_model.fit(X, y)
    
    # Predict on test data
    preds = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    pd.DataFrame({"prediction": preds}).to_csv("/output/predictions.csv", index=False)
    
    # Feature importances if available
    top_features = []
    classifier = best_model.named_steps["classifier"]
    
    # Get feature names after preprocessing
    num_names = numeric_features
    cat_names = []
    if categorical_features and hasattr(best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"], "get_feature_names_out"):
        cat_names = best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features).tolist()
    all_feature_names = num_names + cat_names
    
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        if len(importances) == len(all_feature_names):
            sorted_idx = np.argsort(importances)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_feature_names[idx], float(importances[idx])])
    elif hasattr(classifier, "coef_"):
        # For multi-class, coef_ can be shape (n_classes, n_features)
        coefs = np.mean(np.abs(classifier.coef_), axis=0)
        if len(coefs) == len(all_feature_names):
            sorted_idx = np.argsort(coefs)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_feature_names[idx], float(coefs[idx])])
                
    insights = {
        "model": best_model_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values with imputation and scaled numeric features."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
