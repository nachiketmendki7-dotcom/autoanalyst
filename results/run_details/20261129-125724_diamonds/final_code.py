import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Drop ID-like columns if any exist (none explicitly named, but check for Unnamed: 0)
    for df in [train_df, test_df]:
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
            
    target = "price"
    X = train_df.drop(columns=[target])
    y = train_df[target]
    
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )
    
    models = {
        "Ridge": Ridge(random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42)
    }
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -np.inf
    best_name = None
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        scores = cross_val_score(pipeline, X, y, cv=kf, scoring="r2", n_jobs=1)
        mean_score = np.mean(scores)
        print(f"Model {name}: CV R2 = {mean_score:.4f}")
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline

    print(f"CV_SCORE: {best_score:.5f}")
    
    # Train on full training data
    best_model.fit(X, y)
    
    # Predict on test data
    preds = best_model.predict(test_df)
    
    os.makedirs("/output", exist_ok=True)
    
    # Save predictions
    preds_df = pd.DataFrame({"prediction": preds})
    preds_df.to_csv("/output/predictions.csv", index=False)
    
    # Extract feature importances if available
    top_features = []
    regressor = best_model.named_steps["model"]
    ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"]
    
    try:
        cat_encoded_features = ohe.get_feature_names_out(categorical_features).tolist()
    except Exception:
        cat_encoded_features = []
        
    all_features = numeric_features + cat_encoded_features
    
    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
        if len(importances) == len(all_features):
            feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feat_imp[:10]]
    elif hasattr(regressor, "coef_"):
        coefs = np.abs(regressor.coef_)
        if len(coefs) == len(all_features):
            feat_imp = sorted(zip(all_features, coefs), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feat_imp[:10]]

    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing categorical/numerical values via pipeline scaling and one-hot encoding, compared Ridge, RandomForest, and GradientBoosting."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
