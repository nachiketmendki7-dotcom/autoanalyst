import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    target_col = "digit"
    
    # Drop useless constant columns
    useless_cols = ['pixel_0_0', 'pixel_4_0', 'pixel_4_7']
    
    X = train_df.drop(columns=[target_col] + [c for c in useless_cols if c in train_df.columns])
    y = train_df[target_col]
    
    X_test = test_df.drop(columns=[c for c in useless_cols if c in test_df.columns])
    
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='drop'
    )
    
    models = {
        "RandomForest": RandomForestClassifier(random_state=42, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000)
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -1
    best_name = ""
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_score = scores.mean()
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline
            
    print(f"CV_SCORE: {best_score:.5f}")
    
    # Train on full train data
    best_model.fit(X, y)
    preds = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    # Save predictions
    sub = pd.DataFrame({"prediction": preds})
    sub.to_csv("/output/predictions.csv", index=False)
    
    # Extract top features
    classifier = best_model.named_steps['classifier']
    top_features = []
    
    # Get feature names after preprocessing
    num_names = numeric_features
    cat_names = []
    if categorical_features and hasattr(best_model.named_steps['preprocessor'].named_transformers_['cat'], 'get_feature_names_out'):
        cat_names = best_model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features).tolist()
    all_feature_names = num_names + cat_names
    
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        if len(importances) == len(all_feature_names):
            indices = np.argsort(importances)[::-1][:10]
            top_features = [[all_feature_names[i], float(importances[i])] for i in indices]
    elif hasattr(classifier, "coef_"):
        # For multi-class, coef_ is shape (n_classes, n_features). Take mean absolute.
        importances = np.mean(np.abs(classifier.coef_), axis=0)
        if len(importances) == len(all_feature_names):
            indices = np.argsort(importances)[::-1][:10]
            top_features = [[all_feature_names[i], float(importances[i])] for i in indices]
            
    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Dropped constant/useless pixel columns (pixel_0_0, pixel_4_0, pixel_4_7). Used StandardScaler and cross-validation inside Pipeline."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
