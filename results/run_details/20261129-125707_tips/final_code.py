import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
import joblib

def main():
    # 1. Load data
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    target_col = "tip"
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.copy()
    
    # Identify column types
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Preprocessor
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    # 2. Compare models
    models = {
        "Ridge": Ridge(random_state=42),
        "RandomForest": RandomForestRegressor(random_state=42, n_jobs=1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42)
    }
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -float('inf')
    best_name = None
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='r2', n_jobs=1)
        mean_score = scores.mean()
        print(f"Model: {name} - CV R2: {mean_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline

    print(f"CV_SCORE: {best_score:.5f}")
    
    # 3. Train best model on all training data & predict test
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    # Save predictions
    pred_df = pd.DataFrame({"prediction": predictions})
    pred_df.to_csv("/output/predictions.csv", index=False)
    
    # Extract feature importances if available
    top_features = []
    try:
        cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        encoded_cat_features = list(cat_encoder.get_feature_names_out(categorical_features))
        all_features = numeric_features + encoded_cat_features
        
        if hasattr(best_model.named_steps['model'], 'feature_importances_'):
            importances = best_model.named_steps['model'].feature_importances_
            feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[str(f), float(imp)] for f, imp in feat_imp[:10]]
        elif hasattr(best_model.named_steps['model'], 'coef_'):
            coefs = best_model.named_steps['model'].coef_
            feat_imp = sorted(zip(all_features, np.abs(coefs)), key=lambda x: x[1], reverse=True)
            top_features = [[str(f), float(imp)] for f, imp in feat_imp[:10]]
    except Exception as e:
        top_features = []

    # 4. Save insights.json
    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values via median/most_frequent imputation and categorical encoding using OneHotEncoder."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
