import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import joblib

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    target_col = "disease_progression"
    
    # Identify features
    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]
    X_test = df_test.copy()
    
    # Drop ID-like columns if any (none explicitly listed, but let's check)
    id_cols = [c for c in X_train.columns if 'id' in c.lower()]
    X_train = X_train.drop(columns=id_cols)
    X_test = X_test.drop(columns=id_cols)
    
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    models = {
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "Lasso": Lasso(alpha=0.1, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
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
        
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='r2')
        mean_score = scores.mean()
        
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline
            
    print(f"CV_SCORE: {best_score:.5f}")
    
    # Train on all training data
    best_model.fit(X_train, y_train)
    
    # Predict test
    predictions = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    # Save predictions
    pd.DataFrame({"prediction": predictions}).to_csv("/output/predictions.csv", index=False)
    
    # Extract feature importance if possible
    top_features = []
    try:
        # Get feature names from preprocessor
        cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        if categorical_features:
            cat_out_features = cat_encoder.get_feature_names_out(categorical_features).tolist()
        else:
            cat_out_features = []
        all_features = numeric_features + cat_out_features
        
        if best_name in ["Ridge", "Lasso"]:
            importances = best_model.named_steps['model'].coef_
            sorted_idx = np.argsort(np.abs(importances))[::-1]
            top_features = [[all_features[i], float(importances[i])] for i in sorted_idx[:10]]
        elif best_name == "RandomForest":
            importances = best_model.named_steps['model'].feature_importances_
            sorted_idx = np.argsort(importances)[::-1]
            top_features = [[all_features[i], float(importances[i])] for i in sorted_idx[:10]]
    except Exception as e:
        top_features = [["error_extracting", 0.0]]
        
    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Used median imputation, standard scaling for numerics, and OneHotEncoding for categoricals inside a robust scikit-learn Pipeline."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
