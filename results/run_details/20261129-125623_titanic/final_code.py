import os
import json
import pandas as pd
import numpy as np

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from joblib import dump

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    target_col = "survived"
    
    # Drop useless or redundant columns based on data profile (e.g., 'deck' is 77.7% missing, 'class' is duplicate of pclass, 'embark_town' duplicate of embarked)
    drop_cols = ['deck', 'class', 'embark_town']
    
    for col in drop_cols:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])
            
    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]
    
    X_test = test_df.copy()
    if target_col in X_test.columns:
        X_test = X_test.drop(columns=[target_col])
        
    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64', 'bool']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Preprocessing pipelines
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
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    models = {
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000, n_jobs=1),
        "RandomForest": RandomForestClassifier(random_state=42, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -1
    best_model_name = ""
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_score = scores.mean()
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model = pipeline
            
    print(f"CV_SCORE: {best_score:.5f}")
    
    # Train on all data
    best_model.fit(X, y)
    
    # Predict test data
    preds = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    # Save predictions
    preds_df = pd.DataFrame({"prediction": preds})
    preds_df.to_csv("/output/predictions.csv", index=False)
    
    # Extract feature importances if available
    top_features = []
    try:
        classifier = best_model.named_steps['classifier']
        ohe = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        cat_feature_names = list(ohe.get_feature_names_out(categorical_cols))
        all_features = numeric_cols + cat_feature_names
        
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feat_imp[:10]]
        elif hasattr(classifier, 'coef_'):
            importances = np.abs(classifier.coef_[0])
            feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feat_imp[:10]]
    except Exception:
        pass

    insights = {
        "model": best_model_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Dropped 'deck' due to high missingness (77.7%), and redundant columns 'class' and 'embark_town'. Used median/most_frequent imputation and standard scaling."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
