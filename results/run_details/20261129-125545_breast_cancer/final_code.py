import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    target = "diagnosis"
    
    # Drop ID-like or useless columns if any (none obvious here except index if present, but let's check)
    id_cols = [c for c in train_df.columns if 'id' in c.lower()]
    drop_cols = id_cols + [target]
    
    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    y_train = train_df[target]
    
    X_test = test_df.drop(columns=[c for c in id_cols if c in test_df.columns])
    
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
        ]
    )
    
    models = {
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000, n_jobs=1),
        "RandomForest": RandomForestClassifier(random_state=42, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -1
    best_model_name = None
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_score = scores.mean()
        
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model = pipeline
            
    print(f"CV_SCORE: {best_score:.5f}")
    
    # Train on all data
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    # Save predictions
    pred_df = pd.DataFrame({"prediction": predictions})
    pred_df.to_csv("/output/predictions.csv", index=False)
    
    # Extract feature importances if available
    top_features = []
    classifier = best_model.named_steps['classifier']
    
    # Get feature names after preprocessing
    # Numerical features + one-hot encoded categorical features
    cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    if categorical_features:
        encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features).tolist()
    else:
        encoded_cat_features = []
    all_feature_names = numeric_features + encoded_cat_features
    
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        if len(importances) == len(all_feature_names):
            sorted_idx = np.argsort(importances)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_feature_names[idx], float(importances[idx])])
    elif hasattr(classifier, "coef_"):
        # For logistic regression, take mean absolute coefficient across classes or just use first
        coefs = np.mean(np.abs(classifier.coef_), axis=0)
        if len(coefs) == len(all_feature_names):
            sorted_idx = np.argsort(coefs)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_feature_names[idx], float(coefs[idx])])
                
    insights = {
        "model": best_model_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values using median/constant imputation, scaled numerical features, and used OneHotEncoder for categorical features."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
