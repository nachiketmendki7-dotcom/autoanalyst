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

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    target_col = "cultivar"
    
    # Drop ID-like columns if any (none obvious here, all seem like features)
    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]
    
    X_test = test_df.copy()
    
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), categorical_features)
        ]
    )
    
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = -1
    best_name = None
    best_model = None
    
    for name, model in models.items():
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_score = scores.mean()
        
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline
            
    print(f"CV_SCORE: {best_score:.4f}")
    
    # Train on all training data
    best_model.fit(X, y)
    
    # Predict test data
    predictions = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    pred_df = pd.DataFrame({"prediction": predictions})
    pred_df.to_csv("/output/predictions.csv", index=False)
    
    # Extract top features if available
    top_features = []
    classifier = best_model.named_steps['classifier']
    
    # Get feature names from preprocessor
    num_names = numeric_features
    # For categorical after OHE, it's more complex, but let's handle if needed
    cat_names = []
    if categorical_features and hasattr(best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'], 'get_feature_names_out'):
        cat_names = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features).tolist()
    
    all_feature_names = num_names + cat_names
    
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        if len(importances) == len(all_feature_names):
            sorted_idx = np.argsort(importances)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_feature_names[idx], float(importances[idx])])
    elif hasattr(classifier, "coef_"):
        # For logistic regression, take mean absolute coef across classes
        coefs = np.mean(np.abs(classifier.coef_), axis=0)
        if len(coefs) == len(all_feature_names):
            sorted_idx = np.argsort(coefs)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_feature_names[idx], float(coefs[idx])])
                
    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values with imputation, scaled numeric features, used StratifiedKFold cross-validation."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
