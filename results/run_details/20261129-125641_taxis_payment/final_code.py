import os
import json
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from joblib import dump

def main():
    train_path = "/data/train.csv"
    test_path = "/data/test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    target_col = "payment"
    
    # Feature engineering / datetime parsing
    for df in [train_df, test_df]:
        if 'pickup' in df.columns:
            df['pickup'] = pd.to_datetime(df['pickup'], errors='coerce')
            df['pickup_hour'] = df['pickup'].dt.hour
            df['pickup_dayofweek'] = df['pickup'].dt.dayofweek
            df.drop(columns=['pickup'], inplace=True, errors='ignore')
        if 'dropoff' in df.columns:
            df['dropoff'] = pd.to_datetime(df['dropoff'], errors='coerce')
            df['dropoff_hour'] = df['dropoff'].dt.hour
            df['dropoff_dayofweek'] = df['dropoff'].dt.dayofweek
            df.drop(columns=['dropoff'], inplace=True, errors='ignore')

    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]
    
    X_test = test_df.copy()
    
    numeric_features = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), categorical_features)
        ]
    )
    
    models = {
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000, n_jobs=1),
        "RandomForest": RandomForestClassifier(random_state=42, n_jobs=1, n_estimators=100),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }
    
    best_score = -1
    best_model_name = None
    best_model = None
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_score = np.mean(scores)
        print(f"Model: {name} - CV macro F1: {mean_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model = pipeline

    print(f"CV_SCORE: {best_score:.5f}")
    
    # Train on all training data
    best_model.fit(X, y)
    
    # Predict test data
    predictions = best_model.predict(X_test)
    
    os.makedirs("/output", exist_ok=True)
    
    pred_df = pd.DataFrame({"prediction": predictions})
    pred_df.to_csv("/output/predictions.csv", index=False)
    
    # Extract feature importances if possible
    top_features = []
    try:
        cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        encoded_cat_features = list(cat_encoder.get_feature_names_out(categorical_features))
        all_features = numeric_features + encoded_cat_features
        
        classifier = best_model.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            sorted_idx = np.argsort(importances)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_features[idx], float(importances[idx])])
        elif hasattr(classifier, 'coef_'):
            importances = np.abs(classifier.coef_[0])
            sorted_idx = np.argsort(importances)[::-1]
            for idx in sorted_idx[:10]:
                top_features.append([all_features[idx], float(importances[idx])])
    except Exception as e:
        print(f"Could not extract feature importances: {e}")

    insights = {
        "model": best_model_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values in categorical/numeric columns via imputation, parsed pickup/dropoff datetimes into hours and day of week, used one-hot encoding for categorical variables."
    }
    
    with open("/output/insights.json", "w") as f:
        json.dump(insights, f, indent=2)

if __name__ == "__main__":
    main()
