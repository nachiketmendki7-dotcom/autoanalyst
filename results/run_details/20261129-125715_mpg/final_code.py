import json
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

def main():
    # 1. Load data
    train_df = pd.read_csv('/data/train.csv')
    test_df = pd.read_csv('/data/test.csv')

    target_col = 'mpg'
    
    # Drop useless columns (e.g., 'name' has too many distinct values, likely ID-like)
    drop_cols = ['name']
    
    X = train_df.drop(columns=[target_col] + drop_cols)
    y = train_df[target_col]
    X_test = test_df.drop(columns=drop_cols, errors='ignore')

    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # Preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    # 2. Compare models
    models = {
        'Ridge': Ridge(),
        'RandomForest': RandomForestRegressor(random_state=42, n_jobs=1),
        'GradientBoosting': GradientBoostingRegressor(random_state=42)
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
        
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2', n_jobs=1)
        mean_score = scores.mean()
        
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline

    print(f"CV_SCORE: {best_score:.4f}")

    # 3. Train on all training data
    best_model.fit(X, y)

    # 4. Predict on test data
    preds = best_model.predict(X_test)

    os.makedirs('/output', exist_ok=True)
    pd.DataFrame({'prediction': preds}).to_csv('/output/predictions.csv', index=False)

    # 5. Extract top features
    # Get feature names from preprocessor
    cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    encoded_cat_cols = list(cat_encoder.get_feature_names_out(categorical_cols)) if categorical_cols else []
    all_feature_names = numeric_cols + encoded_cat_cols

    top_features = []
    regressor = best_model.named_steps['model']
    if hasattr(regressor, 'feature_importances_'):
        importances = regressor.feature_importances_
        sorted_idx = np.argsort(importances)[::-1]
        for idx in sorted_idx[:10]:
            if idx < len(all_feature_names):
                top_features.append([all_feature_names[idx], float(importances[idx])])
    elif hasattr(regressor, 'coef_'):
        coefs = np.abs(regressor.coef_)
        sorted_idx = np.argsort(coefs)[::-1]
        for idx in sorted_idx[:10]:
            if idx < len(all_feature_names):
                top_features.append([all_feature_names[idx], float(coefs[idx])])

    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values in horsepower using median imputation, scaled numeric features, one-hot encoded categorical variables (origin), and dropped the high-cardinality 'name' column."
    }

    with open('/output/insights.json', 'w') as f:
        json.dump(insights, f, indent=2)

if __name__ == '__main__':
    main()
