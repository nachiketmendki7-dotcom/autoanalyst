import json
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score, KFold

def main():
    # 1. Load the data
    train_df = pd.read_csv('/data/train.csv')
    test_df = pd.read_csv('/data/test.csv')

    target_col = 'median_house_value'
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.copy()

    # Identify feature types
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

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
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # 2. Compare models
    models = {
        'Ridge': Ridge(),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }

    best_score = -float('inf')
    best_name = None
    best_model = None

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('regressor', model)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='r2', n_jobs=1)
        mean_score = scores.mean()
        print(f"Model {name} CV R2: {mean_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = pipeline

    print(f"CV_SCORE: {best_score:.5f}")

    # 3. Train best model on all training data and predict test data
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)

    os.makedirs('/output', exist_ok=True)
    
    # Save predictions
    pred_df = pd.DataFrame({'prediction': predictions})
    pred_df.to_csv('/output/predictions.csv', index=False)

    # Extract feature importances if available
    top_features = []
    try:
        regressor = best_model.named_steps['regressor']
        cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        encoded_cat_features = list(cat_encoder.get_feature_names_out(categorical_features))
        all_features = numeric_features + encoded_cat_features
        
        if hasattr(regressor, 'feature_importances_'):
            importances = regressor.feature_importances_
            feature_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feature_imp[:10]]
        elif hasattr(regressor, 'coef_'):
            coefs = np.abs(regressor.coef_)
            feature_imp = sorted(zip(all_features, coefs), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feature_imp[:10]]
    except Exception as e:
        print(f"Could not extract feature importances: {e}")

    # Save insights
    insights = {
        "model": best_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values using median/constant imputation, scaled numerical features, and one-hot encoded categorical variables."
    }

    with open('/output/insights.json', 'w') as f:
        json.dump(insights, f, indent=2)

if __name__ == '__main__':
    main()
