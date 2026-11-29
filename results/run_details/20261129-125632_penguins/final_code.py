import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import joblib

def main():
    # 1. Load data
    train_df = pd.read_csv('/data/train.csv')
    test_df = pd.read_csv('/data/test.csv')
    
    target_col = 'species'
    
    # Drop ID-like columns if any (none explicitly listed, but let's check)
    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]
    
    X_test = test_df.copy()
    
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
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
    
    # 2. Compare models
    models = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
        'RandomForest': RandomForestClassifier(random_state=42),
        'GradientBoosting': GradientBoostingClassifier(random_state=42)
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
        
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_score = scores.mean()
        
        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_model = pipeline

    print(f"CV_SCORE: {best_score:.5f}")
    
    # 4. Train best model on all training data and predict test data
    best_model.fit(X, y)
    preds = best_model.predict(X_test)
    
    os.makedirs('/output', exist_ok=True)
    
    pred_df = pd.DataFrame({'prediction': preds})
    pred_df.to_csv('/output/predictions.csv', index=False)
    
    # Extract feature importances if available
    top_features = []
    try:
        cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        encoded_cat_cols = list(cat_encoder.get_feature_names_out(categorical_cols))
        all_features = numeric_cols + encoded_cat_cols
        
        classifier = best_model.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feat_imp[:10]]
        elif hasattr(classifier, 'coef_'):
            # For logistic regression, take mean absolute coefficient across classes
            importances = np.mean(np.abs(classifier.coef_), axis=0)
            feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
            top_features = [[f, float(imp)] for f, imp in feat_imp[:10]]
    except Exception:
        pass
    
    # 6. Save insights.json
    insights = {
        "model": best_model_name,
        "cv_score": float(best_score),
        "top_features": top_features,
        "notes": "Handled missing values in numeric features via mean imputation and categorical features via most_frequent imputation. Scaled numeric features and one-hot encoded categorical features."
    }
    
    with open('/output/insights.json', 'w') as f:
        json.dump(insights, f, indent=2)

if __name__ == '__main__':
    main()
