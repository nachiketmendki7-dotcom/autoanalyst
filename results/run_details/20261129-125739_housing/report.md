## Data overview
The dataset contains 16,512 rows and 10 columns, with no missing values reported across features. The target variable, `median_house_value`, ranges from a minimum of 1.5e+04 to a maximum of 5e+05, with a mean of 2.072e+05. Categorical data includes `ocean_proximity`, with major categories being `<1H OCEAN` (7,341 rows), `INLAND` (5,227 rows), and `NEAR OCEAN` (2,086 rows).

## Approach
We built an automated machine learning pipeline to predict housing values. The workflow handled missing values using median/constant imputation, scaled numerical features using standard scaling, and applied one-hot encoding to categorical variables. We evaluated three regression models using 5-fold cross-validation: Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor.

## Performance (cross-validated R²)
Model performance varied across algorithms:
- **RandomForest**: 0.8171 (Best model)
- **GradientBoosting**: 0.7726
- **Ridge**: 0.6478

The final selected model (`RandomForest`) achieved a cross-validated $R^2$ score of 0.81708.

## Key drivers (top features; importance is not causation)
Based on the Random Forest model, the top features influencing house values are:
1. `median_income` (importance: ~0.491)
2. `ocean_proximity_INLAND` (importance: ~0.141)
3. `longitude` (importance: ~0.106)
4. `latitude` (importance: ~0.102)
5. `housing_median_age` (importance: ~0.052)
6. `population` (importance: ~0.033)
7. `total_bedrooms` (importance: ~0.024)
8. `total_rooms` (importance: ~0.023)
9. `households` (importance: ~0.018)
10. `ocean_proximity_NEAR OCEAN` (importance: ~0.006)

*Note: Feature importance reflects association, not direct causation.*

## Caveats and next steps
While the Random Forest model captures non-linear relationships effectively (yielding an $R^2$ of ~0.817), feature importances only indicate predictive association rather than causal drivers. Next steps should include hyperparameter tuning for the Random Forest and Gradient Boosting models, exploring interaction terms between geographic coordinates and income, and evaluating out-of-time or holdout test sets to ensure robust generalization.