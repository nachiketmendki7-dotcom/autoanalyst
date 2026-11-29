## Data overview
The dataset contains 4,000 rows and 10 columns predicting the target variable `price` (regression: min=336, max=1.882e+04, mean=3877). Features include numeric attributes like `carat`, `depth`, `table`, `x`, `y`, `z`, and categorical attributes like `cut`, `color`, and `clarity`. 

## Approach
We evaluated three regression models using 5-fold cross-validation: Ridge, Random Forest, and Gradient Boosting. The modeling pipeline standardizes numeric features and applies one-hot encoding to categorical features.

## Performance (cross-validated R²)
- **RandomForest**: 0.9670 (Best Model)
- **GradientBoosting**: 0.9646
- **Ridge**: 0.9166

The Random Forest model achieved the highest cross-validated $R^2$ score of 0.9670.

## Key drivers (top features; importance is not causation)
Based on the Random Forest model, the top features influencing diamond price predictions are:
1. `y` (0.7960)
2. `carat` (0.0731)
3. `x` (0.0291)
4. `clarity_SI2` (0.0142)
5. `clarity_I1` (0.0117)
6. `z` (0.0102)
7. `clarity_SI1` (0.0080)
8. `color_J` (0.0078)
9. `color_I` (0.0071)
10. `clarity_VS2` (0.0055)

## Caveats and next steps
Feature importances reflect associative patterns in the Random Forest model rather than direct causal drivers. Next steps could include hyperparameter tuning for the Random Forest and Gradient Boosting models, or exploring interaction terms between physical dimensions (`x`, `y`, `z`) and `carat`.