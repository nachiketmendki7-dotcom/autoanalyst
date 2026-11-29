## Data overview
The dataset contains 195 rows and 7 columns, with no missing values. The target variable is `tip` (regression), which has a minimum of 1, a maximum of 10, and a mean of 3.088. Key features include `total_bill` (mean: 20.22), `size` (mean: 2.574), along with categorical attributes like `sex`, `smoker`, `day`, and `time`.

## Approach
We built a machine learning pipeline to predict `tip` amounts. The preprocessing pipeline included median and most-frequent imputation for missing values, standard scaling for numeric features, and One-Hot Encoding for categorical features. We evaluated three regression models using 5-fold cross-validation: Ridge, Random Forest, and Gradient Boosting.

## Performance (cross-validated R²)
- **Ridge:** 0.3342 (Best Model)
- **Random Forest:** 0.3041
- **Gradient Boosting:** 0.2761

The Ridge model achieved the highest cross-validated R² score of 0.33424 and was selected to generate final predictions saved to `/output/predictions.csv`.

## Key drivers (top features; importance is not causation)
Based on the absolute coefficients from the Ridge model, the top drivers influencing the tip predictions are:
1. `total_bill` (0.8218)
2. `size` (0.2216)
3. `day_Fri` (0.0982)
4. `smoker_No` (0.0935)
5. `smoker_Yes` (0.0935)

*(Note: Feature importance does not imply direct causation.)*

## Caveats and next steps
The current model explains a modest portion of the variance in tips (R² of 0.3342). Future iterations could explore feature engineering (such as tip percentages or interaction terms) and hyperparameter tuning to improve predictive performance.