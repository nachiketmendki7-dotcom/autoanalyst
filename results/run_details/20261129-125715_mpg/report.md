## Data overview
The dataset contains 318 rows and 9 columns, with the target variable `mpg` ranging from a minimum of 9 to a maximum of 46.6 (mean 23.61). Missing values were present in the `horsepower` column (1.6%). High-cardinality columns like `name` (246 distinct values) were excluded from modeling.

## Approach
We evaluated three regression models—Ridge, Random Forest, and Gradient Boosting—using 5-fold cross-validation. The preprocessing pipeline included median imputation for missing numeric values, standard scaling for numeric features, and one-hot encoding for categorical variables (such as `origin`).

## Performance (cross-validated R²)
The **GradientBoosting** model achieved the best performance with a cross-validated $R^2$ score of **0.8749**. 

## Key drivers (top features; importance is not causation)
Based on the Gradient Boosting model, the top features influencing vehicle `mpg` are:
1. `weight` (relative importance: 0.3771)
2. `cylinders` (0.1750)
3. `displacement` (0.1733)
4. `model_year` (0.1621)
5. `horsepower` (0.0943)
6. `acceleration` (0.0126)
7. `origin_usa` (0.0036)
8. `origin_europe` (0.0013)
9. `origin_japan` (0.0006)

*(Note: Feature importance measures predictive association, not direct causation.)*

## Caveats and next steps
The analysis relies on a relatively small dataset of 318 rows. While missing `horsepower` values (1.6%) were successfully handled via median imputation, further data collection could improve robustness. Next steps should include exploring hyperparameter tuning for the Gradient Boosting model and testing interaction terms between vehicle weight, displacement, and model year.