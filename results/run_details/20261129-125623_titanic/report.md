## Data overview
The dataset contains 712 rows and 14 columns, with the target variable `survived` showing a class distribution of 439 non-survivors and 273 survivors (mean survival rate of 0.3834). Key columns include demographic and ticket information, such as `pclass`, `sex`, `age`, `fare`, and `embarked`. The `deck` column was noted to have a high missingness of 77.7%.

## Approach
We built an automated machine learning pipeline evaluating Logistic Regression, Random Forest, and GradientBoosting classifiers using 5-fold Stratified Cross-Validation. Redundant columns (`class`, `embark_town`) and the heavily missing `deck` column were dropped. Numeric features were imputed using the median and scaled, while categorical features used most-frequent imputation and one-hot encoding.

## Performance (cross-validated macro F1)
The best-performing model was **GradientBoosting**, achieving a cross-validated macro F1 score of **0.80810**.

## Key drivers (top features; importance is not causation)
Based on the GradientBoosting model, the most influential features driving the predictions are:
1. `who_man` (importance: 0.33626)
2. `fare` (importance: 0.23449)
3. `pclass` (importance: 0.16260)
4. `adult_male` (importance: 0.13063)
5. `age` (importance: 0.08398)
6. `embarked_S` (importance: 0.01723)
7. `sibsp` (importance: 0.01703)
8. `sex_male` (importance: 0.00507)
9. `sex_female` (importance: 0.0494) *(Note: exact value 0.00494)*
10. `parch` (importance: 0.00394)

## Caveats and next steps
The primary caveat is that feature importance indicates statistical association, not direct causation. Additionally, missing values in columns like `age` (19.2% missing) were handled via median imputation, which may introduce bias. Next steps include exploring advanced feature engineering (such as family size interactions) and hyperparameter tuning to further improve predictive performance.