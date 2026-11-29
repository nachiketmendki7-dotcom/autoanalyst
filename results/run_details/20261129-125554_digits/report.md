## Data overview
The dataset contains 1,437 rows and 65 columns, predicting the classification target `digit` (with 10 classes ranging from 0 to 9, and class counts between 139 and 146). There are no missing values. Three constant, useless pixel columns (`pixel_0_0`, `pixel_4_0`, and `pixel_4_7`) were identified and dropped.

## Approach
We built an automated machine learning pipeline testing multiple classification algorithms: `RandomForest`, `GradientBoosting`, and `LogisticRegression`. Preprocessing included standard scaling for numeric features via `StandardScaler`. Model evaluation was performed using 5-fold stratified cross-validation.

## Performance (cross-validated macro F1)
The best-performing model was **RandomForest**, achieving a cross-validated macro F1 score of **0.97347** (0.9734653292656471).

## Key drivers (top features; importance is not causation)
The top predictive pixel features identified by the Random Forest model, along with their relative importances, include:
1. `pixel_2_5` (0.04573)
2. `pixel_3_2` (0.04167)
3. `pixel_5_3` (0.04147)
4. `pixel_4_4` (0.04016)
5. `pixel_5_2` (0.03377)
6. `pixel_1_5` (0.03203)
7. `pixel_4_1` (0.03119)
8. `pixel_3_6` (0.03000)
9. `pixel_2_4` (0.02976)
10. `pixel_4_2` (0.02862)

## Caveats and next steps
- Feature importance measures predictive association, not direct causation.
- Preprocessing successfully dropped constant columns (`pixel_0_0`, `pixel_4_0`, `pixel_4_7`), but further tuning of hyperparameters for Gradient Boosting or Logistic Regression could be explored to compare against the Random Forest baseline.