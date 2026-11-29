## Data overview
The dataset contains 5,111 rows and 12 columns. The target variable is `payment` (classification), with class counts of 3,661 for 'credit card' and 1,450 for 'cash'. Features include trip details such as pickup and dropoff times, passenger count, distance, fare, tolls, vehicle color, and geographical zones and boroughs. Missing values were minimal (0.4% to 0.7% in zone and borough columns).

## Approach
We built a machine learning pipeline evaluating three classification models: Logistic Regression, Random Forest, and Gradient Boosting. Datetimes (`pickup` and `dropoff`) were parsed into hours and days of the week. Missing numeric values were imputed using the median, while categorical columns used constant value imputation and one-hot encoding. All features were standardized for linear models.

## Performance (cross-validated macro F1)
Models were evaluated using 5-fold stratified cross-validation with macro F1 scoring:
- **Random Forest**: 0.5383 (Selected best model)
- **Logistic Regression**: 0.5286
- **Gradient Boosting**: 0.5085

## Key drivers (top features; importance is not causation)
Based on the Random Forest model, the top predictive features for payment type are:
1. `distance` (11.68%)
2. `fare` (9.81%)
3. `pickup_hour` (7.56%)
4. `dropoff_hour` (7.53%)
5. `pickup_dayofweek` (4.86%)
6. `dropoff_dayofweek` (4.79%)
7. `passengers` (3.36%)
8. `dropoff_zone_Murray Hill` (0.65%)
9. `dropoff_zone_Upper East Side North` (0.65%)
10. `pickup_zone_Upper East Side South` (0.63%)

*(Note: Feature importance reflects association, not direct causation.)*

## Caveats and next steps
The current macro F1 score of 0.5383 indicates moderate predictive performance on this classification task, pointing to potential class overlap or a need for richer behavioral features. Next steps should include exploring additional feature engineering (e.g., interaction terms between fare and distance), tuning hyperparameters for the Random Forest model, and testing alternative algorithms to improve class separation.