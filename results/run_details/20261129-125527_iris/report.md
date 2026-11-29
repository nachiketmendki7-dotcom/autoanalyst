## Data overview
The dataset contains 120 rows and 4 numeric features describing flower dimensions: sepal length, sepal width, petal length, and petal width. The target variable is `species`, perfectly balanced with 3 distinct classes (`setosa`, `virginica`, `versicolor`, with 40 counts each). There are no missing values across the 0.0% missing rate columns.

## Approach
We evaluated three classification algorithms: Logistic Regression, Random Forest, and Gradient Boosting. The modeling pipeline included standard data preprocessing via mean imputation and feature scaling (`StandardScaler`) for the numeric attributes. Models were validated using 5-fold Stratified Cross-Validation.

## Performance (cross-validated macro F1)
The best-performing model was **Logistic Regression**, achieving a cross-validated macro F1 score of **0.9580** (0.9579707438530969). 

## Key drivers (top features; importance is not causation)
Based on the model's coefficients, the features driving the classification the most are:
1. `petal width (cm)` (mean absolute coefficient: 1.6628)
2. `petal length (cm)` (mean absolute coefficient: 1.3354)
3. `sepal length (cm)` (mean absolute coefficient: 0.7260)
4. `sepal width (cm)` (mean absolute coefficient: 0.6828)

*(Note: Feature importance reflects association with the target, not direct causation.)*

## Caveats and next steps
While the Logistic Regression model demonstrates strong predictive performance with a 0.9580 macro F1 score on the 120-row dataset, performance should be validated against a fresh, unseen holdout test set to guard against potential overfitting. Future iterations could explore collecting a larger sample size to further test the stability of these feature weights.