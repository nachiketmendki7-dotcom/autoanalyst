## Data overview
The dataset contains 455 rows and 31 columns, with the target variable `diagnosis` having class counts of 285 benign and 170 malignant instances. There are no missing values across the features.

## Approach
We built a machine learning pipeline comparing Logistic Regression, Random Forest, and Gradient Boosting classifiers. The pipeline included median imputation and standardization for numerical features, and constant imputation with one-hot encoding for categorical features. Stratified 5-fold cross-validation was used to evaluate models using the macro F1 metric.

## Performance
The **LogisticRegression** model achieved the best cross-validated macro F1 score of **0.97160**.

## Key drivers
Based on the absolute coefficients from the Logistic Regression model, the top features influencing the diagnosis prediction are:
1. `worst texture` (1.434)
2. `radius error` (1.233)
3. `worst symmetry` (1.061)
4. `mean concave points` (0.953)
5. `worst concavity` (0.911)
6. `area error` (0.909)
7. `compactness error` (0.907)
8. `worst area` (0.900)
9. `worst radius` (0.897)
10. `mean concavity` (0.782)

*(Note: Feature importance indicates statistical association, not necessarily causation.)*

## Caveats and next steps
While the cross-validation score is strong, performance relies heavily on linear relationships captured by Logistic Regression. Next steps should include exploring hyperparameter tuning for ensemble methods (Random Forest and Gradient Boosting) to see if non-linear interactions can further improve predictive accuracy.