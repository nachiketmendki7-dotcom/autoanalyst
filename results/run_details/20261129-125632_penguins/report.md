## Data overview
The dataset contains 275 rows and 7 columns, with the target variable `species` divided into three classes: Adelie (122), Gentoo (99), and Chinstrap (54). Missing values were minimal (0.7% for numeric columns and 4.0% for `sex`).

## Approach
We built a machine learning pipeline comparing Logistic Regression, Random Forest, and Gradient Boosting. Preprocessing included mean imputation and scaling for numeric features, and most-frequent imputation with one-hot encoding for categorical features.

## Performance (cross-validated macro F1)
The **LogisticRegression** model achieved the best performance with a 5-fold cross-validated macro F1 score of **0.99211**.

## Key drivers (top features; importance is not causation)
Based on model coefficients, the most influential features for predicting the penguin species are:
1. `bill_length_mm` (1.5289)
2. `bill_depth_mm` (0.8815)
3. `island_Dream` (0.7714)
4. `flipper_length_mm` (0.6307)
5. `island_Biscoe` (0.5550)
6. `body_mass_g` (0.5306)
7. `island_Torgersen` (0.4303)
8. `sex_MALE` (0.3346)
9. `sex_FEMALE` (0.3334)

*(Note: Feature importance reflects statistical association, not direct causation.)*

## Caveats and next steps
While the high cross-validated macro F1 score indicates strong predictive performance, the small sample size (275 rows) means the model should be validated on out-of-time or geographically distinct data to ensure generalizability. Future work could test hyperparameter tuning for tree-based models or evaluate error modes across individual species classes.