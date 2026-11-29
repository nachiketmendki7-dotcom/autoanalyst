"""The instructions sent to the LLM, kept in one place.

The most important idea: an exact "output contract" (file names, columns,
a CV_SCORE line), so our own code can check automatically whether the
LLM's script worked, instead of trusting the LLM's word for it.
"""

SYSTEM_PROMPT = """You are AutoAnalyst, a careful data scientist who writes complete, runnable
Python 3.12 scripts for machine learning on tables.
Rules:
- Only use pandas, numpy, scipy, scikit-learn and joblib. There is NO internet; never install anything.
- No plots, no input(). Only read /data and only write to /output (and /tmp if needed).
- Do all preprocessing (filling missing values, encoding text columns, scaling) inside a
  scikit-learn Pipeline, so cross-validation is honest. Use OneHotEncoder(handle_unknown="ignore").
- Use random_state=42. The machine has 1 CPU and 1 GB RAM: keep models modest, n_jobs=1.
- Reply with exactly ONE ```python code block containing the whole script."""


CODE_PROMPT = """Write a Python script that trains a model for this task.

TASK
- Training data: /data/train.csv (includes the target column "{target}")
- Test data: /data/test.csv ({n_test} rows, same columns but without the target)
- Problem type: {task}
- Metric: {metric_name} (scikit-learn scoring="{sklearn_scoring}"), higher is better

DATA PROFILE
{profile}

THE SCRIPT MUST
1. Load the data; drop ID-like or useless columns.
2. Compare at most 3 models with 5-fold cross-validation on the training data.
   Keep the total run time under {time_limit} seconds.
3. Print one line for the best model, exactly like this:  CV_SCORE: <number>
4. Train the best model on all training data and predict the test data.
5. Save /output/predictions.csv with one column "prediction" and exactly {n_test} rows,
   in the same order as test.csv. {prediction_rule}
6. Save /output/insights.json with keys "model" (name of the chosen model), "cv_score",
   "top_features" (up to 10 [feature, importance] pairs) and "notes" (data issues handled).
"""


FIX_PROMPT = """Your script did not work.

PROBLEM
{problem}

END OF THE OUTPUT / ERROR LOG
{error_log}

Find the real cause and fix it (do not hide errors with try/except).
Reply with the complete corrected script in ONE ```python code block."""


REPORT_PROMPT = """Write a short findings report (Markdown, at most 300 words) for a business
reader about the model that was just built.

DATA PROFILE
{profile}

FINAL SCRIPT
```python
{code}
```

SCRIPT OUTPUT
{stdout}

INSIGHTS FILE
{insights}

Sections: ## Data overview, ## Approach, ## Performance (cross-validated {metric_name}),
## Key drivers (top features; importance is not causation), ## Caveats and next steps.
Use ONLY numbers that appear above. Never invent numbers."""


# How each problem type is scored.
METRICS = {
    "classification": {
        "name": "macro F1", "sklearn_scoring": "f1_macro",
        "prediction_rule": "Predictions must be the original class labels from train.csv.",
    },
    "regression": {
        "name": "R²", "sklearn_scoring": "r2",
        "prediction_rule": "Predictions must be numbers on the original scale of the target.",
    },
}
