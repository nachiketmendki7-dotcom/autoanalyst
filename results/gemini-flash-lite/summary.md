# AutoAnalyst evaluation: gemini-flash-lite (gemini-3.5-flash-lite)

30 Nov 2026. 12 public datasets. Agent and baselines use the same train/test split; the agent never sees the test answers. Classification is scored with macro F1 and regression with R² (higher is better).

## Headline numbers
- **Success rate:** 100% (12/12) produced valid predictions within the 4-attempt limit
- **First-try success:** 100%; 0 of 12 runs needed the auto-retry to fix an error
- **Score vs tuned baseline:** 2 better, 6 about equal (within 0.01), 4 worse; average difference -0.001
- **Cost per run (list price):** average $0.0055, total $0.0656 (actual spend on the free tier: $0)
- **Tokens per run:** average 3,667 in, 1,745 out
- **Time per run:** average 17 s

## Per dataset

| dataset       | metric   | baseline (model)             | agent   | difference   | attempts   | cost_usd   | seconds   |
|:--------------|:---------|:-----------------------------|:--------|:-------------|:-----------|:-----------|:----------|
| iris          | macro F1 | 1.000 (LogisticRegression)   | 0.933   | -0.067       | 1          | 0.0050     | 9         |
| wine          | macro F1 | 0.971 (LogisticRegression)   | 0.971   | +0.000       | 1          | 0.0052     | 8         |
| breast_cancer | macro F1 | 0.962 (LogisticRegression)   | 0.962   | +0.000       | 1          | 0.0059     | 9         |
| digits        | macro F1 | 0.969 (RandomForest)         | 0.972   | +0.003       | 1          | 0.0065     | 30        |
| titanic       | macro F1 | 0.818 (HistGradientBoosting) | 0.792   | -0.026       | 1          | 0.0058     | 9         |
| penguins      | macro F1 | 0.983 (LogisticRegression)   | 1.000   | +0.017       | 1          | 0.0050     | 8         |
| taxis_payment | macro F1 | 0.566 (HistGradientBoosting) | 0.554   | -0.012       | 1          | 0.0061     | 18        |
| diabetes      | R²       | 0.453 (Ridge)                | 0.456   | +0.003       | 1          | 0.0055     | 9         |
| tips          | R²       | 0.337 (RandomForest)         | 0.439   | +0.102       | 1          | 0.0051     | 8         |
| mpg           | R²       | 0.897 (HistGradientBoosting) | 0.897   | -0.000       | 1          | 0.0050     | 8         |
| diamonds      | R²       | 0.970 (HistGradientBoosting) | 0.963   | -0.007       | 1          | 0.0050     | 15        |
| housing       | R²       | 0.838 (HistGradientBoosting) | 0.817   | -0.021       | 1          | 0.0055     | 68        |
