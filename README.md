# AutoAnalyst: Sandboxed Data-Science Agent

**Python · Docker · scikit-learn · LLM APIs · Streamlit**

- An LLM agent that **profiles tabular data, writes & debugs code, trains models & reports insights**.
- All generated code runs in a **locked-down Docker sandbox (no network, CPU/memory caps) with
  auto-retry**.
- **Evaluated on 12 public datasets vs tuned scikit-learn baselines** (score, success rate, cost
  per run).

```mermaid
flowchart LR
    A[CSV + column to predict] --> B[1 Profile the data]
    B --> C[2 LLM writes a training script]
    C --> D[3 Run it in the Docker sandbox<br/>no network · 1 CPU · 1 GB · 5 min]
    D --> E{4 Output valid?}
    E -- no: error goes back --> F[5 LLM fixes its code]
    F --> D
    E -- yes --> G[6 LLM writes the report]
```

## Run it (GitHub Codespaces: Docker and Python are already there)

1. On this repo page: **Code → Codespaces → Create codespace**.
2. Get a free Gemini API key at <https://aistudio.google.com/apikey>.
3. In the terminal:
   ```bash
   cp .env.example .env      # open .env and paste your key
   bash run_all.sh           # installs, builds the sandbox, tests, evaluates all 12 datasets
   bash run_app.sh           # the web app (builds the sandbox on first use)
   ```

Or let GitHub run it: add your key as the repository secret `GEMINI_API_KEY`
(**Settings → Secrets and variables → Actions**), then run the **Evaluate AutoAnalyst**
workflow from the **Actions** tab. Results are saved to `results/`.

## Files

| File | What it does |
|---|---|
| `autoanalyst/profiler.py` | Step 1: describes the table (size, column types, missing values, target) |
| `autoanalyst/prompts.py` | What the LLM is asked to do, with an exact output contract |
| `autoanalyst/llm.py` | Calls the LLM API; counts tokens and cost; waits and retries on rate limits |
| `autoanalyst/sandbox.py` | Runs the LLM's code in a locked-down Docker container |
| `autoanalyst/agent.py` | The loop: profile → write → run → check → fix (auto-retry) → report |
| `autoanalyst/metrics.py` | Checks the predictions file and scores it |
| `eval/` | The 12 public datasets, the tuned baselines and the evaluation runner |
| `app.py` | Streamlit front end |
| `config.yaml` | Which LLM to use (swap with one line), sandbox limits, number of attempts |
| `tests/` | Proves the sandbox limits hold and the auto-retry works (uses a fake LLM, no key needed) |

## The sandbox

Each script runs in a fresh container started with:

| Flag | Effect |
|---|---|
| `--network none` | no internet or network |
| `--cpus 1` and `--memory 1g` | CPU and memory caps; code over the memory cap is killed |
| `--pids-limit 128` | process limit |
| `--read-only`, data mounted read-only | can't change files; only `/output` is writable |
| `--user 1000`, `--cap-drop ALL` | not root, no special privileges |
| timeout (300 s) | stopped from outside if it runs too long |

## Evaluation

The agent and the baselines use the same fixed 80/20 split of each dataset. The test answers are
kept outside the sandbox, so the agent never sees them. Metrics:
- **score:** macro F1 for classification, R² for regression;
- **success rate:** valid predictions within 4 attempts;
- **cost per run:** tokens × list price.

**Tuned scikit-learn baselines.** Three model families per dataset, each tuned with
RandomizedSearchCV and 5-fold cross-validation; the best is scored on the test set:

| Dataset       | Task           | Metric   | Best tuned model     |   Test score |
|:--------------|:---------------|:---------|:---------------------|-------------:|
| iris          | classification | macro F1 | LogisticRegression   |        1.000 |
| wine          | classification | macro F1 | LogisticRegression   |        0.971 |
| breast_cancer | classification | macro F1 | LogisticRegression   |        0.962 |
| digits        | classification | macro F1 | RandomForest         |        0.969 |
| titanic       | classification | macro F1 | HistGradientBoosting |        0.818 |
| penguins      | classification | macro F1 | LogisticRegression   |        0.983 |
| taxis_payment | classification | macro F1 | HistGradientBoosting |        0.566 |
| diabetes      | regression     | R²       | Ridge                |        0.453 |
| tips          | regression     | R²       | RandomForest         |        0.337 |
| mpg           | regression     | R²       | HistGradientBoosting |        0.897 |
| diamonds      | regression     | R²       | HistGradientBoosting |        0.970 |
| housing       | regression     | R²       | HistGradientBoosting |        0.838 |

**Agent results** (Gemini 3.5 Flash-Lite, free tier; full details in
`results/gemini-flash-lite/summary.md` and the generated code and reports in `results/run_details/`):

- **Success rate:** 100% (12/12 datasets produced valid predictions)
- **Score vs tuned baselines:** 2 better, 6 about equal (within 0.01), 4 worse; average difference −0.001
- **Cost per run:** $0.0055 on average at list price (3,667 input + 1,745 output tokens); $0 actual on the free tier
- **Time per run:** 17 s on average

| Dataset       | Metric   | Tuned baseline   | Agent   | Difference   | Attempts   | Cost (US$)   |
|:--------------|:---------|:-----------------|:--------|:-------------|:-----------|:-------------|
| iris          | macro F1 | 1.000            | 0.933   | -0.067       | 1          | 0.0050       |
| wine          | macro F1 | 0.971            | 0.971   | +0.000       | 1          | 0.0052       |
| breast_cancer | macro F1 | 0.962            | 0.962   | +0.000       | 1          | 0.0059       |
| digits        | macro F1 | 0.969            | 0.972   | +0.003       | 1          | 0.0065       |
| titanic       | macro F1 | 0.818            | 0.792   | -0.026       | 1          | 0.0058       |
| penguins      | macro F1 | 0.983            | 1.000   | +0.017       | 1          | 0.0050       |
| taxis_payment | macro F1 | 0.566            | 0.554   | -0.012       | 1          | 0.0061       |
| diabetes      | R²       | 0.453            | 0.456   | +0.003       | 1          | 0.0055       |
| tips          | R²       | 0.337            | 0.439   | +0.102       | 1          | 0.0051       |
| mpg           | R²       | 0.897            | 0.897   | -0.000       | 1          | 0.0050       |
| diamonds      | R²       | 0.970            | 0.963   | -0.007       | 1          | 0.0050       |
| housing       | R²       | 0.838            | 0.817   | -0.021       | 1          | 0.0055       |

## Swap the LLM

Change `active_model` in `config.yaml` (`gemini-flash`, `gemini-flash-lite`, `groq-llama`), or run
`python -m eval.run_eval --model gemini-flash-lite`. All providers use the same
OpenAI-compatible API, so no code changes are needed.
