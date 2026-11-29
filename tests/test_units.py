"""Small, fast checks of the helper functions (no Docker, no LLM)."""
import pandas as pd

from autoanalyst.agent import extract_code, parse_cv_score
from autoanalyst.llm import LLMClient
from autoanalyst.metrics import check_predictions, score
from autoanalyst.profiler import guess_task, profile_table


def test_extract_code():
    assert extract_code("Sure!\n```python\nprint('hi')\n```\nDone.") == "print('hi')\n"
    assert extract_code("print(1)") == "print(1)\n"
    assert extract_code("```python\nprint(2)\nx = 1") == "print(2)\nx = 1\n"  # cut-off reply


def test_parse_cv_score():
    assert parse_cv_score("CV_SCORE: 0.5\nCV_SCORE: 0.8123") == 0.8123
    assert parse_cv_score("nothing here") is None


def test_guess_task():
    assert guess_task(pd.Series(["a", "b", "a"])) == "classification"
    assert guess_task(pd.Series([0, 1, 1, 0])) == "classification"
    assert guess_task(pd.Series([1.5, 2.7, 3.1] * 10)) == "regression"


def test_profile_table():
    df = pd.DataFrame({"id": range(50), "colour": ["red", None] * 25,
                       "size": [1.0, 2.0] * 25, "y": [0, 1] * 25})
    task, text = profile_table(df, "y")
    assert task == "classification"
    assert "Rows: 50, columns: 4" in text
    assert "'id' is different in every row" in text
    assert "'colour' is 50.0% missing" in text


def test_check_predictions(tmp_path):
    path = tmp_path / "predictions.csv"
    labels = pd.Series(["cat", "dog"])
    assert check_predictions(path, 2, "classification", labels) == ["No /output/predictions.csv was written."]
    pd.DataFrame({"prediction": ["cat", "dog"]}).to_csv(path, index=False)
    assert check_predictions(path, 2, "classification", labels) == []
    assert "rows" in check_predictions(path, 3, "classification", labels)[0]
    pd.DataFrame({"prediction": ["cat", "fox"]}).to_csv(path, index=False)
    assert "never appear" in check_predictions(path, 2, "classification", labels)[0]


def test_score_treats_1_and_1point0_as_same_class():
    assert score("classification", [0, 1], ["0", "1.0"]) == 1.0


def test_cost_at_list_price():
    client = LLMClient.__new__(LLMClient)  # skip __init__: no API key needed
    client.model_cfg = {"price_input_per_1m": 0.30, "price_output_per_1m": 2.50}
    assert abs(client.cost(1_000_000, 100_000) - 0.55) < 1e-9
