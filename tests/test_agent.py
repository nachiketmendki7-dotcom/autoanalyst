"""End-to-end agent tests with the fake LLM: real HTTP, real sandbox, no API key."""
import json
from pathlib import Path

import pandas as pd

from autoanalyst.agent import AutoAnalyst
from tests.conftest import IRIS, needs_docker, point_at

pytestmark = needs_docker


def run(config, fake_llm, scenario, **cfg):
    server = fake_llm(scenario)
    config = point_at(config, server)
    for section, values in cfg.items():
        config[section].update(values)
    return AutoAnalyst(config).run(IRIS, "species", "classification", run_name=scenario), server


def test_success_on_first_try(config, fake_llm):
    s, _ = run(config, fake_llm, "good")
    assert s["success"] and s["first_try_success"] and s["attempts_used"] == 1
    assert 0 < s["cv_score"] <= 1
    preds = pd.read_csv(s["predictions_path"])
    assert len(preds) == 30 and set(preds["prediction"]) <= {"setosa", "versicolor", "virginica"}
    assert s["llm"]["llm_calls"] == 2  # one for code, one for the report
    assert s["llm"]["cost_usd"] > 0
    run_dir = Path(s["run_dir"])
    for f in ["profile.txt", "run.json", "report.md", "final_code.py"]:
        assert (run_dir / f).exists()


def test_bug_is_fixed_on_retry(config, fake_llm):
    s, _ = run(config, fake_llm, "buggy_first")
    assert s["success"] and not s["first_try_success"] and s["attempts_used"] == 2
    assert "KeyError" in s["attempts"][0]["error_tail"]


def test_infinite_loop_is_timed_out_then_fixed(config, fake_llm):
    s, _ = run(config, fake_llm, "timeout_first", sandbox={"timeout_seconds": 20})
    assert s["success"] and s["attempts"][0]["timed_out"]


def test_internet_access_fails_then_fixed(config, fake_llm):
    s, _ = run(config, fake_llm, "network_first")
    assert s["success"] and s["attempts_used"] == 2
    assert "URLError" in s["attempts"][0]["error_tail"] or "Errno" in s["attempts"][0]["error_tail"]


def test_gives_up_after_max_attempts(config, fake_llm):
    s, _ = run(config, fake_llm, "always_bad", agent={"max_attempts": 3})
    assert not s["success"] and s["attempts_used"] == 3
    assert s["llm"]["llm_calls"] == 3  # no report when nothing worked
    assert json.loads((Path(s["run_dir"]) / "run.json").read_text())["success"] is False


def test_rate_limit_is_waited_out(config, fake_llm):
    s, server = run(config, fake_llm, "rate_limit")
    assert s["success"] and server.requests == 3  # 429, then code, then report
    assert s["llm"]["llm_calls"] == 2


def test_fix_prompt_only_carries_latest_attempt(config, fake_llm):
    """The fix request must contain the error, and not grow with every attempt."""
    server = fake_llm("always_bad")
    config = point_at(config, server)
    config["agent"]["max_attempts"] = 3
    agent = AutoAnalyst(config)
    seen = []
    original = agent.llm.chat
    agent.llm.chat = lambda messages, purpose="": seen.append(messages) or original(messages, purpose)
    agent.run(IRIS, "species", "classification")
    assert len(seen[1]) == len(seen[2]) == 4  # system, task, last code, error
    assert "KeyError" in seen[1][-1]["content"]
