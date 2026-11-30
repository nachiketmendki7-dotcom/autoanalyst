"""The AutoAnalyst agent.

    1. PROFILE   describe the table (profiler.py, no LLM)
    2. WRITE     the LLM writes a complete Python script that trains a model
    3. RUN       the script runs inside the locked-down Docker sandbox
    4. CHECK     our code checks the output (predictions file present and valid?)
    5. DEBUG     if anything failed, the error goes back to the LLM, which fixes
                 its own code; steps 3-5 repeat up to `max_attempts` times (auto-retry)
    6. REPORT    the LLM explains the results in plain language

Every step is saved in runs/<time>_<name>/ so any run can be inspected later.
"""
import json
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT
from .llm import LLMClient
from .metrics import check_predictions
from .profiler import profile_table
from .prompts import CODE_PROMPT, FIX_PROMPT, METRICS, REPORT_PROMPT, SYSTEM_PROMPT
from .sandbox import DockerSandbox

ERROR_CHARS = 3000  # how much of an error log is sent back to the LLM


def extract_code(reply):
    """Take the Python code out of the LLM's ```python ... ``` block."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, flags=re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    opened = re.search(r"```(?:python|py)?[ \t]*\n(.*)", reply, flags=re.DOTALL)
    if opened:  # reply was cut off before the closing ```
        return opened.group(1).strip() + "\n"
    return reply.strip() + "\n"


def _tail(text, chars=800):
    """The end of an error log, starting at a whole line."""
    if len(text) <= chars:
        return text
    cut = text[-chars:]
    return cut[cut.find("\n") + 1:] if "\n" in cut else cut


def parse_cv_score(stdout):
    """Find the line 'CV_SCORE: 0.87' that the script prints."""
    found = re.findall(r"CV_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", stdout)
    return float(found[-1]) if found else None


class AutoAnalyst:
    def __init__(self, config, llm=None, sandbox=None):
        self.config = config
        self.llm = llm or LLMClient(config["model"], config["llm"])
        self.sandbox = sandbox or DockerSandbox(config["sandbox"])

    def run(self, data_dir, target, task=None, run_name="run"):
        """Run all six steps on data_dir/train.csv and data_dir/test.csv."""
        started = time.time()
        data_dir = Path(data_dir).resolve()
        train = pd.read_csv(data_dir / "train.csv")
        test = pd.read_csv(data_dir / "test.csv")
        run_dir = self._new_run_dir(run_name)

        # 1. PROFILE
        task, profile = profile_table(train, target, task)
        (run_dir / "profile.txt").write_text(profile, encoding="utf-8")
        metric = METRICS[task]

        # 2. WRITE: the first request to the LLM
        task_message = {"role": "user", "content": CODE_PROMPT.format(
            n_test=len(test), target=target, task=task, profile=profile,
            metric_name=metric["name"], sklearn_scoring=metric["sklearn_scoring"],
            prediction_rule=metric["prediction_rule"],
            time_limit=int(self.config["sandbox"]["timeout_seconds"] * 0.7))}
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, task_message]

        summary = {"run_name": run_name, "run_dir": str(run_dir), "target": target, "task": task,
                   "metric": metric["name"], "model": self.config["model"]["model"],
                   "profile": profile, "attempts": [], "success": False, "error": None,
                   "cv_score": None, "report": None}

        # 3-5. RUN, CHECK, DEBUG (the auto-retry loop)
        final = None
        for attempt in range(1, self.config["agent"]["max_attempts"] + 1):
            try:
                reply = self.llm.chat(messages, purpose="write_code" if attempt == 1 else "fix_code")
            except Exception as e:  # API down or quota used up: not the agent's fault
                summary["error"] = f"LLM API error: {type(e).__name__}: {e}"
                break
            code = extract_code(reply)

            attempt_dir = run_dir / f"attempt_{attempt}"
            result = self.sandbox.run(code, data_dir, attempt_dir)
            (attempt_dir / "stdout.txt").write_text(result.stdout, encoding="utf-8")
            (attempt_dir / "stderr.txt").write_text(result.stderr, encoding="utf-8")

            if result.ok:
                problems = check_predictions(attempt_dir / "output" / "predictions.csv",
                                             len(test), task, train[target])
            else:
                problems = [result.failure_reason()]

            summary["attempts"].append({
                "attempt": attempt, "ok": not problems, "problems": problems, "code": code,
                "seconds": result.seconds, "timed_out": result.timed_out,
                "error_tail": _tail(result.stderr or result.stdout) if problems else ""})

            if not problems:
                final = (code, result, attempt_dir)
                break

            # Ask for a fix: send the failed script and the end of its error log.
            error_log = (result.stdout + "\n" + result.stderr)[-ERROR_CHARS:].strip()
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, task_message,
                        {"role": "assistant", "content": f"```python\n{code}```"},
                        {"role": "user", "content": FIX_PROMPT.format(
                            problem="\n".join(problems), error_log=error_log or "(no output)")}]

        # 6. REPORT
        if final:
            code, result, attempt_dir = final
            summary["success"] = True
            summary["cv_score"] = parse_cv_score(result.stdout)
            summary["predictions_path"] = str(attempt_dir / "output" / "predictions.csv")
            (run_dir / "final_code.py").write_text(code, encoding="utf-8")
            insights = attempt_dir / "output" / "insights.json"
            try:
                summary["report"] = self.llm.chat([{"role": "user", "content": REPORT_PROMPT.format(
                    profile=profile, code=code, stdout=result.stdout[-2000:],
                    insights=insights.read_text()[:3000] if insights.exists() else "(none)",
                    metric_name=metric["name"])}], purpose="report")
            except Exception as e:
                summary["report"] = f"(Report could not be written: {e})"
            (run_dir / "report.md").write_text(summary["report"], encoding="utf-8")

        # Bookkeeping for the evaluation: attempts, tokens, cost, time.
        summary["attempts_used"] = len(summary["attempts"])
        summary["first_try_success"] = bool(summary["attempts"]) and summary["attempts"][0]["ok"]
        summary["llm"] = self.llm.usage()
        summary["seconds"] = round(time.time() - started, 1)
        (run_dir / "run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    def _new_run_dir(self, run_name):
        runs = Path(self.config["agent"]["runs_dir"])
        runs = runs if runs.is_absolute() else PROJECT_ROOT / runs
        run_dir = runs / f"{datetime.now():%Y%m%d-%H%M%S}_{re.sub(r'[^A-Za-z0-9_-]', '_', run_name)}"
        while run_dir.exists():
            run_dir = run_dir.with_name(run_dir.name + "_b")
        run_dir.mkdir(parents=True)
        return run_dir
