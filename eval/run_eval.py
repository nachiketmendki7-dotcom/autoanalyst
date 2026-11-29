"""Evaluate the agent on all 12 public datasets and compare with the tuned baselines.

    python -m eval.run_eval                              # all datasets, model from config.yaml
    python -m eval.run_eval --model gemini-flash-lite    # another model
    python -m eval.run_eval --datasets iris,titanic      # only some datasets

Writes results/<model>/runs.csv (one row per dataset) and results/<model>/summary.md.
If it stops halfway (e.g. the free daily quota runs out), run the same command
again later: datasets that are already done are skipped.
"""
import argparse
import sys
from datetime import datetime

import pandas as pd

from autoanalyst.agent import AutoAnalyst
from autoanalyst.config import load_config
from autoanalyst.metrics import score
from autoanalyst.sandbox import DockerSandbox
from eval.datasets import BY_NAME, DATASETS, EVAL_DIR

PROJECT_ROOT = EVAL_DIR.parent


def evaluate_one(config, d):
    """Run the agent on one dataset and score it on the hidden test labels."""
    s = AutoAnalyst(config).run(PROJECT_ROOT / "data" / d["name"], d["target"], d["task"],
                                run_name=d["name"])
    test_score = None
    if s["success"]:
        y_true = pd.read_csv(EVAL_DIR / "labels" / f"{d['name']}.csv")[d["target"]]
        y_pred = pd.read_csv(s["predictions_path"])["prediction"]
        test_score = round(score(d["task"], y_true, y_pred), 4)
    return {"dataset": d["name"], "task": d["task"], "metric": s["metric"], "model": s["model"],
            "success": s["success"], "first_try_success": s["first_try_success"],
            "attempts_used": s["attempts_used"], "api_error": s["error"] is not None,
            "cv_score": s["cv_score"], "test_score": test_score,
            "llm_calls": s["llm"]["llm_calls"], "input_tokens": s["llm"]["input_tokens"],
            "output_tokens": s["llm"]["output_tokens"], "cost_usd": s["llm"]["cost_usd"],
            "seconds": s["seconds"], "error": s["error"], "run_dir": s["run_dir"]}


def write_summary(out_dir, profile_name, max_attempts):
    """Turn runs.csv into summary.md: score vs baseline, success rate, cost per run."""
    runs = pd.read_csv(out_dir / "runs.csv")
    runs = runs[~runs["api_error"]]  # API outages say nothing about the agent
    if runs.empty:
        message = "No completed runs yet: the LLM API failed. See the 'error' column in runs.csv."
        (out_dir / "summary.md").write_text(message + "\n", encoding="utf-8")
        print(message)
        return
    base = pd.read_csv(PROJECT_ROOT / "results" / "baselines.csv").set_index("dataset")
    table = []
    for _, r in runs.iterrows():
        b = base.loc[r["dataset"]]
        diff = r["test_score"] - b["baseline_test_score"] if pd.notna(r["test_score"]) else None
        table.append({"dataset": r["dataset"], "metric": r["metric"],
                      "baseline (model)": f"{b['baseline_test_score']:.3f} ({b['baseline_model']})",
                      "agent": f"{r['test_score']:.3f}" if pd.notna(r["test_score"]) else "failed",
                      "difference": f"{diff:+.3f}" if diff is not None else "n/a",
                      "attempts": int(r["attempts_used"]),
                      "cost_usd": "n/a" if pd.isna(r["cost_usd"]) else f"{r['cost_usd']:.4f}",
                      "seconds": round(r["seconds"])})
    table = pd.DataFrame(table)
    diffs = pd.to_numeric(table["difference"], errors="coerce").dropna()
    n = len(runs)
    lines = [
        f"# AutoAnalyst evaluation: {profile_name} ({runs['model'].iloc[0]})", "",
        f"{datetime.now():%d %b %Y}. {n} public datasets. Agent and baselines use the same "
        f"train/test split; the agent never sees the test answers. Classification is scored "
        f"with macro F1 and regression with R² (higher is better).", "",
        "## Headline numbers",
        f"- **Success rate:** {runs['success'].mean():.0%} ({int(runs['success'].sum())}/{n}) "
        f"produced valid predictions within the {max_attempts}-attempt limit",
        f"- **First-try success:** {runs['first_try_success'].mean():.0%}; "
        f"{int((runs['attempts_used'] > 1).sum())} of {n} runs needed the auto-retry to fix an error",
        f"- **Score vs tuned baseline:** {int((diffs > 0.01).sum())} better, "
        f"{int((diffs.abs() <= 0.01).sum())} about equal (within 0.01), "
        f"{int((diffs < -0.01).sum())} worse; average difference {diffs.mean():+.3f}",
    ]
    if runs["cost_usd"].notna().all():
        lines.append(f"- **Cost per run (list price):** average ${runs['cost_usd'].mean():.4f}, "
                     f"total ${runs['cost_usd'].sum():.4f} (actual spend on the free tier: $0)")
    lines += [f"- **Tokens per run:** average {runs['input_tokens'].mean():,.0f} in, "
              f"{runs['output_tokens'].mean():,.0f} out",
              f"- **Time per run:** average {runs['seconds'].mean():.0f} s", "",
              "## Per dataset", "", table.to_markdown(index=False, disable_numparse=True)]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description="Evaluate AutoAnalyst on the benchmark datasets.")
    p.add_argument("--model", help="model profile from config.yaml")
    p.add_argument("--datasets", default="all", help="comma-separated names, or 'all'")
    args = p.parse_args()

    config = load_config(model_override=args.model)
    profile_name = config["model"]["profile_name"]
    out_dir = PROJECT_ROOT / "results" / profile_name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = out_dir / "runs.csv"
    DockerSandbox(config["sandbox"]).check_ready()

    done = set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        done = set(prev.loc[~prev["api_error"], "dataset"])
    chosen = DATASETS if args.datasets == "all" else [BY_NAME[n.strip()] for n in args.datasets.split(",")]

    stopped_early = False
    for d in chosen:
        if d["name"] in done:
            print(f"skip {d['name']} (already done)")
            continue
        print(f"\n=== {d['name']} ===")
        row = evaluate_one(config, d)
        print(f"success={row['success']} attempts={row['attempts_used']} "
              f"test={row['test_score']} cost=${row['cost_usd']} {row['error'] or ''}")
        pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not runs_csv.exists(), index=False)
        if row["api_error"]:
            print("\nStopped: the LLM API is failing (quota or network). Run again later to continue.")
            stopped_early = True
            break

    write_summary(out_dir, profile_name, config["agent"]["max_attempts"])
    if stopped_early:
        sys.exit(1)  # tell the caller the evaluation is incomplete


if __name__ == "__main__":
    main()
