"""Create the fixed train/test split for every benchmark dataset.

Run once:  python -m eval.prepare_data

For each dataset this writes
  data/<name>/train.csv     what the agent trains on (has the target)
  data/<name>/test.csv      what the agent predicts (target removed)
  eval/labels/<name>.csv    the true test answers, kept OUTSIDE data/<name>/
                            so they are never mounted into the sandbox.
The split uses a fixed random seed (42), so the agent and the baselines
are always scored on exactly the same rows.
"""
from pathlib import Path

import pandas as pd

from autoanalyst.data_utils import split_and_save
from eval.datasets import DATASETS, EVAL_DIR

PROJECT_ROOT = EVAL_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
LABELS_DIR = EVAL_DIR / "labels"


def main():
    LABELS_DIR.mkdir(exist_ok=True)
    rows = []
    for d in DATASETS:
        df = d["load"]()
        labels = split_and_save(df, d["target"], d["task"], DATA_DIR / d["name"])
        labels.to_frame(d["target"]).to_csv(LABELS_DIR / f"{d['name']}.csv", index=False)
        n_test = len(labels)
        rows.append({"dataset": d["name"], "task": d["task"], "target": d["target"],
                     "rows": len(df.dropna(subset=[d["target"]])), "features": df.shape[1] - 1,
                     "train_rows": len(df.dropna(subset=[d["target"]])) - n_test,
                     "test_rows": n_test,
                     "missing_cells_pct": round(100 * df.isna().mean().mean(), 2)})
        print(f"{d['name']:15s} {d['task']:15s} rows={rows[-1]['rows']:6d} features={rows[-1]['features']}")
    pd.DataFrame(rows).to_csv(DATA_DIR / "MANIFEST.csv", index=False)
    print(f"\nWrote {len(rows)} datasets to {DATA_DIR}")


if __name__ == "__main__":
    main()
