"""Step 1 of the agent: profile the tabular data.

Before writing any code, the agent describes the table: its size, the type
of every column, how much is missing, and what the target looks like. This is
plain pandas (no LLM), so the facts are always correct, and the LLM gets a
short summary instead of thousands of raw rows (fewer tokens = lower cost).
"""
import pandas as pd


def guess_task(target):
    """Classification if the target is text or has few distinct whole numbers."""
    t = target.dropna()
    if not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t):
        return "classification"
    if t.nunique() <= 20 and (t == t.round()).all():
        return "classification"
    return "regression"


def profile_table(df, target, task=None):
    """Return a short text description of the table for the LLM to read."""
    task = task or guess_task(df[target])
    lines = [f"Rows: {len(df)}, columns: {df.shape[1]}"]

    if task == "classification":
        counts = df[target].astype(str).value_counts().head(20).to_dict()
        lines.append(f"Target '{target}' (classification): class counts {counts}")
    else:
        t = df[target]
        lines.append(f"Target '{target}' (regression): min={t.min():.4g}, max={t.max():.4g}, "
                     f"mean={t.mean():.4g}")

    lines.append("")
    lines.append("column | type | missing % | distinct values | summary")
    warnings = []
    for col in df.columns:
        s = df[col]
        missing = round(100 * s.isna().mean(), 1)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            summary = f"min={s.min():.4g}, max={s.max():.4g}, mean={s.mean():.4g}"
        else:
            summary = f"most common: {s.astype(str).value_counts().head(3).to_dict()}"
        lines.append(f"{col} | {s.dtype} | {missing} | {s.nunique()} | {summary}")

        # A few simple warnings a careful analyst would note.
        if col == target:
            continue
        if s.nunique() <= 1:
            warnings.append(f"'{col}' has only one value (useless).")
        elif s.nunique() == len(df) and not pd.api.types.is_float_dtype(s):
            warnings.append(f"'{col}' is different in every row (looks like an ID).")
        if missing > 40:
            warnings.append(f"'{col}' is {missing}% missing.")

    if warnings:
        lines += ["", "Warnings:"] + [f"- {w}" for w in warnings]
    return task, "\n".join(lines)
