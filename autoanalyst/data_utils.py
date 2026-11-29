"""Turn one table into the train/test files the agent works with."""
from pathlib import Path

from sklearn.model_selection import train_test_split


def split_and_save(df, target, task, out_dir, test_size=0.2, seed=42):
    """Split df into train.csv (with target) and test.csv (target removed).

    Returns the hidden test labels. They are NOT written into out_dir,
    because out_dir is exactly what gets mounted into the sandbox.
    """
    df = df.dropna(subset=[target]).reset_index(drop=True)
    stratify = df[target] if task == "classification" else None
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.drop(columns=[target]).to_csv(out_dir / "test.csv", index=False)
    return test[target].reset_index(drop=True)
