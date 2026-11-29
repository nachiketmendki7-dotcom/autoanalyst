"""The 12 public benchmark datasets.

A mix chosen to test different things:
  * tiny and clean (iris, wine)                 -> the agent must not over-engineer
  * missing values + text columns (titanic, penguins, mpg)
  * many numeric columns (digits: 64 pixel columns; breast_cancer: 30)
  * larger tables (housing: 20,640 rows)
  * dates stored as text + imbalance (taxis_payment)
  * regression and classification

Each entry says where the data comes from, what to predict, and which
columns we remove up front because they would leak the answer.
"""
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn import datasets as skd

EVAL_DIR = Path(__file__).resolve().parent
RAW_DIR = EVAL_DIR / "raw"            # download cache (not on GitHub)
SEABORN = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/{}.csv"
HOUSING = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"


def _download(name, url):
    """Download a CSV once and keep a local copy in eval/raw/."""
    RAW_DIR.mkdir(exist_ok=True)
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        with urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return pd.read_csv(path)


def _sklearn(loader, target_name, use_names=True):
    """Turn a built-in scikit-learn dataset into a single DataFrame."""
    bunch = loader(as_frame=True)
    df = bunch.frame.copy()
    df = df.rename(columns={"target": target_name})
    if use_names and hasattr(bunch, "target_names"):
        df[target_name] = [bunch.target_names[i] for i in df[target_name]]
    return df


def load_titanic():
    df = _download("titanic", SEABORN.format("titanic"))
    return df.drop(columns=["alive"])  # 'alive' is the target written as yes/no


def load_taxis():
    df = _download("taxis", SEABORN.format("taxis"))
    # In this data, tips are only recorded for card payments, so 'tip' and
    # 'total' (which includes the tip) would give the answer away.
    return df.drop(columns=["tip", "total"])


def load_diamonds():
    df = _download("diamonds", SEABORN.format("diamonds"))
    return df.sample(n=5000, random_state=42).reset_index(drop=True)  # 54k rows is overkill


def load_digits():
    df = _sklearn(skd.load_digits, "digit", use_names=False)
    return df


DATASETS = [
    # name, loader, target column, task
    {"name": "iris", "load": lambda: _sklearn(skd.load_iris, "species"),
     "target": "species", "task": "classification"},
    {"name": "wine", "load": lambda: _sklearn(skd.load_wine, "cultivar"),
     "target": "cultivar", "task": "classification"},
    {"name": "breast_cancer", "load": lambda: _sklearn(skd.load_breast_cancer, "diagnosis"),
     "target": "diagnosis", "task": "classification"},
    {"name": "digits", "load": load_digits, "target": "digit", "task": "classification"},
    {"name": "titanic", "load": load_titanic, "target": "survived", "task": "classification"},
    {"name": "penguins", "load": lambda: _download("penguins", SEABORN.format("penguins")),
     "target": "species", "task": "classification"},
    {"name": "taxis_payment", "load": load_taxis, "target": "payment", "task": "classification"},
    {"name": "diabetes", "load": lambda: _sklearn(skd.load_diabetes, "disease_progression", use_names=False),
     "target": "disease_progression", "task": "regression"},
    {"name": "tips", "load": lambda: _download("tips", SEABORN.format("tips")),
     "target": "tip", "task": "regression"},
    {"name": "mpg", "load": lambda: _download("mpg", SEABORN.format("mpg")),
     "target": "mpg", "task": "regression"},
    {"name": "diamonds", "load": load_diamonds, "target": "price", "task": "regression"},
    {"name": "housing", "load": lambda: _download("housing", HOUSING),
     "target": "median_house_value", "task": "regression"},
]

BY_NAME = {d["name"]: d for d in DATASETS}
