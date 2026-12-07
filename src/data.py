"""Data loading under the contract in skills/02-data-loading-contract/SKILL.md.

Raw files are downloaded once into data/raw/ and never edited afterwards.
Missing-value codes are relabelled row by row (not a fitted statistic), and
exact duplicate rows are removed and counted before the split.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request

import pandas as pd

from .config import ROOT

RAW_DIR = os.path.join(ROOT, "data", "raw")

TITANIC_URL = ("https://raw.githubusercontent.com/datasciencedojo/datasets/"
               "master/titanic.csv")
ADULT_TRAIN_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                   "adult/adult.data")
ADULT_TEST_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                  "adult/adult.test")

ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num",
                 "marital_status", "occupation", "relationship", "race",
                 "sex", "capital_gain", "capital_loss", "hours_per_week",
                 "native_country", "income"]


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, path: str) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    with open(path, "wb") as fh:
        fh.write(data)


def load_titanic() -> tuple[pd.DataFrame, dict]:
    path = os.path.join(RAW_DIR, "titanic.csv")
    _download(TITANIC_URL, path)
    df = pd.read_csv(path)
    meta = {"raw_file": "data/raw/titanic.csv", "sha256": sha256_of(path),
            "rows_raw": int(len(df))}
    df, n_dup = _dedupe(df)
    meta["exact_duplicates_removed"] = n_dup
    return df, meta


def load_adult() -> tuple[pd.DataFrame, dict]:
    train_path = os.path.join(RAW_DIR, "adult.data")
    test_path = os.path.join(RAW_DIR, "adult.test")
    _download(ADULT_TRAIN_URL, train_path)
    _download(ADULT_TEST_URL, test_path)
    train = pd.read_csv(train_path, header=None, names=ADULT_COLUMNS,
                        skipinitialspace=True, na_values=["?"])
    test = pd.read_csv(test_path, header=None, names=ADULT_COLUMNS,
                       skipinitialspace=True, na_values=["?"], skiprows=1)
    test["income"] = test["income"].str.rstrip(".")
    df = pd.concat([train, test], ignore_index=True)
    meta = {"raw_files": ["data/raw/adult.data", "data/raw/adult.test"],
            "sha256": {os.path.basename(p): sha256_of(p)
                       for p in (train_path, test_path)},
            "rows_raw": int(len(df)),
            "note": "adult.data and adult.test are combined, then split "
                    "stratified by this project; exact duplicates are "
                    "removed before the split."}
    df, n_dup = _dedupe(df)
    meta["exact_duplicates_removed"] = n_dup
    out = os.path.join(RAW_DIR, "adult.csv")
    df.to_csv(out, index=False)
    return df, meta


def _dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, before - len(df)


LOADERS = {"titanic": load_titanic, "adult": load_adult}


def encode_target(df: pd.DataFrame, target: str, positive_label) -> pd.Series:
    if df[target].dtype == object:
        return (df[target] == positive_label).astype(int)
    return df[target].astype(int)


def make_split(df: pd.DataFrame, target: str, positive_label,
               holdout_fraction: float, seed: int):
    """Stratified group split: identical feature rows stay on one side.

    Groups are hashes of the feature row, so a person/passenger profile
    that appears more than once (possibly with different labels, which is
    normal in census data) can never straddle the split and leak.
    StratifiedGroupKFold keeps class rates matched across the split.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    y = encode_target(df, target, positive_label)
    X = df.drop(columns=[target])
    groups = pd.util.hash_pandas_object(X, index=False)
    n_splits = round(1 / holdout_fraction)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return df.iloc[train_idx], df.iloc[test_idx]
