"""Row-wise feature engineering and pipeline construction.

Implements skills/05-cleaning-feature-engineering/SKILL.md: derivations use
only values in the same row plus fixed rules, and every learned statistic
(median, most-frequent, category lists, scaler, rare-level grouping) is
fitted inside the sklearn Pipeline on training folds only.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SEED

TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
             "Mme": "Mrs", "Ms": "Miss", "Mlle": "Miss", "Dr": "Rare",
             "Rev": "Rare", "Col": "Rare", "Major": "Rare", "Capt": "Rare",
             "Sir": "Rare", "Lady": "Rare", "Countess": "Rare",
             "Don": "Rare", "Jonkheer": "Rare"}


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Stateless, row-wise derivations. fit() learns nothing from data."""

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        df = X.copy()
        titles = df["Name"].str.extract(r",\s*([^.]+)\.", expand=False)
        df["Title"] = titles.map(TITLE_MAP).fillna("Rare")
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
        df["HasCabin"] = df["Cabin"].notna().astype(int)
        df["CabinDeck"] = df["Cabin"].str[0].fillna("Missing")
        df["AgeGroup"] = pd.cut(
            df["Age"], bins=[-1, 12, 18, 35, 55, 120],
            labels=["child", "teen", "young_adult", "adult", "senior"]
        ).astype(object)
        return df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"],
                       errors="ignore")


class AdultFeatures(BaseEstimator, TransformerMixin):
    """Stateless, row-wise derivations. fit() learns nothing from data."""

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        df = X.copy()
        df["capital_net"] = df["capital_gain"] - df["capital_loss"]
        df["has_capital_gain"] = (df["capital_gain"] > 0).astype(int)
        df["has_capital_loss"] = (df["capital_loss"] > 0).astype(int)
        df["age_group"] = pd.cut(
            df["age"], bins=[-1, 25, 40, 55, 120],
            labels=["young", "mid", "older", "senior"]).astype(object)
        # fnlwgt is a census sampling weight, not a person attribute.
        # education duplicates education_num; keep the numeric code.
        return df.drop(columns=["fnlwgt", "education"], errors="ignore")


FEATURE_SPECS = {
    "titanic": {
        "transformer": TitanicFeatures,
        "numeric": ["Age", "Fare", "SibSp", "Parch", "FamilySize",
                    "FarePerPerson", "IsAlone", "HasCabin"],
        "categorical": ["Pclass", "Sex", "Embarked", "Title", "CabinDeck",
                        "AgeGroup"],
        "drops": {
            "PassengerId": "identifier; would let a model memorise rows",
            "Name": "source for Title extraction, then dropped",
            "Ticket": "high-cardinality identifier-like text",
            "Cabin": "source for CabinDeck/HasCabin, then dropped",
        },
    },
    "adult": {
        "transformer": AdultFeatures,
        "numeric": ["age", "education_num", "capital_gain", "capital_loss",
                    "hours_per_week", "capital_net", "has_capital_gain",
                    "has_capital_loss"],
        "categorical": ["workclass", "marital_status", "occupation",
                        "relationship", "race", "sex", "native_country",
                        "age_group"],
        "drops": {
            "fnlwgt": "census sampling weight, not a person attribute",
            "education": "redundant with education_num; numeric code kept",
        },
    },
}


def build_pipeline(dataset: str, model_name: str) -> Pipeline:
    spec = FEATURE_SPECS[dataset]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_name == "logistic_regression":
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore",
                                 min_frequency=20 if dataset == "adult" else None)),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, spec["numeric"]),
        ("cat", categorical_pipe, spec["categorical"]),
    ], sparse_threshold=0.0)  # dense output: HGB requires it, sizes are small
    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0,
                                                  random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1,
            random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            random_state=SEED),
    }
    return Pipeline([
        ("features", spec["transformer"]()),
        ("preprocess", preprocess),
        ("model", models[model_name]),
    ])
