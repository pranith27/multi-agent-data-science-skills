"""Fixed run configuration and dataset specifications.

Everything in this module is decided *before* any model is fitted: the seed,
the hold-out fraction, the primary metric, and the candidate model list.
That ordering is the first guard against reward hacking (see
skills/00-orchestrator/SKILL.md and skills/01-data-question-framing/SKILL.md).
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEED = 42
HOLDOUT_FRACTION = 0.20
CV_FOLDS = 5
PRIMARY_METRIC = "roc_auc"
DECISION_THRESHOLD = 0.5  # fixed before evaluation; never tuned on hold-out
BOOTSTRAP_RESAMPLES = 1000

# Candidate models are predeclared, spanning complexity levels. The dummy and
# logistic models double as the honest baselines every candidate must beat.
MODEL_NAMES = ["dummy_prior", "logistic_regression", "random_forest",
               "hist_gradient_boosting"]

DATASETS = {
    "titanic": {
        "display_name": "Titanic passenger survival",
        "target": "Survived",
        "unit": "one row = one passenger on the RMS Titanic",
        "question": "Which passenger characteristics predict survival?",
        "decision_use": "Historical analysis and methods teaching only. "
                        "The ship sank in 1912; no real decision uses this model.",
        "positive_label": 1,
        "identifier_columns": ["PassengerId"],
        "post_outcome_columns": [],
        "slice_columns": ["Sex", "Pclass"],
        "source": "Kaggle Titanic competition training file (891 passengers), "
                  "mirrored at github.com/datasciencedojo/datasets",
        "source_url": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
        "license": "Public benchmark dataset distributed for education and "
                   "competition use; original passenger records are historical.",
        "known_limitations": [
            "Only 891 rows, so hold-out metrics carry wide uncertainty.",
            "Cabin is missing for most passengers, so deck information is sparse.",
            "Survival depended on rescue operations and luck, which no feature records.",
        ],
    },
    "adult": {
        "display_name": "UCI Adult Income (1994 Census)",
        "target": "income",
        "unit": "one row = one person in the 1994 U.S. Census extract",
        "question": "Which census attributes predict income above $50,000 per year?",
        "decision_use": "Benchmark study of classification and fairness slices. "
                        "Not fit for real income, credit, or hiring decisions.",
        "positive_label": ">50K",
        "identifier_columns": [],
        "post_outcome_columns": [],
        "slice_columns": ["sex", "race"],
        "source": "UCI Machine Learning Repository, Adult dataset "
                  "(Becker & Kohavi, 1996), adult.data + adult.test combined",
        "source_url": "https://archive.ics.uci.edu/dataset/2/adult",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0). "
                   "Citation: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. "
                   "UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20",
        "known_limitations": [
            "Data are from 1994; the $50,000 threshold and labour market have changed.",
            "fnlwgt is a census sampling weight, not a person attribute, so it is dropped.",
            "Sex and race are predictors in this benchmark; subgroup metrics are "
            "reported and the model is not presented as fit for real decisions.",
        ],
    },
}
