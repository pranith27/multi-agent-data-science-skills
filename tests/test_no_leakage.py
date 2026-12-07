"""Leakage and honesty checks. Run with pytest or directly:

    python tests/test_no_leakage.py

These tests re-derive the guarantees the skills promise, from the artifacts
the run produced, so a future edit that breaks honesty fails loudly.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(*parts):
    with open(os.path.join(ROOT, *parts)) as fh:
        return json.load(fh)


def test_leakage_probes_all_pass():
    for ds in ["titanic", "adult"]:
        for phase in ["pre", "post"]:
            report = _load("artifacts", ds, f"leakage_report_{phase}.json")
            failed = [p["probe"] for p in report["probes"] if not p["passed"]]
            assert not failed, f"{ds}/{phase} failed probes: {failed}"
            assert report["verdict"] == "go"


def test_holdout_touched_exactly_once():
    manifest = _load("artifacts", "run_manifest.json")
    for ds, info in manifest["datasets"].items():
        assert info["holdout_access_count"] == 1, ds
        metrics = _load("artifacts", ds, "metrics.json")
        assert metrics["holdout_access_count"] == 1, ds


def test_winner_beats_dummy_on_holdout():
    for ds in ["titanic", "adult"]:
        metrics = _load("artifacts", ds, "metrics.json")["models"]
        winner = _load("artifacts", ds, "metrics.json")["winner"]
        assert metrics[winner]["roc_auc"] > \
            metrics["dummy_prior"]["roc_auc"] + 0.05, ds


def test_multi_metric_reporting():
    required = {"roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
                "precision", "recall", "f1", "log_loss", "brier",
                "confusion_matrix"}
    for ds in ["titanic", "adult"]:
        metrics = _load("artifacts", ds, "metrics.json")["models"]
        for model, m in metrics.items():
            assert required <= set(m), f"{ds}/{model} missing metrics"


def test_pipeline_fit_scope_is_train_only():
    """Imputation medians in the saved pipeline equal training medians."""
    import joblib
    import pandas as pd
    from src.data import LOADERS, make_split
    from src.features import FEATURE_SPECS
    from src.config import DATASETS, HOLDOUT_FRACTION, SEED

    for ds in ["titanic", "adult"]:
        df, _ = LOADERS[ds]()
        target = DATASETS[ds]["target"]
        train, _test = make_split(df, target,
                                  DATASETS[ds]["positive_label"],
                                  HOLDOUT_FRACTION, SEED)
        spec = FEATURE_SPECS[ds]
        train_t = spec["transformer"]().fit_transform(
            train.drop(columns=[target]))
        pipe = joblib.load(os.path.join(ROOT, "artifacts", ds,
                                        "model_winner.joblib"))
        imputer = (pipe.named_steps["preprocess"]
                   .named_transformers_["num"].named_steps["imputer"])
        expected = train_t[spec["numeric"]].median().values
        assert (abs(imputer.statistics_ - expected) < 1e-9).all(), ds


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All leakage tests passed.")
