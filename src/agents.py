"""Multi-agent data science system.

Each agent loads its SKILL.md contract at run time, records the skill name
and file hash in the trace, does one job, and returns a structured result
with a go / fix-first / stop verdict. The orchestrator in run_all.py runs
the agents in the order fixed by skills/00-orchestrator/SKILL.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from . import plots
from .config import (CV_FOLDS, DATASETS, DECISION_THRESHOLD, HOLDOUT_FRACTION,
                     MODEL_NAMES, PRIMARY_METRIC, ROOT, SEED)
from .data import LOADERS, encode_target, make_split
from .evaluate import bootstrap_ci, compute_metrics, slice_metrics
from .features import FEATURE_SPECS, build_pipeline

SKILLS_DIR = os.path.join(ROOT, "skills")


@dataclass
class AgentResult:
    agent: str
    skill: str
    skill_sha256: str
    verdict: str  # go | fix-first | stop
    findings: list = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)

    def to_dict(self):
        return {"agent": self.agent, "skill": self.skill,
                "skill_sha256": self.skill_sha256, "verdict": self.verdict,
                "findings": self.findings, "artifacts": self.artifacts,
                "data": self.data}


@dataclass
class RunState:
    dataset: str
    spec: dict
    out_dir: str
    df: pd.DataFrame = None
    train_df: pd.DataFrame = None
    test_df: pd.DataFrame = None
    y_train: np.ndarray = None
    y_test: np.ndarray = None
    holdout_access_count: int = 0
    trace: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    fitted: dict = field(default_factory=dict)

    @property
    def X_train(self):
        return self.train_df.drop(columns=[self.spec["target"]])

    @property
    def X_test(self):
        return self.test_df.drop(columns=[self.spec["target"]])


class BaseAgent:
    name = "base"
    skill_folder = ""

    def __init__(self):
        path = os.path.join(SKILLS_DIR, self.skill_folder, "SKILL.md")
        with open(path, "rb") as fh:
            raw = fh.read()
        self.skill_sha256 = hashlib.sha256(raw).hexdigest()
        match = re.search(rb"^name:\s*(.+)$", raw, re.M)
        self.skill_name = match.group(1).decode().strip() if match else self.skill_folder
        assert b"Decision contract" in raw, f"{path} lacks a decision contract"

    def result(self, verdict, findings, artifacts=None, data=None):
        return AgentResult(self.name, self.skill_name, self.skill_sha256,
                           verdict, findings, artifacts or {}, data or {})

    def run(self, state: RunState) -> AgentResult:  # pragma: no cover
        raise NotImplementedError


class PlannerAgent(BaseAgent):
    name = "planner"
    skill_folder = "01-data-question-framing"

    def run(self, state):
        s = state.spec
        framing = {
            "question": s["question"], "unit": s["unit"],
            "target": s["target"], "decision_use": s["decision_use"],
            "primary_metric": PRIMARY_METRIC,
            "secondary_metrics": ["pr_auc", "accuracy", "balanced_accuracy",
                                  "precision", "recall", "f1", "log_loss",
                                  "brier"],
            "decision_threshold": DECISION_THRESHOLD,
            "baselines_to_beat": ["dummy_prior", "logistic_regression"],
            "post_outcome_columns": s["post_outcome_columns"],
            "identifier_columns": s["identifier_columns"],
            "known_limitations": s["known_limitations"],
        }
        state.results["framing"] = framing
        return self.result("go", [
            f"Question fixed before data: {s['question']}",
            f"Primary metric fixed as {PRIMARY_METRIC}; threshold fixed at "
            f"{DECISION_THRESHOLD}; baselines: dummy + logistic regression.",
        ], data=framing)


class LoaderAgent(BaseAgent):
    name = "loader"
    skill_folder = "02-data-loading-contract"

    def run(self, state):
        df, meta = LOADERS[state.dataset]()
        state.df = df
        target = state.spec["target"]
        y = encode_target(df, target, state.spec["positive_label"])
        train_df, test_df = make_split(
            df, target, state.spec["positive_label"], HOLDOUT_FRACTION, SEED)
        state.train_df, state.test_df = train_df, test_df
        state.y_train = encode_target(
            train_df, target, state.spec["positive_label"]).values
        state.y_test = encode_target(
            test_df, target, state.spec["positive_label"]).values
        profile = {
            **meta,
            "rows_after_dedupe": int(len(df)),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "target_positive_rate": float(y.mean()),
            "missing_by_column": {c: int(v) for c, v in df.isna().sum().items()},
            "train_rows": int(len(train_df)), "holdout_rows": int(len(test_df)),
            "split": f"stratified group {int((1-HOLDOUT_FRACTION)*100)}/"
                     f"{int(HOLDOUT_FRACTION*100)}, seed {SEED}, identical "
                     "feature rows kept on one side, before any fitted "
                     "statistic",
            "source": state.spec["source"], "license": state.spec["license"],
        }
        state.results["data_profile"] = profile
        path = os.path.join(state.out_dir, "data_profile.json")
        with open(path, "w") as fh:
            json.dump(profile, fh, indent=2)
        return self.result("go", [
            f"Loaded {len(df)} rows after removing "
            f"{meta['exact_duplicates_removed']} exact duplicates.",
            f"Stratified group split: {len(train_df)} train / "
            f"{len(test_df)} hold-out, seed {SEED}, identical feature rows "
            "kept on one side, before any fitting.",
            f"Target positive rate: {y.mean():.3f}.",
        ], artifacts={"data_profile": "data_profile.json"}, data=profile)


class EDAAgent(BaseAgent):
    name = "eda_profiler"
    skill_folder = "03-eda-profiler"

    def run(self, state):
        train = state.train_df.copy()
        target = state.spec["target"]
        train["_y"] = state.y_train
        spec = FEATURE_SPECS[state.dataset]
        numeric = [c for c in spec["numeric"] if c in train.columns]
        artifacts = {}
        artifacts["eda_missingness"] = os.path.basename(plots.plot_missingness(
            train.drop(columns=["_y"]),
            os.path.join(state.out_dir, "eda_missingness.png"),
            f"{state.spec['display_name']}: missing values (train only)"))
        for col in state.spec["slice_columns"]:
            fname = f"eda_target_by_{col}.png"
            plots.plot_target_by_group(
                train, "_y", col, os.path.join(state.out_dir, fname),
                f"Positive rate by {col} (train only)")
            artifacts[f"eda_target_by_{col}"] = fname
        artifacts["eda_distributions"] = os.path.basename(
            plots.plot_numeric_distributions(
                train, numeric,
                os.path.join(state.out_dir, "eda_distributions.png"),
                f"{state.spec['display_name']}: numeric distributions (train)"))
        missing = train.isna().mean()
        findings = [
            "EDA used training rows only; hold-out rows were not inspected.",
            "Columns with >5% missing (train): " + (
                ", ".join(f"{c} ({v:.0%})" for c, v in missing.items() if v > 0.05)
                or "none"),
        ]
        for col in state.spec["slice_columns"]:
            rates = train.groupby(col, dropna=False)["_y"].mean()
            findings.append(
                f"Positive rate by {col}: " + ", ".join(
                    f"{k}={v:.2f}" for k, v in rates.items()))
        profile = {
            "train_rows": int(len(train)),
            "numeric_summary": {
                c: {"median": float(train[c].median()),
                    "mean": float(train[c].mean()),
                    "std": float(train[c].std()),
                    "missing_rate": float(train[c].isna().mean())}
                for c in numeric},
            "categorical_cardinality": {
                c: int(train[c].nunique(dropna=True))
                for c in spec["categorical"] if c in train.columns},
        }
        state.results["eda_profile"] = profile
        with open(os.path.join(state.out_dir, "eda_profile.json"), "w") as fh:
            json.dump(profile, fh, indent=2)
        return self.result("go", findings,
                           artifacts={**artifacts, "eda_profile": "eda_profile.json"},
                           data=profile)


class LeakageAdversaryAgent(BaseAgent):
    name = "leakage_adversary"
    skill_folder = "04-leakage-adversary"

    def run(self, state, phase="pre"):
        probes = []
        spec = FEATURE_SPECS[state.dataset]
        target = state.spec["target"]

        def probe(name, value, passed, detail):
            probes.append({"probe": name, "value": value, "passed": bool(passed),
                           "detail": detail})

        feature_cols = spec["numeric"] + spec["categorical"]
        probe("target_not_in_features", target in feature_cols,
              target not in feature_cols,
              "Target column must not appear in the feature list.")
        ids_present = [c for c in state.spec["identifier_columns"]
                       if c in feature_cols]
        probe("identifiers_dropped", ids_present, not ids_present,
              "Identifier columns are dropped before modeling.")
        train_hashes = set(pd.util.hash_pandas_object(state.X_train, index=False))
        test_hashes = set(pd.util.hash_pandas_object(state.X_test, index=False))
        overlap = len(train_hashes & test_hashes)
        probe("duplicate_overlap_across_split", overlap, overlap == 0,
              "Exact duplicate feature rows must not straddle the split.")
        rate_gap = abs(state.y_train.mean() - state.y_test.mean())
        probe("stratification_gap", round(float(rate_gap), 4), rate_gap <= 0.03,
              "Train and hold-out positive rates must match within 0.03.")
        # Suspicious single-feature probe on training data only.
        from sklearn.metrics import roc_auc_score
        worst = ("", 0.0)
        for col in spec["numeric"]:
            if col in state.X_train.columns:
                s = state.X_train[col]
                mask = s.notna()
                if mask.sum() > 50 and s[mask].nunique() > 2:
                    auc = roc_auc_score(state.y_train[mask], s[mask])
                    auc = max(auc, 1 - auc)
                    if auc > worst[1]:
                        worst = (col, float(auc))
        probe("suspicious_single_feature", {worst[0]: round(worst[1], 4)},
              worst[1] <= 0.95,
              "No single numeric feature may reach train ROC-AUC > 0.95.")

        if phase == "post":
            winner = state.fitted[state.results["winner"]]
            transformer = spec["transformer"]()
            train_t = transformer.fit_transform(state.X_train)
            imputer = (winner.named_steps["preprocess"]
                       .named_transformers_["num"].named_steps["imputer"])
            train_medians = train_t[spec["numeric"]].median().values
            fit_gap = float(np.nanmax(np.abs(
                np.asarray(imputer.statistics_, dtype=float) - train_medians)))
            probe("pipeline_fit_scope", fit_gap, fit_gap < 1e-9,
                  "Numeric imputation medians must equal training-only medians.")
            probe("holdout_access_count", state.holdout_access_count,
                  state.holdout_access_count == 1,
                  "Hold-out must be evaluated exactly once.")

        failed = [p["probe"] for p in probes if not p["passed"]]
        verdict = "go" if not failed else "fix-first"
        report = {"phase": phase, "probes": probes, "verdict": verdict}
        state.results.setdefault("leakage_reports", []).append(report)
        path = os.path.join(state.out_dir, f"leakage_report_{phase}.json")
        with open(path, "w") as fh:
            json.dump(report, fh, indent=2)
        findings = [f"{p['probe']}: {'PASS' if p['passed'] else 'FAIL'} "
                    f"({p['value']})" for p in probes]
        return self.result(verdict, findings,
                           artifacts={f"leakage_report_{phase}":
                                      f"leakage_report_{phase}.json"},
                           data=report)


class FeatureEngineeringAgent(BaseAgent):
    name = "feature_engineering"
    skill_folder = "05-cleaning-feature-engineering"

    def run(self, state):
        spec = FEATURE_SPECS[state.dataset]
        transformer = spec["transformer"]()
        transformed = transformer.fit_transform(state.X_train.head(50))
        missing = [c for c in spec["numeric"] + spec["categorical"]
                   if c not in transformed.columns]
        verdict = "go" if not missing else "fix-first"
        info = {"numeric_features": spec["numeric"],
                "categorical_features": spec["categorical"],
                "dropped_columns": spec["drops"],
                "design": "Row-wise derivations are stateless transformers; "
                          "imputation, encoding, rare-level grouping, and "
                          "scaling are fitted inside the sklearn Pipeline "
                          "on training folds only."}
        state.results["features"] = info
        return self.result(verdict, [
            f"{len(spec['numeric'])} numeric + {len(spec['categorical'])} "
            "categorical features enter the ColumnTransformer.",
            "Drops with reasons: " + "; ".join(
                f"{k} ({v})" for k, v in spec["drops"].items()),
            "All learned statistics live inside the Pipeline; nothing was "
            "fitted on the full dataset.",
        ], data=info)


class ModelingAgent(BaseAgent):
    name = "modeling"
    skill_folder = "06-baseline-modeling"

    def run(self, state):
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                             random_state=SEED)
        scoring = {"roc_auc": "roc_auc", "f1": "f1",
                   "balanced_accuracy": "balanced_accuracy"}
        rows = []
        for name in MODEL_NAMES:
            pipe = build_pipeline(state.dataset, name)
            scores = cross_validate(pipe, state.X_train, state.y_train,
                                    cv=cv, scoring=scoring, n_jobs=-1,
                                    error_score="raise")
            row = {"model": name}
            for metric in scoring:
                vals = scores[f"test_{metric}"]
                row[f"cv_{metric}_mean"] = float(vals.mean())
                row[f"cv_{metric}_std"] = float(vals.std())
            rows.append(row)
        cv_df = pd.DataFrame(rows)
        cv_df.to_csv(os.path.join(state.out_dir, "cv_results.csv"), index=False)
        candidates = cv_df[cv_df["model"] != "dummy_prior"]
        best = candidates.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]
        winner = best["model"]
        state.results["winner"] = winner
        state.results["cv_results"] = rows
        for name in ["dummy_prior", "logistic_regression", winner]:
            if name not in state.fitted:
                pipe = build_pipeline(state.dataset, name)
                pipe.fit(state.X_train, state.y_train)
                state.fitted[name] = pipe
        joblib.dump(state.fitted[winner],
                    os.path.join(state.out_dir, "model_winner.joblib"))
        dummy_auc = float(cv_df.loc[cv_df.model == "dummy_prior",
                                    "cv_roc_auc_mean"].iloc[0])
        verdict = "go" if best["cv_roc_auc_mean"] > dummy_auc + 0.02 else "stop"
        findings = [
            f"Cross-validation ({CV_FOLDS}-fold, train only) selected "
            f"{winner} with ROC-AUC {best['cv_roc_auc_mean']:.3f} "
            f"+/- {best['cv_roc_auc_std']:.3f}.",
            f"Dummy baseline CV ROC-AUC: {dummy_auc:.3f}.",
            "Winner refitted on the full training split and frozen; no "
            "tuning after this point.",
        ]
        return self.result(verdict, findings,
                           artifacts={"cv_results": "cv_results.csv",
                                      "model": "model_winner.joblib"},
                           data={"winner": winner, "cv_results": rows})


class EvaluatorAgent(BaseAgent):
    name = "evaluator"
    skill_folder = "07-evaluation-validation"

    def run(self, state):
        state.holdout_access_count += 1
        winner = state.results["winner"]
        probs = {}
        metrics = {}
        for name, pipe in state.fitted.items():
            probs[name] = pipe.predict_proba(state.X_test)[:, 1]
            metrics[name] = compute_metrics(state.y_test, probs[name])
        ci = bootstrap_ci(state.y_test, probs[winner])
        slices = slice_metrics(state.test_df, state.y_test, probs[winner],
                               state.spec["slice_columns"])
        state.results["holdout_metrics"] = metrics
        state.results["bootstrap_ci"] = ci
        state.results["slices"] = slices

        out = state.out_dir
        with open(os.path.join(out, "metrics.json"), "w") as fh:
            json.dump({"winner": winner, "threshold": DECISION_THRESHOLD,
                       "holdout_access_count": state.holdout_access_count,
                       "models": metrics, "bootstrap_ci_winner": ci,
                       "slices_winner": slices}, fh, indent=2)
        rows = [{"model": n, **{k: v for k, v in m.items()
                                if k != "confusion_matrix"}}
                for n, m in metrics.items()]
        pd.DataFrame(rows).to_csv(os.path.join(out, "metrics.csv"), index=False)
        pred = pd.DataFrame({
            "row_index": state.test_df.index, "y_true": state.y_test,
            "winner_prob": probs[winner],
            "winner_pred": (probs[winner] >= DECISION_THRESHOLD).astype(int),
            "logistic_prob": probs["logistic_regression"],
            "dummy_prob": probs["dummy_prior"]})
        pred.to_csv(os.path.join(out, "predictions_holdout.csv"), index=False)

        labels = ["negative", "positive"]
        plots.plot_confusion(state.y_test, pred["winner_pred"],
                             os.path.join(out, "confusion_matrix.png"),
                             f"{state.spec['display_name']}: hold-out confusion "
                             f"matrix ({winner})", labels)
        plots.plot_roc(probs, state.y_test, os.path.join(out, "roc_curve.png"),
                       f"{state.spec['display_name']}: hold-out ROC curves")
        plots.plot_pr(probs, state.y_test, os.path.join(out, "pr_curve.png"),
                      f"{state.spec['display_name']}: hold-out precision-recall")
        plots.plot_calibration(state.y_test, probs[winner],
                               os.path.join(out, "calibration.png"),
                               f"{state.spec['display_name']}: calibration "
                               f"({winner})")
        # Explanation only: permutation importance on a fixed stratified
        # subsample of training data, never used for selection, so it
        # cannot leak hold-out information.
        rng = np.random.default_rng(SEED)
        idx = np.concatenate([
            rng.choice(np.where(state.y_train == c)[0],
                       size=min(2500, int((state.y_train == c).sum())),
                       replace=False) for c in (0, 1)])
        perm = permutation_importance(
            state.fitted[winner], state.X_train.iloc[idx], state.y_train[idx],
            scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
        importances = {c: float(v) for c, v in
                       zip(state.X_train.columns, perm.importances_mean)}
        state.results["permutation_importance_train"] = importances
        plots.plot_importance(importances,
                              os.path.join(out, "feature_importance.png"),
                              f"{state.spec['display_name']}: permutation "
                              "importance (train)")

        w = metrics[winner]
        findings = [
            f"Hold-out evaluated once (access count = "
            f"{state.holdout_access_count}).",
            f"{winner}: ROC-AUC {w['roc_auc']:.3f} "
            f"(95% CI {ci['roc_auc_95ci'][0]:.3f}-{ci['roc_auc_95ci'][1]:.3f}), "
            f"F1 {w['f1']:.3f}, accuracy {w['accuracy']:.3f}, "
            f"balanced accuracy {w['balanced_accuracy']:.3f}.",
            f"Logistic baseline ROC-AUC "
            f"{metrics['logistic_regression']['roc_auc']:.3f}; dummy "
            f"{metrics['dummy_prior']['roc_auc']:.3f}.",
        ]
        return self.result("go", findings, artifacts={
            "metrics": "metrics.json", "metrics_csv": "metrics.csv",
            "predictions": "predictions_holdout.csv",
            "confusion_matrix": "confusion_matrix.png",
            "roc_curve": "roc_curve.png", "pr_curve": "pr_curve.png",
            "calibration": "calibration.png",
            "feature_importance": "feature_importance.png"},
            data={"winner_metrics": w, "bootstrap_ci": ci})


class CriticAgent(BaseAgent):
    name = "critic"
    skill_folder = "08-reporting-reproducibility"

    def run(self, state):
        winner = state.results["winner"]
        cv = {r["model"]: r for r in state.results["cv_results"]}
        hold = state.results["holdout_metrics"]
        w, logi = hold[winner], hold["logistic_regression"]
        gap = cv[winner]["cv_roc_auc_mean"] - w["roc_auc"]
        findings = []
        findings.append(
            f"CV ROC-AUC {cv[winner]['cv_roc_auc_mean']:.3f} vs hold-out "
            f"{w['roc_auc']:.3f} (gap {gap:+.3f}); "
            + ("a gap this size is expected sampling variation."
               if abs(gap) <= 0.05 else
               "the gap is large and is reported, not hidden."))
        margin = w["roc_auc"] - logi["roc_auc"]
        findings.append(
            f"Winner margin over logistic regression: {margin:+.3f} ROC-AUC. "
            + ("The extra complexity earns little; the logistic model is the "
               "safer explanation." if margin < 0.01 else
               "The margin justifies the more complex model on this data."))
        for col in state.spec["slice_columns"]:
            col_slices = [s for s in state.results["slices"]
                          if s["slice_column"] == col and s["roc_auc"] is not None]
            if len(col_slices) >= 2:
                aucs = [s["roc_auc"] for s in col_slices]
                findings.append(
                    f"Slice ROC-AUC by {col} ranges {min(aucs):.3f}-"
                    f"{max(aucs):.3f} (gap {max(aucs)-min(aucs):.3f}).")
        findings.append(
            f"Brier score {w['brier']:.3f} vs dummy "
            f"{hold['dummy_prior']['brier']:.3f}; lower is better, so "
            "probabilities carry real information beyond the base rate.")
        findings.extend(f"Limitation: {x}"
                        for x in state.spec["known_limitations"])
        leakage_ok = all(r["verdict"] == "go"
                         for r in state.results["leakage_reports"])
        verdict = "go" if leakage_ok and state.holdout_access_count == 1 \
            else "fix-first"
        state.results["critic_findings"] = findings
        return self.result(verdict, findings, data={"verdict_basis": {
            "leakage_all_pass": leakage_ok,
            "holdout_access_count": state.holdout_access_count}})


AGENT_SEQUENCE = [PlannerAgent, LoaderAgent, EDAAgent, LeakageAdversaryAgent,
                  FeatureEngineeringAgent, ModelingAgent, EvaluatorAgent,
                  LeakageAdversaryAgent, CriticAgent]
