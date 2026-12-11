# Multi-agent data science with SKILL.md skills

**Author:** Pranith Varma Pakalapati, SJSU
**Assignment:** write or reuse `SKILL.md` skills for data science tasks, run
a multi-agent data science system end to end on Titanic and Adult Income
with no reward hacking, and submit a public GitHub URL with all artifacts
and an explanation video.

**Submission website:** https://pranith27.github.io/multi-agent-data-science-skills/

**Repository:** https://github.com/pranith27/multi-agent-data-science-skills

**Video:** [video/multi_agent_data_science_explanation.mp4](video/multi_agent_data_science_explanation.mp4)

(script: [video/video_script.md](video/video_script.md))

**Final report:** [reports/final_report.md](reports/final_report.md)
([PDF](reports/final_report.pdf))

## Results at a glance

| Dataset | Rows | Winner (by CV) | Hold-out ROC-AUC | 95% CI | F1 | Accuracy | Logistic AUC | Dummy AUC |
|---|---|---|---|---|---|---|---|---|
| Titanic | 891 | random_forest | 0.913 | 0.860 to 0.955 | 0.760 | 0.838 | 0.876 | 0.500 |
| Adult Income | 48790 | hist_gradient_boosting | 0.932 | 0.927 to 0.937 | 0.711 | 0.873 | 0.913 | 0.500 |

All leakage probes passed on both datasets and each hold-out was evaluated
exactly once. Per-dataset reports: [Titanic](reports/titanic_report.md),
[Adult Income](reports/adult_report.md).

## Architecture

```mermaid
flowchart LR
    P[Planner<br/>01 framing] --> L[Loader<br/>02 data contract]
    L --> E[EDA profiler<br/>03 train only]
    E --> A1[Leakage adversary<br/>04 pre-split probes]
    A1 --> F[Feature engineering<br/>05 pipeline]
    F --> M[Modeling<br/>06 baselines + CV]
    M --> V[Evaluator<br/>07 one hold-out pass]
    V --> A2[Leakage adversary<br/>04 post-fit probes]
    A2 --> C[Critic + reporter<br/>08 reflection]
```

Nine `SKILL.md` skills in [`skills/`](skills/README.md) define the
contracts; agents in `src/agents.py` load their skill file at run time,
record its hash in the trace, and return `go / fix-first / stop` verdicts.
The orchestrator (`src/run_all.py`) halts the run on any non-`go` verdict.

## No reward hacking

- **Split first:** stratified group 80/20 split (seed 42) before any fitted
  statistic; identical feature rows stay on one side.
- **Pipeline discipline:** imputation, one-hot encoding, rare-level
  grouping, and scaling are fitted inside an sklearn `Pipeline` +
  `ColumnTransformer` on training folds only. A probe verifies the fitted
  imputer medians equal training-only medians.
- **Baselines:** prior dummy and logistic regression are always reported on
  the same hold-out as the winner.
- **Selection without peeking:** 5-fold cross-validation on training data
  picks the winner; the winner is frozen before the single hold-out pass.
- **Fixed decision rules:** ROC-AUC primary metric and 0.5 threshold were
  fixed in `src/config.py` before fitting; nine metrics are always shown.
- **Counted hold-out:** the orchestrator counts hold-out accesses; the
  critic blocks reporting unless the count is exactly 1.
- **Evidence:** `artifacts/*/leakage_report_*.json`,
  `artifacts/*/agent_trace.json`, `artifacts/run_manifest.json`, and
  `tests/test_no_leakage.py` re-derive the guarantees from the artifacts.

## Titanic hold-out metrics

| Model | Roc Auc | Pr Auc | Accuracy | Balanced Accuracy | Precision | Recall | F1 | Log Loss | Brier |
|---|---|---|---|---|---|---|---|---|---|
| dummy_prior | 0.500 | 0.369 | 0.631 | 0.500 | 0.000 | 0.000 | 0.000 | 0.659 | 0.233 |
| logistic_regression | 0.876 | 0.884 | 0.849 | 0.836 | 0.800 | 0.788 | 0.794 | 0.390 | 0.117 |
| random_forest | 0.913 | 0.895 | 0.838 | 0.809 | 0.836 | 0.697 | 0.760 | 0.356 | 0.110 |

## Adult Income hold-out metrics

| Model | Roc Auc | Pr Auc | Accuracy | Balanced Accuracy | Precision | Recall | F1 | Log Loss | Brier |
|---|---|---|---|---|---|---|---|---|---|
| dummy_prior | 0.500 | 0.236 | 0.764 | 0.500 | 0.000 | 0.000 | 0.000 | 0.547 | 0.180 |
| logistic_regression | 0.913 | 0.776 | 0.857 | 0.776 | 0.734 | 0.621 | 0.673 | 0.306 | 0.098 |
| hist_gradient_boosting | 0.932 | 0.828 | 0.873 | 0.800 | 0.769 | 0.661 | 0.711 | 0.269 | 0.087 |

## Repository map

| Path | Contents |
|---|---|
| `skills/` | 9 SKILL.md skills + index |
| `src/` | Agents, data loading, features, evaluation, plots, reports, orchestrator |
| `data/` | Raw datasets + source/license notes |
| `artifacts/titanic/`, `artifacts/adult/` | Metrics, CV results, plots, predictions, models, traces, leakage reports |
| `reports/` | Final report (MD/DOCX/PDF) + per-dataset reports |
| `notebooks/` | Executed walkthrough notebooks that assert reproduction |
| `video/` | Explanation video + script |
| `tests/` | Leakage and skill-contract tests |
| `tools/` | Builders for notebooks, reports, README/site, and video |
| `SUBMISSION.md` | Canvas submission URL + requirement checklist |

## Reproduce

```bash
pip install -r requirements.txt
python -m src.run_all
python tests/test_no_leakage.py
python tests/test_skills.py
```

Versions, seed, and data hashes are pinned in
`artifacts/run_manifest.json`. The notebooks rerun the frozen protocol and
assert that reproduced metrics match `metrics.json`.

## Data sources and licenses

Titanic: Kaggle Titanic training file (public benchmark for education and
competition use). Adult Income: UCI Machine Learning Repository, CC BY 4.0,
Becker & Kohavi (1996), https://doi.org/10.24432/C5XW20. Code in this
repository is MIT licensed. Details in `data/README.md`.
