"""Build README.md, index.html, and SUBMISSION.md from run artifacts."""
import html
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_URL = "https://github.com/pranith27/multi-agent-data-science-skills"
PAGES_URL = "https://pranith27.github.io/multi-agent-data-science-skills/"


def load(*parts):
    with open(os.path.join(ROOT, *parts)) as fh:
        return json.load(fh)


def f(x, d=3):
    return f"{x:.{d}f}"


def metrics_table(metrics):
    cols = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
            "precision", "recall", "f1", "log_loss", "brier"]
    lines = ["| Model | " + " | ".join(c.replace("_", " ").title()
                                       for c in cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for name, m in metrics.items():
        lines.append("| " + name + " | " +
                     " | ".join(f(m[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    manifest = load("artifacts", "run_manifest.json")
    data = {}
    for key in ["titanic", "adult"]:
        m = load("artifacts", key, "metrics.json")
        data[key] = (m, m["models"][m["winner"]],
                     manifest["datasets"][key]["data_profile"])
    (tm, tw, tp), (am, aw, ap) = data["titanic"], data["adult"]

    readme = f"""# Multi-agent data science with SKILL.md skills

**Author:** Pranith Varma Pakalapati, SJSU
**Assignment:** write or reuse `SKILL.md` skills for data science tasks, run
a multi-agent data science system end to end on Titanic and Adult Income
with no reward hacking, and submit a public GitHub URL with all artifacts
and an explanation video.

**Submission website:** {PAGES_URL}
**Repository:** {REPO_URL}
**Video:** [video/multi_agent_data_science_explanation.mp4](video/multi_agent_data_science_explanation.mp4)
(script: [video/video_script.md](video/video_script.md))
**Final report:** [reports/final_report.md](reports/final_report.md)
([PDF](reports/final_report.pdf))

## Results at a glance

| Dataset | Rows | Winner (by CV) | Hold-out ROC-AUC | 95% CI | F1 | Accuracy | Logistic AUC | Dummy AUC |
|---|---|---|---|---|---|---|---|---|
| Titanic | {tp['rows_after_dedupe']} | {tm['winner']} | {f(tw['roc_auc'])} | {f(tm['bootstrap_ci_winner']['roc_auc_95ci'][0])} to {f(tm['bootstrap_ci_winner']['roc_auc_95ci'][1])} | {f(tw['f1'])} | {f(tw['accuracy'])} | {f(tm['models']['logistic_regression']['roc_auc'])} | {f(tm['models']['dummy_prior']['roc_auc'])} |
| Adult Income | {ap['rows_after_dedupe']} | {am['winner']} | {f(aw['roc_auc'])} | {f(am['bootstrap_ci_winner']['roc_auc_95ci'][0])} to {f(am['bootstrap_ci_winner']['roc_auc_95ci'][1])} | {f(aw['f1'])} | {f(aw['accuracy'])} | {f(am['models']['logistic_regression']['roc_auc'])} | {f(am['models']['dummy_prior']['roc_auc'])} |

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

{metrics_table(tm['models'])}

## Adult Income hold-out metrics

{metrics_table(am['models'])}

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
"""
    with open(os.path.join(ROOT, "README.md"), "w") as fh:
        fh.write(readme)

    def esc(x):
        return html.escape(str(x))

    index = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multi-agent data science with SKILL.md skills</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", Arial, sans-serif; color: #111;
  max-width: 960px; margin: 0 auto; padding: 24px 18px 60px; line-height: 1.55; }}
h1 {{ font-size: 1.7em; }} h2 {{ font-size: 1.25em; margin-top: 1.6em; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.92em; }}
th, td {{ border: 1px solid #bbb; padding: 6px 8px; text-align: left; }}
video {{ width: 100%; max-width: 880px; background: #000; }}
img.fig {{ width: 100%; max-width: 720px; border: 1px solid #ddd; }}
.small {{ color: #444; font-size: 0.92em; }}
</style>
</head>
<body>
<h1>Multi-agent data science with SKILL.md skills</h1>
<p>Pranith Varma Pakalapati, SJSU. Nine <code>SKILL.md</code> skills drive a
nine-agent system that ran end to end on Titanic and Adult Income with no
reward hacking: stratified group split before any fitting, sklearn Pipeline
preprocessing, dummy and logistic baselines, cross-validation-only model
selection, multi-metric reporting, and one honest hold-out evaluation per
dataset.</p>
<p><a href="{REPO_URL}">Public GitHub repository</a> ·
<a href="{REPO_URL}/blob/main/reports/final_report.md">Final report</a> ·
<a href="{REPO_URL}/blob/main/reports/final_report.pdf">Report PDF</a> ·
<a href="{REPO_URL}/tree/main/skills">Skills</a> ·
<a href="{REPO_URL}/tree/main/notebooks">Notebooks</a> ·
<a href="{REPO_URL}/blob/main/SUBMISSION.md">Submission checklist</a></p>

<h2>Explanation video</h2>
<video controls preload="metadata" src="video/multi_agent_data_science_explanation.mp4"></video>
<p class="small">Script: <a href="{REPO_URL}/blob/main/video/video_script.md">video/video_script.md</a></p>

<h2>Results</h2>
<table>
<tr><th>Dataset</th><th>Rows</th><th>Winner (by CV)</th><th>Hold-out ROC-AUC</th><th>95% CI</th><th>F1</th><th>Accuracy</th><th>Logistic AUC</th></tr>
<tr><td>Titanic</td><td>{tp['rows_after_dedupe']}</td><td>{esc(tm['winner'])}</td><td>{f(tw['roc_auc'])}</td><td>{f(tm['bootstrap_ci_winner']['roc_auc_95ci'][0])} to {f(tm['bootstrap_ci_winner']['roc_auc_95ci'][1])}</td><td>{f(tw['f1'])}</td><td>{f(tw['accuracy'])}</td><td>{f(tm['models']['logistic_regression']['roc_auc'])}</td></tr>
<tr><td>Adult Income</td><td>{ap['rows_after_dedupe']}</td><td>{esc(am['winner'])}</td><td>{f(aw['roc_auc'])}</td><td>{f(am['bootstrap_ci_winner']['roc_auc_95ci'][0])} to {f(am['bootstrap_ci_winner']['roc_auc_95ci'][1])}</td><td>{f(aw['f1'])}</td><td>{f(aw['accuracy'])}</td><td>{f(am['models']['logistic_regression']['roc_auc'])}</td></tr>
</table>
<p>All leakage probes passed on both datasets; each hold-out was evaluated
exactly once. Evidence: <a href="{REPO_URL}/blob/main/artifacts/titanic/leakage_report_post.json">Titanic leakage report</a>,
<a href="{REPO_URL}/blob/main/artifacts/adult/leakage_report_post.json">Adult leakage report</a>,
<a href="{REPO_URL}/blob/main/artifacts/run_manifest.json">run manifest</a>.</p>

<h2>Hold-out ROC curves</h2>
<p>Titanic</p>
<img class="fig" src="artifacts/titanic/roc_curve.png" alt="Titanic ROC curves">
<p>Adult Income</p>
<img class="fig" src="artifacts/adult/roc_curve.png" alt="Adult Income ROC curves">

<h2>How reward hacking is prevented</h2>
<ul>
<li>Stratified group split before any fitted statistic; identical feature rows stay on one side.</li>
<li>Imputation, encoding, rare-level grouping, and scaling fitted inside the Pipeline on training folds only, verified by a fit-scope probe.</li>
<li>Prior dummy and logistic baselines reported on the same hold-out.</li>
<li>Model selection by 5-fold CV on training data; winner frozen before the single hold-out pass.</li>
<li>Primary metric (ROC-AUC) and threshold (0.5) fixed before fitting; nine metrics always reported.</li>
<li>Hold-out accesses counted by the orchestrator; reporting blocked unless the count is 1.</li>
</ul>

<h2>Reproduce</h2>
<pre>pip install -r requirements.txt
python -m src.run_all
python tests/test_no_leakage.py
python tests/test_skills.py</pre>
<p class="small">Data: Titanic (Kaggle public benchmark); Adult Income,
UCI Machine Learning Repository, CC BY 4.0, Becker &amp; Kohavi (1996).
Code: MIT.</p>
</body>
</html>
"""
    with open(os.path.join(ROOT, "index.html"), "w") as fh:
        fh.write(index)

    submission = f"""# Submission

**Canvas website URL to submit:** {PAGES_URL}

**Public GitHub repository:** {REPO_URL}

Due: Sunday, December 13, 2026, 23:59 PT. Points: 200. Submission type:
website URL.

## Requirement checklist

| Requirement | Evidence |
|---|---|
| Write or reuse SKILL.md skills for data science tasks | `skills/` - 9 skills with go / fix-first / stop contracts; index in `skills/README.md` |
| Use a multi-agent based data science system | `src/agents.py` + `src/run_all.py`; per-dataset traces in `artifacts/*/agent_trace.json` |
| Run end to end on Titanic / Adult Income or similar | Both datasets run end to end: `artifacts/titanic/`, `artifacts/adult/`, executed notebooks in `notebooks/` |
| No reward hacking: no leakage | `artifacts/*/leakage_report_pre.json` and `leakage_report_post.json` (all probes pass); `tests/test_no_leakage.py` |
| Pipeline + stratified split | Stratified group split in `src/data.py`; Pipeline + ColumnTransformer in `src/features.py` |
| Baseline + multi-metric | Prior dummy + logistic baselines; 9 metrics per model in `artifacts/*/metrics.json` |
| Honest hold-out | Hold-out access count = 1 per dataset in `artifacts/run_manifest.json`; winner frozen by CV before evaluation |
| Public GitHub URL with all artifacts | This repository (public) + Pages site above |
| Video explanation of the work | `video/multi_agent_data_science_explanation.mp4` (embedded on the site); script in `video/video_script.md` |
| Reports | `reports/final_report.md` / `.docx` / `.pdf`, `reports/titanic_report.md`, `reports/adult_report.md` |

## Headline results

- Titanic: {tm['winner']}, hold-out ROC-AUC {f(tw['roc_auc'])}
  (95% CI {f(tm['bootstrap_ci_winner']['roc_auc_95ci'][0])} to
  {f(tm['bootstrap_ci_winner']['roc_auc_95ci'][1])}), F1 {f(tw['f1'])}.
- Adult Income: {am['winner']}, hold-out ROC-AUC {f(aw['roc_auc'])}
  (95% CI {f(am['bootstrap_ci_winner']['roc_auc_95ci'][0])} to
  {f(am['bootstrap_ci_winner']['roc_auc_95ci'][1])}), F1 {f(aw['f1'])}.
"""
    with open(os.path.join(ROOT, "SUBMISSION.md"), "w") as fh:
        fh.write(submission)
    print("wrote README.md, index.html, SUBMISSION.md")


if __name__ == "__main__":
    main()
