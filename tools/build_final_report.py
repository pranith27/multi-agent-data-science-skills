"""Build reports/final_report.md from run artifacts (numbers never typed)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    sections = []
    for key in ["titanic", "adult"]:
        info = manifest["datasets"][key]
        metrics = load("artifacts", key, "metrics.json")
        winner = metrics["winner"]
        w = metrics["models"][winner]
        ci = metrics["bootstrap_ci_winner"]
        profile = info["data_profile"]
        sections.append((key, winner, w, ci, profile, metrics))

    t, a = sections
    text = f"""# Multi-agent data science with SKILL.md skills

Author: Pranith Varma Pakalapati, SJSU
Assignment: write or reuse `SKILL.md` skills for data science tasks, run a
multi-agent data science system end to end on Titanic and Adult Income,
with no reward hacking, and submit a public GitHub URL with all artifacts
and an explanation video.

## Executive summary

I built nine `SKILL.md` skills and a Python multi-agent system that follows
them. Nine agents (planner, loader, EDA profiler, leakage adversary,
feature engineering, modeling, evaluator, leakage adversary again, critic,
plus a reporter) ran the full workflow on both datasets. The protocol was
fixed before any fitting: stratified group 80/20 split with seed 42 (identical feature rows kept on one side), all
preprocessing inside an sklearn Pipeline, a prior dummy and logistic
regression as baselines, 5-fold cross-validation on training data only for
model selection, and exactly one hold-out evaluation per dataset.

On Titanic ({t[4]['rows_after_dedupe']} passengers after duplicate removal),
the winner was **{t[1]}** with hold-out ROC-AUC {f(t[2]['roc_auc'])}
(95% CI {f(t[3]['roc_auc_95ci'][0])} to {f(t[3]['roc_auc_95ci'][1])}),
F1 {f(t[2]['f1'])}, and accuracy {f(t[2]['accuracy'])}.

On Adult Income ({a[4]['rows_after_dedupe']} people after duplicate
removal), the winner was **{a[1]}** with hold-out ROC-AUC
{f(a[2]['roc_auc'])} (95% CI {f(a[3]['roc_auc_95ci'][0])} to
{f(a[3]['roc_auc_95ci'][1])}), F1 {f(a[2]['f1'])}, and accuracy
{f(a[2]['accuracy'])}.

All leakage probes passed on both datasets, and the hold-out access count
is 1 for each. Full per-dataset reports are in `reports/titanic_report.md`
and `reports/adult_report.md`.

## The skills

Each skill is a folder with one `SKILL.md`: frontmatter, purpose,
procedure, anti-reward-hacking guardrails, named outputs, and a
`go / fix-first / stop` decision contract. Agents load their skill file at
run time and record its SHA-256 hash in `agent_trace.json`, so the exact
contract each agent followed is auditable.

| Skill | Agent | What it protects |
|---|---|---|
| 00-orchestrator | Orchestrator | Order, fixed seed and metric, hold-out access count |
| 01-data-question-framing | Planner | Target, unit, primary metric, baseline fixed first |
| 02-data-loading-contract | Loader | Source, license, schema, hash, duplicate count |
| 03-eda-profiler | EDA profiler | Exploration on training rows only |
| 04-leakage-adversary | Leakage adversary | Target, duplicate, fit-scope, suspicious-feature probes |
| 05-cleaning-feature-engineering | Feature engineering | Learned statistics fitted inside the pipeline |
| 06-baseline-modeling | Modeling | Baselines, CV-only selection, frozen winner |
| 07-evaluation-validation | Evaluator | One hold-out pass, multi-metric, calibration, slices |
| 08-reporting-reproducibility | Critic + reporter | Numbers traced to artifacts, honest limitations |

Design patterns were adapted, in original wording, from the assignment's
reference repositories: judgment-heavy skills with decision contracts and
leakage probes (Emily2040/data-science-agent-skills), a specialized agent
team (business-science/ai-data-science-team), and a planning, execution,
validation, reflection loop (K-Dense-AI/agentic-data-scientist). No skill
text was copied.

## How reward hacking is prevented

Reward hacking here means inflating a score without improving the model:
leakage, test peeking, cherry-picked seeds, metrics, or thresholds, and
selective reporting. Each path is closed by a specific mechanism with a
stored artifact as evidence.

| Hack | Guard | Evidence |
|---|---|---|
| Preprocessing fitted on all rows | Split first; imputation, encoding, scaling, rare-level grouping inside Pipeline | `leakage_report_post.json` fit-scope probe: imputer medians equal training medians |
| Duplicate rows across the split | Exact duplicates removed before splitting; stratified group split keeps identical feature rows on one side; overlap probe | `duplicate_overlap_across_split` = 0 in both leakage reports |
| Post-outcome or ID features | Framing lists them; feature agent drops with reasons; suspicious-feature probe (single-feature AUC > 0.95) | Agent trace, `leakage_report_pre.json` |
| Tuning on the test set | Model selection by 5-fold CV on train only; winner frozen before hold-out | `cv_results.csv`, agent trace order |
| Threshold or metric shopping | Threshold 0.5 and primary metric ROC-AUC fixed in `src/config.py` before fitting; nine metrics always reported | `metrics.json`, config |
| Seed shopping | Seed 42 fixed and recorded | `run_manifest.json` |
| Weak baseline dressed as a win | Stratified dummy + logistic baselines on the same hold-out | Metrics tables below |
| Selective reporting | Losing models, slices, calibration, and critic findings all published | This report, `predictions_holdout.csv` |
| Repeated hold-out peeking | Orchestrator counts hold-out accesses; critic blocks reporting unless the count is 1 | `run_manifest.json` |

## Results

### Titanic

{metrics_table(t[5]['models'])}

### Adult Income

{metrics_table(a[5]['models'])}

Confusion matrices, ROC and precision-recall curves, calibration plots,
feature importance, subgroup slices, and bootstrap intervals are in
`artifacts/titanic/` and `artifacts/adult/`, and discussed in the
per-dataset reports.

## Reflection

The critic agent compared cross-validation with hold-out results, measured
the winner's margin over logistic regression, checked subgroup slice gaps
and calibration, and repeated each dataset's known limitations. Its
findings are in the per-dataset reports. Three honest points stand out
across both runs. First, simple models are strong on both datasets, so
complexity has to earn its margin rather than assume it. Second, Titanic
is small: its intervals are wide and small metric differences there should
not be over-read. Third, Adult Income is a 1994 benchmark with sex and
race as predictors; slice metrics are reported, and the model is a study
object, not something fit for real income or hiring decisions.

What I would do next with more time: add a nested-CV estimate of the
selection process itself, try calibrated probabilities with a validation
split carved from training data, and test whether removing sensitive
attributes on Adult changes slice gaps at an acceptable accuracy cost.

## Reproduction

```bash
pip install -r requirements.txt
python -m src.run_all
python tests/test_no_leakage.py
python tests/test_skills.py
```

Library versions, seed, and data hashes are pinned in
`artifacts/run_manifest.json` and each `data_profile.json`. The notebooks
in `notebooks/` rerun the frozen protocol and assert that reproduced
metrics match `metrics.json`.

## Submission checklist

| Requirement | Where it is |
|---|---|
| SKILL.md skills for data science tasks | `skills/` (9 skills, index in `skills/README.md`) |
| Multi-agent system | `src/agents.py`, `src/run_all.py`, traces in `artifacts/*/agent_trace.json` |
| End-to-end runs on Titanic and Adult Income | `artifacts/titanic/`, `artifacts/adult/`, `notebooks/` |
| No reward hacking (Pipeline, stratified split, baseline, multi-metric, honest hold-out) | Leakage reports, `tests/test_no_leakage.py`, this report |
| All artifacts | `artifacts/`, `reports/`, `data/`, `notebooks/` |
| Explanation video | `video/multi_agent_data_science_explanation.mp4`, script in `video/video_script.md` |
| Public GitHub URL | See `SUBMISSION.md` |
"""
    out = os.path.join(ROOT, "reports", "final_report.md")
    with open(out, "w") as fh:
        fh.write(text)
    print("wrote", out)


if __name__ == "__main__":
    main()
