# Submission

**Canvas website URL to submit:** https://pranith27.github.io/multi-agent-data-science-skills/

**Public GitHub repository:** https://github.com/pranith27/multi-agent-data-science-skills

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

- Titanic: random_forest, hold-out ROC-AUC 0.913
  (95% CI 0.860 to
  0.955), F1 0.760.
- Adult Income: hist_gradient_boosting, hold-out ROC-AUC 0.932
  (95% CI 0.927 to
  0.937), F1 0.711.
