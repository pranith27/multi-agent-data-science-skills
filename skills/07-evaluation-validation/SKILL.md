---
name: evaluation-validation
description: Evaluate a frozen model once on the honest hold-out with multiple metrics, calibration, fairness slices, and uncertainty intervals. Use at the end of a run, after model selection is complete and cannot change.
---

# Evaluation and validation

## Purpose
Produce numbers a reader can trust: one evaluation, on data the model never
saw, reported with several metrics, an uncertainty interval, and a check
that the model does not behave badly for a subgroup.

## When to use
- Model selection is finished and the winner is frozen.
- A stakeholder asks "how good is it, really?" and a single accuracy number
  would mislead.

## Inputs
- The frozen model and the untouched hold-out split.
- The predeclared primary and secondary metrics, and the fixed decision
  threshold of 0.5.

## Procedure
1. Predict hold-out probabilities and labels exactly once. Increment the
   hold-out access counter and record it.
2. Report the full metric set: ROC-AUC, PR-AUC (average precision),
   accuracy, balanced accuracy, precision, recall, F1, log loss, and Brier
   score, plus the confusion matrix. No metric is hidden because it looks
   bad.
3. Report the same metrics for the dummy and logistic baselines on the
   same hold-out, so the winner's margin is visible.
4. Estimate uncertainty with a bootstrap over hold-out rows (fixed seed,
   1,000 resamples) and report 95% intervals for ROC-AUC and F1.
5. Check calibration with a reliability plot; a model can rank well and
   still produce probabilities that mean little.
6. Slice metrics by relevant subgroups (for example sex and passenger
   class on Titanic; sex and race on Adult) and report gaps plainly.
7. Compare hold-out results with cross-validation results. A large gap is
   a finding to explain, not to hide.
8. Save hold-out predictions so anyone can recompute every metric.

## Guardrails against reward hacking
- The threshold is fixed at 0.5 before evaluation. Tuning the threshold on
  the hold-out and reporting the tuned score is leakage in a suit.
- Metrics are reported as a set. Picking the one metric where the model
  looks best, after the fact, is banned by the framing note.
- Subgroup gaps are reported even when they are uncomfortable, and the
  report states whether the model is fit for any real decision.
- Nothing learned here feeds back into the model in the same run. A
  disappointing hold-out result ends the run; it does not start a tuning
  loop.

## Outputs
- `metrics.json` / `metrics.csv` for all models, confusion matrix, ROC and
  PR curves, calibration plot, feature importance, subgroup slice table,
  and `predictions_holdout.csv`.

## Decision contract
- `go`: metrics, intervals, calibration, and slices are all reported and
  the hold-out counter reads exactly one.
- `fix-first`: a metric or slice cannot be computed (for example a subgroup
  with one class); state why and report what is computable.
- `stop`: the hold-out was already used for a decision in this run. The
  evaluation is void; a fresh split and a fresh run are required.
