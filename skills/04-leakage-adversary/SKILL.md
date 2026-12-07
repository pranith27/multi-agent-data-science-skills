---
name: leakage-adversary
description: Hunt for target, preprocessing, duplicate, and post-outcome leakage across the split and the pipeline, and issue a go, fix-first, or stop verdict. Use before modeling and again after fitting, whenever a score will be reported.
---

# Leakage adversary

## Purpose
Actively try to prove that the evaluation is dishonest. Leakage is the most
common way data science results get inflated, and it is usually accidental:
a scaler fitted on all rows, a duplicate passenger in both splits, a column
recorded after the outcome. This skill exists to catch it before a score is
believed.

## When to use
- After the split, before any model is fitted.
- After fitting, before any metric is reported.
- Whenever a validation score looks too good for the problem.

## Inputs
- Train and hold-out row identifiers and feature frames.
- The fitted pipeline (for the post-fit pass).
- The framing note's post-outcome column list.

## Procedure
1. Target probe: confirm the target column and any column derived from it
   are absent from the feature matrix.
2. Identifier probe: confirm pure ID columns are dropped; IDs let a model
   memorize rows instead of learning patterns.
3. Duplicate probe: hash feature rows and confirm zero exact duplicates
   straddle the split.
4. Stratification probe: compare class rates in train and hold-out; they
   must match within sampling tolerance.
5. Suspicious-feature probe: score each single numeric feature against the
   target on the training data. A single-feature ROC-AUC above 0.95 is
   treated as a post-outcome suspect until explained.
6. Fit-scope probe: verify fitted preprocessing statistics (imputation
   medians, category lists) equal the values computed from training rows
   only, not from all rows.
7. Hold-out discipline probe: read the orchestrator's hold-out access count;
   it must be exactly one at reporting time.

## Guardrails against reward hacking
- This agent's job is to *lower* unjustified scores. It never suggests
  keeping a leaky feature "because the score drops without it"; that drop
  is the honest result.
- Probes are code, not opinion: each returns a number that is stored in
  the leakage report.
- A failed probe blocks reporting. There is no "report now, fix later".

## Outputs
- `leakage_report.json`: one entry per probe with its measured value,
  threshold, and pass/fail.
- A verdict with the failing probes named.

## Decision contract
- `go`: every probe passes.
- `fix-first`: a fixable leak exists (duplicates across the split, a
  statistic fitted on all rows). Fix, re-split or refit, and re-run probes.
- `stop`: the target is encoded in the features and cannot be removed
  without destroying the dataset's meaning. Report no score.
