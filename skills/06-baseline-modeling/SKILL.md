---
name: baseline-modeling
description: Fit honest baselines and candidate models, select among them with cross-validation on training data only, and refit the winner on the full training split. Use after features are pipelined and before any hold-out evaluation.
---

# Baseline modeling

## Purpose
Prove the model earns its complexity. Every candidate is compared against
baselines that a skeptic would accept, selection happens on cross-validation
inside the training data, and the hold-out stays untouched until the winner
is frozen.

## When to use
- Features are pipelined and the leakage adversary has passed the split.
- A new model family is proposed; it enters as a candidate, not a default.

## Inputs
- Training split, pipelined features, fixed seed and primary metric.
- The framing note's baseline-to-beat statement.

## Procedure
1. Fit two baselines first: a dummy classifier (class prior) and
   a simple, interpretable model (logistic regression). Their scores define
   the floor every candidate must clear.
2. Fit a small, predeclared candidate set spanning complexity levels: a
   linear model, a random forest, and a gradient-boosted tree ensemble.
   The set is fixed before results are seen.
3. Score every model with stratified 5-fold cross-validation on the
   training split, using the predeclared primary metric (ROC-AUC) plus
   F1 and balanced accuracy as secondary views.
4. Select the winner by cross-validated primary metric. Ties go to the
   simpler model.
5. Refit the winner on the full training split and freeze it. No further
   tuning after this point; tuning after seeing hold-out results is test
   peeking.
6. Record cross-validation means and spreads for every model, including
   the ones that lost.

## Guardrails against reward hacking
- Hyperparameters are modest, fixed, and stated in code. There is no
  search loop quietly optimizing against the hold-out.
- The seed is fixed and reported; re-rolling seeds until one flatters the
  model is banned.
- Losing models are reported too. Selective reporting of the best-looking
  run is reward hacking with extra steps.
- Class imbalance is handled by metric choice and stratification, not by
  resampling the hold-out or silently reweighting the evaluation.

## Outputs
- `cv_results.csv`: per-model cross-validation scores with spreads.
- The frozen winner, saved as a model artifact, with its selection reason.

## Decision contract
- `go`: the winner beats both baselines on cross-validated primary metric
  by a margin larger than the fold spread, or the report says plainly that
  it does not.
- `fix-first`: a candidate fails to train or a pipeline step errors on a
  fold; fix the code, not the metric.
- `stop`: no candidate beats the dummy baseline. Report that honestly
  instead of shipping a model that adds nothing.
