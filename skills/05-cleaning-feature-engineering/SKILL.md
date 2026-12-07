---
name: cleaning-feature-engineering
description: Build cleaning and feature engineering as fitted pipeline steps that learn only from training data. Use when raw columns need imputation, encoding, scaling, or derived features before modeling.
---

# Cleaning and feature engineering

## Purpose
Turn raw columns into model-ready features in a way that cannot leak:
anything that learns from data (medians, category lists, scalers, rare-level
grouping) is fitted inside the pipeline on training folds only, and anything
row-wise (a title parsed from a name, a family size) is a stateless
transformer inside the same pipeline so training and prediction use
identical code.

## When to use
- After EDA, when the feature list and each column's treatment are decided.
- When a new derived feature is proposed; it must enter through this skill.

## Inputs
- EDA findings, including cardinality and missingness per column.
- The framing note's post-outcome and identifier column lists.

## Procedure
1. Classify every column: numeric, categorical, identifier (drop),
   post-outcome (drop), or source-for-extraction (derive, then drop).
2. Row-wise derivations use only values in the same row and fixed rules
   written in code (for example title from name, family size, capital
   gain minus capital loss). Fixed bins are allowed; quantile bins learned
   from all rows are not.
3. Numeric treatment: median imputation, then scaling only for models that
   need it. Both are pipeline steps fitted per training fold.
4. Categorical treatment: most-frequent imputation, then one-hot encoding
   with unknown categories ignored at prediction time. Rare-level grouping
   uses the encoder's minimum-frequency option, fitted on training data.
5. Redundant columns (for example an education label and its numeric code)
   keep one representative; the drop and its reason are recorded.
6. Assemble everything into one sklearn `Pipeline` with a
   `ColumnTransformer`, so cross-validation refits preprocessing inside
   each fold automatically.
7. Record the final feature list and the reason for every drop.

## Guardrails against reward hacking
- No statistic is computed on the full dataset before the split. If a
  number is learned from rows, it is learned from training rows, inside
  the pipeline.
- Target encoding, if ever used, must be cross-fitted inside the pipeline;
  a plain target-mean column is leakage and is banned here.
- Features are justified by EDA findings or domain meaning, never by
  "it raised the hold-out score"; the hold-out is not available yet.

## Outputs
- A fitted-ready pipeline builder and the final feature list with drop
  reasons, stored in the agent trace.

## Decision contract
- `go`: every feature is row-wise or pipeline-fitted, drops are justified,
  and the pipeline transforms unseen rows without error.
- `fix-first`: a derivation needs a learned statistic that is not yet in
  the pipeline; move it in and refit.
- `stop`: a proposed feature needs the target or post-outcome information.
  It is rejected, not negotiated.
