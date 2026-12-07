---
name: eda-profiler
description: Profile a dataset and explore relationships with the target using plots and summary statistics computed on training data only. Use after loading and splitting, to understand the data before choosing features or models.
---

# EDA profiler

## Purpose
Understand the data well enough to make defensible feature and modeling
choices, without letting exploration contaminate the evaluation. Exploration
describes the training data; it must never tune anything on the hold-out.

## When to use
- After the split, before feature engineering and modeling.
- When a result looks surprising and the data needs a second look.

## Inputs
- The training split only (the profiler never receives hold-out rows).
- The framing note: target definition and post-outcome column list.

## Procedure
1. Summarize each column: type, missing share, cardinality, and for numeric
   columns the median, spread, and skew.
2. Plot the target distribution and the strongest target relationships
   (for example survival rate by sex and class, income rate by education).
3. Check numeric distributions for outliers and impossible values; report
   them, but do not delete rows to make modeling easier without a stated
   rule.
4. Check categorical cardinality; high-cardinality columns (names, tickets)
   are flagged for extraction of a low-cardinality signal or removal.
5. Record every observation that later justifies a feature or a drop, so
   feature engineering can cite it instead of guessing.
6. Write the profile and plots as artifacts, not just notebook output.

## Guardrails against reward hacking
- EDA runs on the training split only. Looking at hold-out patterns to
  choose features is test peeking, even if no model is fitted.
- Outlier and missingness rules are stated as rules, applied inside the
  pipeline, and never hand-tuned row by row.
- Surprising patterns are reported even when they argue against the model
  the team hoped to build.

## Outputs
- `eda_profile.json` and EDA plots (missingness, target by key groups,
  numeric distributions).
- A short findings list that feature engineering must answer.

## Decision contract
- `go`: the data is understood, findings are recorded, and no post-outcome
  column is carrying the target relationship.
- `fix-first`: a column's meaning or encoding is still unclear; resolve it
  before modeling.
- `stop`: the target is almost perfectly explained by one column that
  could only exist after the outcome. Hand over to the leakage adversary.
