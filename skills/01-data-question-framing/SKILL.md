---
name: data-question-framing
description: Turn a vague data science ask into a measurable question with a defined target, unit of analysis, decision use, and success metric. Use at the start of any modeling or analysis task, before loading data.
---

# Data question framing

## Purpose
Most failed data science projects fail here: the target is fuzzy, the unit
of analysis is unclear, or nobody can say what decision the answer feeds.
This skill locks those down in writing before any data is touched.

## When to use
- A new modeling or analysis request arrives in plain language.
- A benchmark dataset is being used and the prediction task must be stated
  precisely, including what the model will *not* be used for.

## Inputs
- The request in the requester's own words.
- Any known constraints: deadline, available data, fairness or safety limits.

## Procedure
1. State the unit of analysis in one sentence (one row = one what?).
2. Define the target exactly: how it is measured, when it becomes known, and
   which columns could only exist after the outcome (post-outcome columns
   are leakage candidates and are listed here).
3. State the decision the prediction supports, and the cost of a false
   positive versus a false negative in plain words.
4. Choose one primary metric before modeling, and name the secondary
   metrics that will also be reported. Accuracy alone is not accepted for
   imbalanced targets.
5. Write down what success looks like: the baseline the model must beat, and
   by roughly how much, for the result to be worth reporting.
6. List known limitations of the data (age, sampling, label definition) that
   the final report must repeat.

## Guardrails against reward hacking
- The primary metric is chosen now, not after seeing which metric flatters
  the model.
- The baseline to beat is named now, so a weak model cannot be dressed up
  later as a win.
- Post-outcome columns are named now, while nobody is tempted to keep them
  for a higher score.

## Outputs
- A one-page framing note: unit, target, decision use, primary and
  secondary metrics, baseline to beat, post-outcome column list, known
  limitations.

## Decision contract
- `go`: target, unit, primary metric, and baseline are all written down.
- `fix-first`: the target or unit is ambiguous; get one clarifying answer
  before loading data.
- `stop`: the target cannot be measured from the available data, or the
  only predictive columns are post-outcome. Do not model.
