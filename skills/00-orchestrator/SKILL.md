---
name: orchestrator
description: Coordinate a multi-agent data science run end to end. Use when a dataset and a prediction or analysis question must go through framing, loading, EDA, leakage checks, feature engineering, modeling, evaluation, and reporting in the right order, with every agent decision logged.
---

# Orchestrator

## Purpose
Run the whole data science workflow as a team of specialized agents, in an
order that makes reward hacking structurally difficult. The orchestrator owns
the sequence, the shared state, and the final verdict. It does no modeling
itself.

## When to use
- A new dataset and question arrive and a full, reproducible run is needed.
- Several agents or skills must hand artifacts to each other without losing
  track of what was decided, by whom, and on what evidence.

## Inputs
- Dataset specification (source, target column, unit of analysis).
- The list of skills to apply, in order.
- Fixed run configuration: random seed, hold-out fraction, primary metric.

## Procedure
1. Fix the run configuration before touching data: seed, split fraction,
   primary metric, and the model list are written into the run manifest.
2. Call agents in this order: planner, loader, EDA profiler, leakage
   adversary (pre-split probes), splitter, feature engineering, modeling,
   evaluator, leakage adversary (post-fit probes), critic, reporter.
3. The stratified group train/hold-out split (identical feature rows kept
   on one side) happens before any fitted statistic
   (imputation values, encodings, scalers, feature selection) is computed.
4. Each agent returns a structured result: findings, artifacts written, and
   a verdict of `go`, `fix-first`, or `stop`.
5. A `stop` verdict halts the run. A `fix-first` verdict must be resolved
   and re-checked before the next agent runs.
6. The hold-out set is evaluated exactly once, by the evaluator agent, after
   model selection is finished. The orchestrator counts hold-out accesses.
7. Write the agent trace and run manifest so the whole run can be audited.

## Guardrails against reward hacking
- The metric, seed, and model list are fixed before results are seen, so the
  run cannot cherry-pick whichever looks best afterwards.
- No agent may read hold-out labels before the single final evaluation.
- If any agent reports leakage, the run stops instead of reporting the
  inflated score.

## Outputs
- `agent_trace.json`: every agent's findings, verdict, and artifacts.
- `run_manifest.json`: configuration, library versions, data hashes,
  hold-out access count.
- A final verdict: `go` (results are trustworthy), `fix-first` (a named
  problem must be fixed and the run repeated), or `stop` (do not report).

## Decision contract
- `go`: every agent returned `go`, hold-out was touched once, and all
  leakage probes passed.
- `fix-first`: a fixable problem exists (for example a duplicate row across
  the split); fix it, then re-run from the split.
- `stop`: the target is contaminated, the split cannot be made honest, or
  the question cannot be answered with this data. Report the reason, not a
  score.
