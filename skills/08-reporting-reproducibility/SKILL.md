---
name: reporting-reproducibility
description: Package a finished run into reports, artifacts, and a reproducibility bundle that a reader can rerun and audit. Use at the end of every run, before anything is submitted or shared.
---

# Reporting and reproducibility

## Purpose
Make the work checkable. A result that cannot be rerun, or whose numbers
cannot be traced to an artifact, is an opinion. This skill turns a run into
a bundle: reports for humans, artifacts for machines, and a manifest that
pins down exactly what produced them.

## When to use
- A run has finished evaluation and the critic has issued a verdict.
- Work is about to be submitted, published, or handed to another team.

## Inputs
- All agent artifacts: profiles, leakage report, CV results, metrics,
  plots, predictions, trace, and manifest.
- The framing note, including its known-limitations list.

## Procedure
1. Write the report in plain language: question, data, method, results,
   what the model gets wrong, limitations, and what would be done next.
   Every number in the prose must match an artifact value.
2. State the honest caveats where a reader will see them, not in a
   footnote: dataset age, sample size, subgroup gaps, and whether the
   model should be used for real decisions.
3. Include the anti-reward-hacking evidence: split discipline, pipeline
   fit scope, baseline comparison, hold-out access count, leakage verdicts.
4. Pin the environment: library versions, seed, data hashes, and the exact
   command that reproduces the run.
5. Provide a reflection section: what the agents disagreed about, what the
   critic flagged, and what would change with more time or data.
6. Verify the bundle: rerun the pipeline from a clean state, confirm the
   metrics reproduce, and check every link and file reference resolves.

## Guardrails against reward hacking
- Numbers in prose are copied from artifacts by code or checked against
  them; they are never typed from memory.
- Limitations and failed checks are reported at the same prominence as
  headline metrics.
- The reflection must name at least one real weakness. A report with no
  weaknesses is marketing, not science.

## Outputs
- Dataset reports and a final report (Markdown, plus DOCX/PDF).
- The full artifact tree and a README with the reproduction command.
- A submission checklist mapping each assignment requirement to its file.

## Decision contract
- `go`: a clean rerun reproduces the metrics and every report number
  traces to an artifact.
- `fix-first`: a number, link, or file reference does not resolve; fix and
  re-verify before submitting.
- `stop`: the run cannot be reproduced from the bundle. Do not submit
  numbers nobody can check.
