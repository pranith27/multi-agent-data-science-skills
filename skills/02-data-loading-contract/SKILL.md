---
name: data-loading-contract
description: Load a dataset under an explicit contract covering source, license, schema, row meaning, missing-value codes, and a content hash. Use whenever data enters a pipeline, so later agents can trust what the rows and columns mean.
---

# Data loading contract

## Purpose
Make the dataset a known quantity: where it came from, what each row and
column means, how missing values are encoded, and exactly which bytes were
used. Every later claim traces back to this contract.

## When to use
- Data is downloaded, read from disk, or handed over by another agent.
- A dataset is reused in a second run and must be proven identical.

## Inputs
- Source URL or file path, dataset name, and license.
- Expected schema: column names, types, and the target column.
- Known missing-value codes (for example `?` in the Adult dataset).

## Procedure
1. Record the source, license, and citation before downloading anything.
2. Download or read the raw file once; never edit the raw copy. All changes
   happen in code, downstream, so they can be audited and repeated.
3. Compute a SHA-256 hash of the raw file and store it in the manifest.
4. Check the schema against the contract: column names, dtypes, row count.
   A mismatch is a finding, not something to silently coerce.
5. Convert documented missing-value codes to a single missing marker. This
   is a row-by-row relabeling, not a fitted statistic, so it is safe before
   the split; say so explicitly in the trace.
6. Remove exact duplicate rows and count them. Duplicates that straddle a
   train/test split are a classic leakage path, so they are removed before
   splitting and the count is reported. The split itself is a stratified
   group split (groups are hashes of the feature row), so identical
   feature rows, including ones with different labels, stay on one side.
7. Emit a data profile: shape, target distribution, per-column missingness,
   and cardinality.

## Guardrails against reward hacking
- The raw file is immutable and hashed, so rows cannot quietly appear or
  disappear between runs to improve a score.
- Duplicate removal happens before the split and is counted, not hidden.
- Schema surprises stop the run instead of being patched over.

## Outputs
- Raw data file under `data/raw/`, untouched after download.
- `data_profile.json`: shape, dtypes, missingness, target balance, hash,
  duplicate count, source and license.

## Decision contract
- `go`: schema matches, hash recorded, duplicates counted and removed.
- `fix-first`: schema drift or undocumented missing-value codes; resolve
  against the source documentation, then reload.
- `stop`: the source cannot be identified or licensed, or the target column
  is absent. Do not proceed on anonymous data.
