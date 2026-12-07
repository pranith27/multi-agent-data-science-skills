# Video script

## 1. Multi-agent data science with SKILL.md skills

Hello. This video explains my assignment: write SKILL dot M D skills for data science tasks, run a multi-agent data science system end to end on the Titanic and Adult Income datasets, make sure the skills do not reward hack, and submit everything in a public GitHub repository. I built nine skills and nine agents that follow them. In the next few minutes I will show the architecture, the anti-reward-hacking guards, the results on both datasets, and how to reproduce everything.

## 2. Nine skills, each with a decision contract

The skills are the core of the assignment. Each skill is a folder with one SKILL dot M D file: a purpose, a procedure, explicit guardrails against reward hacking, named outputs, and a decision contract with three verdicts: go, fix-first, or stop. The orchestrator fixes the seed, the metric, and the model list before any data is touched. Framing locks the target and the baseline to beat. The leakage adversary tries to prove the evaluation is dishonest. And the reporting skill refuses to submit numbers nobody can check. Each agent loads its skill file at run time and records the file hash in the trace, so the exact contract it followed is auditable.

## 3. The multi-agent system

The agents run in a fixed order. The planner frames the question. The loader downloads the data under contract, hashes it, removes exact duplicates, and makes the stratified split before any fitted statistic exists. The EDA profiler explores training rows only. The leakage adversary runs its probes. Feature engineering builds the pipeline. Modeling selects by cross-validation. The evaluator touches the hold-out exactly once. Then the adversary checks the fitted pipeline, the critic reflects, and the reporter writes the reports. Every step is in the agent trace JSON files in the repository.

## 4. No reward hacking, by construction

Reward hacking means inflating a score without improving the model: leakage, test peeking, cherry-picked seeds, metrics, or thresholds. Each path is closed here. The stratified group split happens first, keeping identical feature rows on one side so near-duplicates cannot straddle it. Imputation, encoding, scaling, and rare-level grouping are fitted inside the pipeline on training folds only, and a probe verifies the imputer medians equal the training medians. Duplicates cannot straddle the split; the overlap probe reads zero. Model selection uses cross-validation on training data, never the hold-out. The threshold and primary metric were fixed in code before fitting. Nine metrics are always reported, including the unflattering ones, and the orchestrator counts hold-out accesses. The count is one per dataset.

## 5. Titanic: what the data says

Titanic first. Eight hundred ninety one passengers, about thirty eight percent survived. The EDA, on training rows only, shows the classic pattern: survival is far higher for women and for first class passengers. Cabin is missing for most rows, so instead of dropping it blindly, the feature agent extracts the deck letter and a has-cabin flag. It also parses the title from each name, builds family size, and computes fare per person. All of these are row-wise rules with no learned statistics, and the passenger I D, name, and ticket columns are dropped with recorded reasons.

## 6. Titanic: honest results

On Titanic, cross-validation selected random forest. On the untouched hold-out it reached ROC A U C 0.913, with a bootstrap interval from 0.860 to 0.955. F one is 0.760 and accuracy is 0.838. The dummy baseline sits at chance, as it should. The interval is wide because the hold-out is small, and the report says so plainly instead of over-reading small differences. The confusion matrix, calibration plot, and subgroup slices by sex and class are all in the artifacts.

## 7. Adult Income: scale and fairness slices

Adult Income is the bigger test: census data from 1994, 48790 people after duplicate removal. Two judgment calls matter here. The f n l w g t column is a census sampling weight, not an attribute of a person, so it is dropped. And rare native-country levels are grouped by the encoder's minimum-frequency option, fitted on training data, so no frequency statistic leaks. Because sex and race are predictors in this benchmark, the evaluator reports metrics sliced by sex and race, and the report states clearly that this model is a study object, not fit for real income or hiring decisions.

## 8. Adult Income: honest results

On Adult Income, the winner was hist gradient boosting, with hold-out ROC A U C 0.932, F one 0.711, and accuracy 0.873. The logistic baseline is close behind, which the critic calls out: on this data, much of the signal is close to linear, and complexity has to earn its margin. The precision-recall curve matters here because only about a quarter of people earn above fifty thousand, so accuracy alone would flatter every model. That is exactly why the evaluation skill reports nine metrics, not one.

## 9. Reflection: what the critic flagged

The critic agent ends each run with a reflection. It compares cross-validation with hold-out results, measures the margin over logistic regression, checks slice gaps and calibration, and repeats the known limitations. Three points stand out. Simple models are strong on both datasets. Titanic is small, so its numbers carry real uncertainty. And Adult Income is a 1994 benchmark whose fifty thousand dollar threshold is dated. With more time I would add nested cross-validation, calibrate probabilities on a validation split from the training data, and test the cost of removing sensitive attributes on Adult.

## 10. Reproduce it, check it, submit it

Everything is reproducible. Install the requirements, run one command, and the same metrics come back, because the seed, the data hashes, and the library versions are pinned in the run manifest. The leakage tests re-derive the honesty guarantees from the artifacts, and the notebooks rerun the frozen protocol and assert the metrics match. The repository contains the skills, the agent code, both datasets, all artifacts, the reports, the notebooks, and this video. Thank you for watching.
