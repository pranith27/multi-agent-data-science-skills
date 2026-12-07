# Skills index

Nine `SKILL.md` skills drive this project. Each skill is a portable folder
with one `SKILL.md` file: frontmatter (`name`, `description`), a procedure,
explicit anti-reward-hacking guardrails, named outputs, and a
`go / fix-first / stop` decision contract. Each agent in `src/agents.py`
loads its skill file at run time, records the skill name and file hash in
the agent trace, and follows the contract.

| Skill | Agent | What it protects |
|---|---|---|
| [00-orchestrator](00-orchestrator/SKILL.md) | Orchestrator | Order of operations, fixed seed/metric, hold-out access count |
| [01-data-question-framing](01-data-question-framing/SKILL.md) | Planner | Target, unit, primary metric, and baseline fixed before data |
| [02-data-loading-contract](02-data-loading-contract/SKILL.md) | Loader | Source, license, schema, hash, duplicate count |
| [03-eda-profiler](03-eda-profiler/SKILL.md) | EDA profiler | Exploration on training data only |
| [04-leakage-adversary](04-leakage-adversary/SKILL.md) | Leakage adversary | Target, duplicate, fit-scope, and suspicious-feature probes |
| [05-cleaning-feature-engineering](05-cleaning-feature-engineering/SKILL.md) | Feature engineering | All learned statistics fitted inside the pipeline |
| [06-baseline-modeling](06-baseline-modeling/SKILL.md) | Modeling | Dummy + logistic baselines, CV-only selection, frozen winner |
| [07-evaluation-validation](07-evaluation-validation/SKILL.md) | Evaluator | One hold-out pass, multi-metric, calibration, slices, intervals |
| [08-reporting-reproducibility](08-reporting-reproducibility/SKILL.md) | Reporter + critic | Numbers traced to artifacts, honest limitations, rerun check |

## Design sources

The assignment pointed at several public skill and agent libraries. The
patterns adapted here, in original wording, are:

- Judgment-heavy skills with explicit decision contracts and leakage probes
  (`go / fix-first / stop` verdicts), after
  [Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills).
- A team of specialized agents (loader, cleaner, EDA, feature engineering,
  modeling) coordinated end to end, after
  [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team).
- A planning, execution, validation, and reflection loop, after
  [K-Dense-AI/agentic-data-scientist](https://github.com/K-Dense-AI/agentic-data-scientist).
- Broad lifecycle coverage (cleaning, EDA, modeling) as separate skills,
  after [ericwang915/data-scientist-skills](https://github.com/ericwang915/data-scientist-skills).

No skill text was copied from those repositories; the contracts above were
written for this project and are enforced by code in `src/` and checked by
`tests/`.
