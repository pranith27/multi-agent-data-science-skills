"""Orchestrator: runs the multi-agent system end to end on both datasets.

Usage:
    python -m src.run_all              # both datasets
    python -m src.run_all titanic      # one dataset
    python -m src.run_all adult
"""
from __future__ import annotations

import json
import os
import platform
import sys

import matplotlib
import numpy
import pandas
import sklearn

from .agents import (CriticAgent, EDAAgent, EvaluatorAgent,
                     FeatureEngineeringAgent, LeakageAdversaryAgent,
                     LoaderAgent, ModelingAgent, PlannerAgent, RunState)
from .config import DATASETS, ROOT, SEED
from .report import ReporterAgent


def run_dataset(key: str) -> RunState:
    spec = DATASETS[key]
    out_dir = os.path.join(ROOT, "artifacts", key)
    os.makedirs(out_dir, exist_ok=True)
    state = RunState(dataset=key, spec=spec, out_dir=out_dir)

    sequence = [
        (PlannerAgent(), {}),
        (LoaderAgent(), {}),
        (EDAAgent(), {}),
        (LeakageAdversaryAgent(), {"phase": "pre"}),
        (FeatureEngineeringAgent(), {}),
        (ModelingAgent(), {}),
        (EvaluatorAgent(), {}),
        (LeakageAdversaryAgent(), {"phase": "post"}),
        (CriticAgent(), {}),
        (ReporterAgent(), {}),
    ]
    for agent, kwargs in sequence:
        result = agent.run(state, **kwargs)
        state.trace.append(result.to_dict())
        print(f"[{key}] {result.agent}: {result.verdict}")
        for finding in result.findings:
            print(f"    - {finding}")
        if result.verdict != "go":
            print(f"[{key}] {result.verdict.upper()} verdict from "
                  f"{result.agent}; halting run until it is resolved.")
            break

    with open(os.path.join(out_dir, "agent_trace.json"), "w") as fh:
        json.dump({"dataset": key, "seed": SEED,
                   "holdout_access_count": state.holdout_access_count,
                   "trace": state.trace}, fh, indent=2)
    return state


def write_manifest(states) -> None:
    manifest = {
        "seed": SEED,
        "python": platform.python_version(),
        "libraries": {"scikit-learn": sklearn.__version__,
                      "pandas": pandas.__version__,
                      "numpy": numpy.__version__,
                      "matplotlib": matplotlib.__version__},
        "datasets": {
            s.dataset: {
                "winner": s.results.get("winner"),
                "holdout_access_count": s.holdout_access_count,
                "data_profile": s.results.get("data_profile"),
                "holdout_metrics": s.results.get("holdout_metrics"),
                "leakage_verdicts": [r["verdict"] for r in
                                     s.results.get("leakage_reports", [])],
            } for s in states},
    }
    path = os.path.join(ROOT, "artifacts", "run_manifest.json")
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Manifest written to {path}")


def main(argv):
    keys = argv[1:] or ["titanic", "adult"]
    states = [run_dataset(k) for k in keys]
    write_manifest(states)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
