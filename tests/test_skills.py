"""Skill contract checks: every SKILL.md is complete and enforceable."""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def skill_files():
    return sorted(glob.glob(os.path.join(ROOT, "skills", "*", "SKILL.md")))


def test_nine_skills_exist():
    assert len(skill_files()) == 9, skill_files()


def test_each_skill_has_contract():
    for path in skill_files():
        text = open(path).read()
        assert re.search(r"^name:\s*\S+", text, re.M), path
        assert re.search(r"^description:\s*.+", text, re.M), path
        for section in ["## Purpose", "## Procedure",
                        "## Guardrails against reward hacking",
                        "## Outputs", "## Decision contract"]:
            assert section in text, f"{path} missing {section}"
        for verdict in ["`go`", "`fix-first`", "`stop`"]:
            assert verdict in text, f"{path} missing verdict {verdict}"


def test_agents_reference_existing_skills():
    from src.agents import (CriticAgent, EDAAgent, EvaluatorAgent,
                            FeatureEngineeringAgent, LeakageAdversaryAgent,
                            LoaderAgent, ModelingAgent, PlannerAgent)
    from src.report import ReporterAgent
    for cls in [PlannerAgent, LoaderAgent, EDAAgent, LeakageAdversaryAgent,
                FeatureEngineeringAgent, ModelingAgent, EvaluatorAgent,
                CriticAgent, ReporterAgent]:
        agent = cls()  # raises if the SKILL.md is missing or malformed
        assert agent.skill_name and agent.skill_sha256


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All skill tests passed.")
