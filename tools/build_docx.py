"""Build reports/final_report.docx from artifacts (all text black).

Run with a Python that has python-docx. Convert to PDF with LibreOffice:
    soffice --headless --convert-to pdf reports/final_report.docx --outdir reports
"""
import json
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLACK = RGBColor(0, 0, 0)


def load(*parts):
    with open(os.path.join(ROOT, *parts)) as fh:
        return json.load(fh)


def f(x, d=3):
    return f"{x:.{d}f}"


def style(doc):
    s = doc.styles["Normal"]
    s.font.name = "Calibri"
    s.font.size = Pt(10.5)
    s.font.color.rgb = BLACK
    for name, size in [("Heading 1", 14), ("Heading 2", 12),
                       ("Heading 3", 11)]:
        hs = doc.styles[name]
        hs.font.name = "Calibri"
        hs.font.size = Pt(size)
        hs.font.bold = True
        hs.font.color.rgb = BLACK


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.color.rgb = BLACK
                r.font.size = Pt(8.5)
                r.font.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.color.rgb = BLACK
                    r.font.size = Pt(8.5)
    doc.add_paragraph()


def metrics_rows(metrics):
    cols = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
            "precision", "recall", "f1", "log_loss", "brier"]
    headers = ["Model"] + [c.replace("_", " ").title() for c in cols]
    rows = [[name] + [f(m[c]) for c in cols] for name, m in metrics.items()]
    return headers, rows


def main():
    manifest = load("artifacts", "run_manifest.json")
    doc = Document()
    style(doc)
    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    title = doc.add_heading("Multi-agent data science with SKILL.md skills", 1)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph("Pranith Varma Pakalapati, SJSU")
    doc.add_paragraph(
        "Assignment: write or reuse SKILL.md skills for data science tasks, "
        "run a multi-agent data science system end to end on Titanic and "
        "Adult Income with no reward hacking, and submit a public GitHub "
        "URL with all artifacts and an explanation video.")

    doc.add_heading("Executive summary", 2)
    results = {}
    for key in ["titanic", "adult"]:
        m = load("artifacts", key, "metrics.json")
        results[key] = m
        w = m["models"][m["winner"]]
        ci = m["bootstrap_ci_winner"]
        profile = manifest["datasets"][key]["data_profile"]
        name = "Titanic" if key == "titanic" else "Adult Income"
        doc.add_paragraph(
            f"{name} ({profile['rows_after_dedupe']} rows after duplicate "
            f"removal): the winner selected by cross-validation was "
            f"{m['winner']}, with hold-out ROC-AUC {f(w['roc_auc'])} "
            f"(95% CI {f(ci['roc_auc_95ci'][0])} to "
            f"{f(ci['roc_auc_95ci'][1])}), F1 {f(w['f1'])}, and accuracy "
            f"{f(w['accuracy'])}. The logistic baseline reached ROC-AUC "
            f"{f(m['models']['logistic_regression']['roc_auc'])} and the "
            f"prior dummy {f(m['models']['dummy_prior']['roc_auc'])}.")
    doc.add_paragraph(
        "Nine SKILL.md skills and nine agents ran the full workflow on both "
        "datasets. All leakage probes passed and each hold-out was "
        "evaluated exactly once.")

    doc.add_heading("The skills and the agents", 2)
    doc.add_paragraph(
        "Each skill is a folder with one SKILL.md file: frontmatter, "
        "purpose, procedure, anti-reward-hacking guardrails, named outputs, "
        "and a go / fix-first / stop decision contract. Agents load their "
        "skill at run time and record its SHA-256 hash in the agent trace. "
        "The orchestrator halts the run on any non-go verdict.")
    add_table(doc, ["Skill", "Agent", "What it protects"], [
        ["00-orchestrator", "Orchestrator", "Order, fixed seed and metric, hold-out count"],
        ["01-data-question-framing", "Planner", "Target, unit, primary metric, baseline"],
        ["02-data-loading-contract", "Loader", "Source, license, schema, hash, duplicates"],
        ["03-eda-profiler", "EDA profiler", "Exploration on training rows only"],
        ["04-leakage-adversary", "Leakage adversary", "Target, duplicate, fit-scope probes"],
        ["05-cleaning-feature-engineering", "Feature engineering", "Statistics fitted inside the pipeline"],
        ["06-baseline-modeling", "Modeling", "Baselines, CV-only selection, frozen winner"],
        ["07-evaluation-validation", "Evaluator", "One hold-out pass, multi-metric, slices"],
        ["08-reporting-reproducibility", "Critic + reporter", "Traced numbers, honest limitations"],
    ])

    doc.add_heading("How reward hacking is prevented", 2)
    add_table(doc, ["Hack", "Guard", "Evidence"], [
        ["Preprocessing fitted on all rows",
         "Split first; statistics inside the Pipeline",
         "Fit-scope probe: imputer medians equal training medians"],
        ["Duplicates across the split",
         "Dedupe before splitting; stratified group split",
         "Duplicate-overlap probe = 0"],
        ["Post-outcome or ID features",
         "Framing lists them; drops with reasons; suspicious-feature probe",
         "Leakage report (pre)"],
        ["Tuning on the test set",
         "CV on training data only; winner frozen",
         "cv_results.csv and trace order"],
        ["Threshold or metric shopping",
         "Threshold 0.5 and ROC-AUC fixed in config; 9 metrics always shown",
         "metrics.json"],
        ["Seed shopping", "Seed 42 fixed and recorded", "run_manifest.json"],
        ["Selective reporting",
         "Losing models, slices, calibration, critic findings published",
         "This report and predictions_holdout.csv"],
        ["Repeated hold-out peeking",
         "Access counter; reporting blocked unless count is 1",
         "run_manifest.json"],
    ])

    for key, name in [("titanic", "Titanic"), ("adult", "Adult Income")]:
        m = results[key]
        doc.add_heading(f"{name} results", 2)
        headers, rows = metrics_rows(m["models"])
        add_table(doc, headers, rows)
        w = m["models"][m["winner"]]
        cm = w["confusion_matrix"]
        doc.add_paragraph(
            f"Winner confusion matrix at threshold 0.5: true negatives "
            f"{cm[0][0]}, false positives {cm[0][1]}, false negatives "
            f"{cm[1][0]}, true positives {cm[1][1]}, on {w['n']} hold-out "
            "rows.")
        for fig, caption in [
                ("roc_curve.png", f"{name} hold-out ROC curves"),
                ("confusion_matrix.png", f"{name} winner confusion matrix"),
                ("calibration.png", f"{name} winner calibration")]:
            path = os.path.join(ROOT, "artifacts", key, fig)
            doc.add_picture(path, width=Inches(4.6))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in cap.runs:
                r.font.size = Pt(9)
        doc.add_heading(f"{name} subgroup slices (winner)", 3)
        add_table(doc, ["Slice", "Group", "n", "Positive rate", "Accuracy",
                        "F1", "ROC-AUC"],
                  [[s["slice_column"], s["slice_value"], s["n"],
                    f(s["positive_rate"], 2), f(s["accuracy"]), f(s["f1"]),
                    f(s["roc_auc"]) if s["roc_auc"] is not None else "n/a"]
                   for s in m["slices_winner"]])

    doc.add_heading("Reflection", 2)
    doc.add_paragraph(
        "The critic agent compared cross-validation with hold-out results, "
        "measured the winner's margin over logistic regression, checked "
        "subgroup gaps and calibration, and repeated each dataset's known "
        "limitations; its findings are in the per-dataset Markdown "
        "reports. Across both runs: simple models are strong, so "
        "complexity must earn its margin; Titanic is small, so its "
        "intervals are wide; Adult Income is a 1994 benchmark with sex and "
        "race as predictors, reported with slices and not presented as "
        "fit for real decisions. Next steps would be nested "
        "cross-validation, probability calibration on a training "
        "validation split, and a sensitive-attribute removal test on "
        "Adult.")

    doc.add_heading("Reproduction", 2)
    doc.add_paragraph("pip install -r requirements.txt")
    doc.add_paragraph("python -m src.run_all")
    doc.add_paragraph("python tests/test_no_leakage.py")
    doc.add_paragraph("python tests/test_skills.py")
    doc.add_paragraph(
        "Versions, seed, and data hashes are pinned in "
        "artifacts/run_manifest.json. The notebooks rerun the frozen "
        "protocol and assert that reproduced metrics match metrics.json.")

    doc.add_heading("Sources", 2)
    doc.add_paragraph(
        "Titanic: Kaggle Titanic training file (public benchmark). "
        "Adult Income: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. "
        "UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 "
        "(CC BY 4.0). Skill design patterns adapted in original wording "
        "from Emily2040/data-science-agent-skills, "
        "business-science/ai-data-science-team, and "
        "K-Dense-AI/agentic-data-scientist.")

    out = os.path.join(ROOT, "reports", "final_report.docx")
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
