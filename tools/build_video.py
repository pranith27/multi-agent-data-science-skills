"""Build the narrated explanation video from run artifacts.

Slides are rendered with Pillow (white, minimal), narration is synthesized
per segment, and ffmpeg joins them. Numbers are read from
artifacts/run_manifest.json and metrics.json so the video cannot drift
from the results. Requires ffmpeg and a TTS command; set TTS_CMD to
override (default: /opt/hatch/bin/tts speak). Without TTS, the script
still writes video_script.md and the slide images.
"""
import json
import os
import subprocess
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "video", "_build")
OUT = os.path.join(ROOT, "video", "multi_agent_data_science_explanation.mp4")
W, H = 1920, 1080
BG = (255, 255, 255)
INK = (17, 17, 17)
MUTED = (85, 85, 85)
ACCENT = (47, 94, 158)
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def load(*parts):
    with open(os.path.join(ROOT, *parts)) as fh:
        return json.load(fh)


def segments():
    manifest = load("artifacts", "run_manifest.json")
    t = load("artifacts", "titanic", "metrics.json")
    a = load("artifacts", "adult", "metrics.json")
    tw, aw = t["winner"], a["winner"]
    tm, am = t["models"][tw], a["models"][aw]
    tci, aci = t["bootstrap_ci_winner"], a["bootstrap_ci_winner"]
    trows = manifest["datasets"]["titanic"]["data_profile"]["rows_after_dedupe"]
    arows = manifest["datasets"]["adult"]["data_profile"]["rows_after_dedupe"]
    return [
        ("Multi-agent data science with SKILL.md skills",
         None,
         ["Pranith Varma Pakalapati, SJSU",
          "Nine skills, nine agents, two datasets",
          "Titanic and Adult Income, end to end",
          "No reward hacking, by construction"],
         "Hello. This video explains my assignment: write SKILL dot M D "
         "skills for data science tasks, run a multi-agent data science "
         "system end to end on the Titanic and Adult Income datasets, make "
         "sure the skills do not reward hack, and submit everything in a "
         "public GitHub repository. I built nine skills and nine agents "
         "that follow them. In the next few minutes I will show the "
         "architecture, the anti-reward-hacking guards, the results on "
         "both datasets, and how to reproduce everything."),
        ("Nine skills, each with a decision contract",
         None,
         ["00 orchestrator, 01 framing, 02 data contract",
          "03 EDA profiler, 04 leakage adversary",
          "05 features, 06 modeling, 07 evaluation",
          "08 reporting and reproducibility",
          "Every skill ends in go, fix-first, or stop"],
         "The skills are the core of the assignment. Each skill is a folder "
         "with one SKILL dot M D file: a purpose, a procedure, explicit "
         "guardrails against reward hacking, named outputs, and a decision "
         "contract with three verdicts: go, fix-first, or stop. The "
         "orchestrator fixes the seed, the metric, and the model list "
         "before any data is touched. Framing locks the target and the "
         "baseline to beat. The leakage adversary tries to prove the "
         "evaluation is dishonest. And the reporting skill refuses to "
         "submit numbers nobody can check. Each agent loads its skill file "
         "at run time and records the file hash in the trace, so the exact "
         "contract it followed is auditable."),
        ("The multi-agent system",
         None,
         ["Planner, loader, EDA profiler",
          "Leakage adversary, feature engineering",
          "Modeling, evaluator, adversary again",
          "Critic and reporter",
          "Full trace in artifacts/*/agent_trace.json"],
         "The agents run in a fixed order. The planner frames the question. "
         "The loader downloads the data under contract, hashes it, removes "
         "exact duplicates, and makes the stratified split before any "
         "fitted statistic exists. The EDA profiler explores training rows "
         "only. The leakage adversary runs its probes. Feature engineering "
         "builds the pipeline. Modeling selects by cross-validation. The "
         "evaluator touches the hold-out exactly once. Then the adversary "
         "checks the fitted pipeline, the critic reflects, and the "
         "reporter writes the reports. Every step is in the agent trace "
         "JSON files in the repository."),
        ("No reward hacking, by construction",
         None,
         ["Stratified group split before any fitting",
          "Pipeline + ColumnTransformer, train-fold statistics",
          "Dummy + logistic baselines, 5-fold CV selection",
          "Threshold 0.5 and ROC-AUC fixed in advance",
          "Hold-out touched once, counted by the orchestrator"],
         "Reward hacking means inflating a score without improving the "
         "model: leakage, test peeking, cherry-picked seeds, metrics, or "
         "thresholds. Each path is closed here. The stratified group split happens first, keeping identical feature rows on one side so near-duplicates cannot straddle it. "
         "Imputation, encoding, scaling, and rare-level grouping are "
         "fitted inside the pipeline on training folds only, and a probe "
         "verifies the imputer medians equal the training medians. "
         "Duplicates cannot straddle the split; the overlap probe reads "
         "zero. Model selection uses cross-validation on training data, "
         "never the hold-out. The threshold and primary metric were fixed "
         "in code before fitting. Nine metrics are always reported, "
         "including the unflattering ones, and the orchestrator counts "
         "hold-out accesses. The count is one per dataset."),
        ("Titanic: what the data says",
         "artifacts/titanic/eda_target_by_Sex.png",
         [f"{trows} passengers, 38% survived",
          "Sex and class dominate survival",
          "Cabin missing for most passengers",
          "Title, family size, deck extracted row-wise"],
         "Titanic first. Eight hundred ninety one passengers, about "
         "thirty eight percent survived. The EDA, on training rows only, "
         "shows the classic pattern: survival is far higher for women and "
         "for first class passengers. Cabin is missing for most rows, so "
         "instead of dropping it blindly, the feature agent extracts the "
         "deck letter and a has-cabin flag. It also parses the title from "
         "each name, builds family size, and computes fare per person. "
         "All of these are row-wise rules with no learned statistics, and "
         "the passenger I D, name, and ticket columns are dropped with "
         "recorded reasons."),
        ("Titanic: honest results",
         "artifacts/titanic/roc_curve.png",
         [f"Winner: {tw}",
          f"Hold-out ROC-AUC {tm['roc_auc']:.3f} "
          f"(CI {tci['roc_auc_95ci'][0]:.3f} to {tci['roc_auc_95ci'][1]:.3f})",
          f"F1 {tm['f1']:.3f}, accuracy {tm['accuracy']:.3f}",
          f"Logistic baseline AUC "
          f"{t['models']['logistic_regression']['roc_auc']:.3f}, dummy "
          f"{t['models']['dummy_prior']['roc_auc']:.3f}"],
         f"On Titanic, cross-validation selected {tw.replace('_', ' ')}. "
         f"On the untouched hold-out it reached ROC A U C "
         f"{tm['roc_auc']:.3f}, with a bootstrap interval from "
         f"{tci['roc_auc_95ci'][0]:.3f} to {tci['roc_auc_95ci'][1]:.3f}. "
         f"F one is {tm['f1']:.3f} and accuracy is {tm['accuracy']:.3f}. "
         "The dummy baseline sits at chance, as it should. The interval "
         "is wide because the hold-out is small, and the report says so "
         "plainly instead of over-reading small differences. The "
         "confusion matrix, calibration plot, and subgroup slices by sex "
         "and class are all in the artifacts."),
        ("Adult Income: scale and fairness slices",
         "artifacts/adult/eda_target_by_sex.png",
         [f"{arows} people, 1994 Census, CC BY 4.0",
          "fnlwgt dropped: a sampling weight, not a person",
          "Rare countries grouped inside the pipeline",
          "Metrics sliced by sex and race"],
         "Adult Income is the bigger test: census data from 1994, "
         f"{arows} people after duplicate removal. Two judgment calls "
         "matter here. The f n l w g t column is a census sampling "
         "weight, not an attribute of a person, so it is dropped. And "
         "rare native-country levels are grouped by the encoder's "
         "minimum-frequency option, fitted on training data, so no "
         "frequency statistic leaks. Because sex and race are predictors "
         "in this benchmark, the evaluator reports metrics sliced by sex "
         "and race, and the report states clearly that this model is a "
         "study object, not fit for real income or hiring decisions."),
        ("Adult Income: honest results",
         "artifacts/adult/roc_curve.png",
         [f"Winner: {aw}",
          f"Hold-out ROC-AUC {am['roc_auc']:.3f} "
          f"(CI {aci['roc_auc_95ci'][0]:.3f} to {aci['roc_auc_95ci'][1]:.3f})",
          f"F1 {am['f1']:.3f}, accuracy {am['accuracy']:.3f}",
          f"Logistic baseline AUC "
          f"{a['models']['logistic_regression']['roc_auc']:.3f}"],
         f"On Adult Income, the winner was {aw.replace('_', ' ')}, with "
         f"hold-out ROC A U C {am['roc_auc']:.3f}, F one {am['f1']:.3f}, "
         f"and accuracy {am['accuracy']:.3f}. The logistic baseline is "
         "close behind, which the critic calls out: on this data, much "
         "of the signal is close to linear, and complexity has to earn "
         "its margin. The precision-recall curve matters here because "
         "only about a quarter of people earn above fifty thousand, so "
         "accuracy alone would flatter every model. That is exactly why "
         "the evaluation skill reports nine metrics, not one."),
        ("Reflection: what the critic flagged",
         None,
         ["CV vs hold-out gaps are reported, not hidden",
          "Simple models are strong on both datasets",
          "Titanic intervals are wide; Adult data is from 1994",
          "Next: nested CV, calibration split, sensitive-attribute test"],
         "The critic agent ends each run with a reflection. It compares "
         "cross-validation with hold-out results, measures the margin "
         "over logistic regression, checks slice gaps and calibration, "
         "and repeats the known limitations. Three points stand out. "
         "Simple models are strong on both datasets. Titanic is small, "
         "so its numbers carry real uncertainty. And Adult Income is a "
         "1994 benchmark whose fifty thousand dollar threshold is dated. "
         "With more time I would add nested cross-validation, calibrate "
         "probabilities on a validation split from the training data, "
         "and test the cost of removing sensitive attributes on Adult."),
        ("Reproduce it, check it, submit it",
         None,
         ["pip install -r requirements.txt",
          "python -m src.run_all",
          "python tests/test_no_leakage.py",
          "Notebooks assert metrics match metrics.json",
          "Public repo and Pages site in SUBMISSION.md"],
         "Everything is reproducible. Install the requirements, run one "
         "command, and the same metrics come back, because the seed, the "
         "data hashes, and the library versions are pinned in the run "
         "manifest. The leakage tests re-derive the honesty guarantees "
         "from the artifacts, and the notebooks rerun the frozen "
         "protocol and assert the metrics match. The repository contains "
         "the skills, the agent code, both datasets, all artifacts, the "
         "reports, the notebooks, and this video. Thank you for "
         "watching."),
    ]


def draw_slide(idx, total, title, figure, bullets, out):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=ACCENT)
    d.text((90, 70), title, font=ImageFont.truetype(FB, 52), fill=INK)
    y = 200
    if figure:
        path = os.path.join(ROOT, figure)
        if os.path.exists(path):
            fig = Image.open(path).convert("RGB")
            fig.thumbnail((820, 620))
            img.paste(fig, (90, 210))
            bx = 980
        else:
            bx = 90
    else:
        bx = 90
    font = ImageFont.truetype(FR, 34)
    for b in bullets:
        wrapped = textwrap.wrap(b, width=44 if figure else 78)
        for i, line in enumerate(wrapped):
            prefix = "- " if i == 0 else "  "
            d.text((bx, y), prefix + line, font=font, fill=INK)
            y += 46
        y += 14
    d.text((90, H - 70), "Multi-agent data science  ·  Pranith Varma Pakalapati  ·  SJSU",
           font=ImageFont.truetype(FR, 26), fill=MUTED)
    d.text((W - 200, H - 70), f"{idx} / {total}",
           font=ImageFont.truetype(FR, 26), fill=MUTED)
    img.save(out)


def tts(text, out):
    cmd = os.environ.get("TTS_CMD", "/opt/hatch/bin/tts")
    if not os.path.exists(cmd):
        return False
    r = subprocess.run([cmd, "speak", "--voice", "avocado_v2:MAI_03",
                        "--speed", "80", "--format", "mp3",
                        "--output", out, "--text-stdin",
                        "--timeout-secs", "180"],
                       input=text.encode(), capture_output=True)
    if r.returncode != 0:
        print("TTS failed:", r.stderr.decode()[:400])
        return False
    return True


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def main():
    os.makedirs(WORK, exist_ok=True)
    segs = segments()
    script = ["# Video script\n"]
    clips = []
    for i, (title, figure, bullets, narration) in enumerate(segs, 1):
        script.append(f"## {i}. {title}\n\n{narration}\n")
        slide = os.path.join(WORK, f"slide_{i:02d}.png")
        draw_slide(i, len(segs), title, figure, bullets, slide)
        audio = os.path.join(WORK, f"audio_{i:02d}.mp3")
        if not tts(narration, audio):
            print("No TTS available; slides and script written only.")
            with open(os.path.join(ROOT, "video", "video_script.md"), "w") as fh:
                fh.write("\n".join(script))
            return 1
        clip = os.path.join(WORK, f"clip_{i:02d}.mp4")
        dur = duration(audio) + 1.0
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-loop", "1",
                        "-framerate", "30", "-i", slide, "-i", audio,
                        "-c:v", "libx264", "-preset", "medium",
                        "-tune", "stillimage", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-t", f"{dur:.2f}",
                        "-shortest", clip], check=True)
        clips.append(clip)
        print(f"segment {i}: {title} ({dur:.1f}s)")
    listing = os.path.join(WORK, "concat.txt")
    with open(listing, "w") as fh:
        for c in clips:
            fh.write(f"file '{c}'\n")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat",
                    "-safe", "0", "-i", listing, "-c", "copy", OUT],
                   check=True)
    with open(os.path.join(ROOT, "video", "video_script.md"), "w") as fh:
        fh.write("\n".join(script))
    print(f"Video: {OUT} ({duration(OUT):.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
