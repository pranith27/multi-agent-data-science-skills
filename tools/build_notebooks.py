"""Build the two walkthrough notebooks (executed afterwards with nbconvert).

Each notebook reruns the frozen protocol for one dataset and asserts that
its hold-out metrics match artifacts/<dataset>/metrics.json, which is the
reproducibility check promised by skills/08-reporting-reproducibility.
"""
import json
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def build(dataset: str, title: str, slice_col: str):
    metrics = json.load(open(os.path.join(ROOT, "artifacts", dataset,
                                          "metrics.json")))
    winner = metrics["winner"]
    cells = [
        md(f"# {title}\n\n"
           "Multi-agent data science with `SKILL.md` skills. This notebook "
           "reruns the frozen protocol for this dataset: stratified group split "
           "before any fitting, sklearn Pipeline preprocessing, dummy and "
           "logistic baselines, 5-fold cross-validation on training data "
           "only, and one hold-out evaluation. It ends by asserting that "
           "the reproduced metrics match `artifacts/" + dataset +
           "/metrics.json`."),
        code("import json, os, sys\n"
             "sys.path.insert(0, os.path.abspath('..'))\n"
             "import pandas as pd\n"
             "from src.config import DATASETS, SEED, HOLDOUT_FRACTION\n"
             "from src.data import LOADERS\n"
             "from src.features import build_pipeline, FEATURE_SPECS\n"
             "from src.evaluate import compute_metrics\n"
             f"DATASET = '{dataset}'\n"
             "spec = DATASETS[DATASET]\n"
             "print(spec['question'])\n"
             "print('Unit:', spec['unit'])"),
        md("## 1. Load under contract\n\n"
           "Raw files are hashed, exact duplicates removed and counted, "
           "then the stratified split is made before any fitted statistic "
           "exists (skills 02 and 00)."),
        code("df, meta = LOADERS[DATASET]()\n"
             "target = spec['target']\n"
             "y_all = (df[target] == spec['positive_label']).astype(int) if df[target].dtype == object else df[target].astype(int)\n"
             "from src.data import make_split\n"
             "train, test = make_split(df, target, spec['positive_label'], HOLDOUT_FRACTION, SEED)\n"
             "y_train = (train[target] == spec['positive_label']).astype(int).values if train[target].dtype == object else train[target].astype(int).values\n"
             "y_test = (test[target] == spec['positive_label']).astype(int).values if test[target].dtype == object else test[target].astype(int).values\n"
             "X_train, X_test = train.drop(columns=[target]), test.drop(columns=[target])\n"
             "print(meta)\n"
             "print(f'train={len(train)} holdout={len(test)} positive rate train={y_train.mean():.3f} holdout={y_test.mean():.3f}')"),
        md("## 2. EDA on training data only\n\n"
           "Exploration never touches hold-out rows (skill 03)."),
        code("train_y = train.copy(); train_y['_y'] = y_train\n"
             f"print(train_y.groupby('{slice_col}', dropna=False)['_y'].agg(['mean', 'count']))\n"
             "from IPython.display import Image\n"
             f"Image(filename='../artifacts/{dataset}/eda_missingness.png')"),
        md("## 3. Leakage probes\n\n"
           "The adversary checks duplicate overlap and stratification "
           "before any model exists (skill 04)."),
        code("train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))\n"
             "test_hashes = set(pd.util.hash_pandas_object(X_test, index=False))\n"
             "print('duplicate rows straddling the split:', len(train_hashes & test_hashes))\n"
             "print('stratification gap:', abs(y_train.mean() - y_test.mean()))\n"
             "assert len(train_hashes & test_hashes) == 0"),
        md("## 4. Cross-validation on training data only\n\n"
           "Dummy and logistic baselines first, then the predeclared "
           "candidates. Selection uses CV ROC-AUC; the hold-out is still "
           "untouched (skill 06)."),
        code("from sklearn.model_selection import StratifiedKFold, cross_validate\n"
             "from src.config import MODEL_NAMES, CV_FOLDS\n"
             "cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)\n"
             "rows = []\n"
             "for name in MODEL_NAMES:\n"
             "    s = cross_validate(build_pipeline(DATASET, name), X_train, y_train, cv=cv, scoring={'roc_auc': 'roc_auc', 'f1': 'f1'}, n_jobs=-1)\n"
             "    rows.append({'model': name, 'cv_roc_auc': s['test_roc_auc'].mean(), 'cv_f1': s['test_f1'].mean()})\n"
             "pd.DataFrame(rows)"),
        md(f"## 5. Frozen winner, one hold-out evaluation\n\n"
           f"Cross-validation selected **{winner}**. It is refitted on the "
           "full training split and evaluated once, with the threshold "
           "fixed at 0.5 (skill 07)."),
        code(f"winner = '{winner}'\n"
             "pipe = build_pipeline(DATASET, winner).fit(X_train, y_train)\n"
             "prob = pipe.predict_proba(X_test)[:, 1]\n"
             "m = compute_metrics(y_test, prob)\n"
             "saved = json.load(open(f'../artifacts/{DATASET}/metrics.json'))['models'][winner]\n"
             "for k in ['roc_auc', 'f1', 'accuracy']:\n"
             "    print(k, round(m[k], 4), 'saved:', round(saved[k], 4))\n"
             "    assert abs(m[k] - saved[k]) < 1e-9, k\n"
             "print('Reproduction check passed: notebook metrics match metrics.json')"),
        code(f"Image(filename='../artifacts/{dataset}/roc_curve.png')"),
        code(f"Image(filename='../artifacts/{dataset}/confusion_matrix.png')"),
        md("## 6. Reflection\n\n"
           "See `reports/" + dataset + "_report.md` for the critic's "
           "reflection, subgroup slices, bootstrap intervals, and "
           "limitations. The honest summary: the winner beats the dummy "
           "baseline by a wide margin, the logistic baseline is the "
           "reference for whether complexity earns its keep, and the "
           "hold-out was touched exactly once in the recorded run."),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"}})
    out = os.path.join(ROOT, "notebooks", f"{dataset}_walkthrough.ipynb")
    with open(out, "w") as fh:
        nbf.write(nb, fh)
    print("wrote", out)


if __name__ == "__main__":
    build("titanic", "Titanic survival - multi-agent walkthrough", "Sex")
    build("adult", "Adult Income - multi-agent walkthrough", "sex")
