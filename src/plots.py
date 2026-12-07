"""Artifact plots: EDA, evaluation curves, calibration, importance."""
from __future__ import annotations

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150,
                     "axes.titlesize": 11, "axes.labelsize": 10})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_missingness(df, path, title):
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7, max(2.2, 0.45 * len(miss) + 1)))
    if len(miss):
        sns.barplot(x=miss.values * 100, y=miss.index, ax=ax, color="#4C72B0")
        ax.set_xlabel("Missing (%)")
    else:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title(title)
    return _save(fig, path)


def plot_target_by_group(df, target, group, path, title):
    rates = df.groupby(group, dropna=False)[target].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sns.barplot(x=rates.index.astype(str), y=rates["mean"].values, ax=ax,
                color="#4C72B0")
    ax.set_ylabel(f"Positive rate ({target})")
    ax.set_xlabel(group)
    ax.set_ylim(0, 1)
    for i, (rate, n) in enumerate(zip(rates["mean"], rates["count"])):
        ax.text(i, rate + 0.02, f"{rate:.2f}\nn={n}", ha="center", fontsize=8)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, path)


def plot_numeric_distributions(df, columns, path, title):
    cols = [c for c in columns if c in df.columns][:6]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5))
    for ax, col in zip(axes.flat, cols):
        sns.histplot(df[col].dropna(), ax=ax, color="#4C72B0", bins=30)
        ax.set_title(col)
    for ax in axes.flat[len(cols):]:
        ax.set_axis_off()
    fig.suptitle(title)
    return _save(fig, path)


def plot_confusion(y_true, y_pred, path, title, labels):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, ax=ax, colorbar=False,
        cmap="Blues")
    ax.set_title("\n".join(textwrap.wrap(title, width=42)))
    return _save(fig, path)


def plot_roc(models_probs, y_true, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, prob in models_probs.items():
        RocCurveDisplay.from_predictions(y_true, prob, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_title(title)
    return _save(fig, path)


def plot_pr(models_probs, y_true, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, prob in models_probs.items():
        PrecisionRecallDisplay.from_predictions(y_true, prob, ax=ax, name=name)
    ax.set_title(title)
    return _save(fig, path)


def plot_calibration(y_true, y_prob, path, title):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10,
                                            strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(mean_pred, frac_pos, "o-", label="Winner model")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.legend()
    ax.set_title(title)
    return _save(fig, path)


def plot_importance(importances, path, title, top=15):
    items = sorted(importances.items(), key=lambda kv: kv[1],
                   reverse=True)[:top]
    names = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=values, y=names, ax=ax, color="#4C72B0")
    ax.set_xlabel("Permutation importance (ROC-AUC drop, training data)")
    ax.set_title(title)
    return _save(fig, path)
