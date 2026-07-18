import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-credit-risk")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/credit-risk-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def population_stability_index(expected, actual, bins=10):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if not len(expected) or not len(actual):
        return 0.0
    boundaries = np.unique(
        np.quantile(expected, np.linspace(0, 1, bins + 1))
    )
    if len(boundaries) < 3:
        return 0.0
    boundaries[0], boundaries[-1] = -np.inf, np.inf
    expected_pct = np.histogram(expected, boundaries)[0] / len(expected)
    actual_pct = np.histogram(actual, boundaries)[0] / len(actual)
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)
    return float(
        np.sum(
            (actual_pct - expected_pct)
            * np.log(actual_pct / expected_pct)
        )
    )


def characteristic_stability_index(train, test, max_features=100):
    values = {}
    common = list(train.columns.intersection(test.columns))[:max_features]
    for column in common:
        if train[column].dtype.kind in "biufc":
            values[column] = population_stability_index(
                train[column], test[column]
            )
        else:
            expected = train[column].fillna("__MISSING__").value_counts(
                normalize=True
            )
            actual = test[column].fillna("__MISSING__").value_counts(
                normalize=True
            )
            categories = expected.index.union(actual.index)
            e = expected.reindex(categories, fill_value=1e-6).clip(1e-6)
            a = actual.reindex(categories, fill_value=1e-6).clip(1e-6)
            values[column] = float(
                ((a - e) * np.log(a / e)).sum()
            )
    return {
        "by_feature": values,
        "maximum": max(values.values(), default=0.0),
        "mean": float(np.mean(list(values.values())))
        if values
        else 0.0,
    }


def _save_curve(x, y, title, xlabel, ylabel, path, baseline=None):
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(x, y, linewidth=2)
    if baseline:
        axis.plot(*baseline, linestyle="--", color="grey")
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate_binary_classifier(
    y_true,
    scores,
    threshold,
    plots_dir,
    train_scores=None,
):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    scores = np.clip(np.asarray(scores), 1e-7, 1 - 1e-7)
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    specificity = tn / max(tn + fp, 1)
    sensitivity = tp / max(tp + fn, 1)

    fpr, tpr, _ = roc_curve(y_true, scores)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, scores)
    ks_values = tpr - fpr
    order = np.argsort(scores)[::-1]
    sorted_target = y_true[order]
    population = np.arange(1, len(y_true) + 1) / len(y_true)
    gains = np.cumsum(sorted_target) / max(sorted_target.sum(), 1)
    lift = gains / population
    probability_true, probability_predicted = calibration_curve(
        y_true, scores, n_bins=10, strategy="quantile"
    )

    _save_curve(
        fpr, tpr, "ROC Curve", "False Positive Rate",
        "True Positive Rate", plots_dir / "roc_curve.png",
        baseline=([0, 1], [0, 1]),
    )
    _save_curve(
        recall_curve, precision_curve, "Precision-Recall Curve",
        "Recall", "Precision", plots_dir / "pr_curve.png",
    )
    _save_curve(
        fpr, ks_values, "KS Curve", "False Positive Rate",
        "TPR - FPR", plots_dir / "ks_curve.png",
    )
    _save_curve(
        population, gains, "Cumulative Gains Curve",
        "Population Fraction", "Captured Bad Fraction",
        plots_dir / "gain_curve.png",
        baseline=([0, 1], [0, 1]),
    )
    _save_curve(
        population, lift, "Lift Curve", "Population Fraction",
        "Lift", plots_dir / "lift_curve.png",
        baseline=([0, 1], [1, 1]),
    )
    _save_curve(
        probability_predicted,
        probability_true,
        "Calibration Curve",
        "Mean Predicted Probability",
        "Observed Default Rate",
        plots_dir / "calibration_curve.png",
        baseline=([0, 1], [0, 1]),
    )
    display = ConfusionMatrixDisplay(
        np.array([[tn, fp], [fn, tp]])
    )
    display.plot(cmap="Blues")
    display.ax_.set_title("Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(
        plots_dir / "confusion_matrix.png", dpi=140
    )
    plt.close(display.figure_)

    roc_auc = float(roc_auc_score(y_true, scores))
    approved = predictions == 0
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "specificity": float(specificity),
        "sensitivity": float(sensitivity),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": roc_auc,
        "gini": float(2 * roc_auc - 1),
        "ks": float(np.max(ks_values)),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "log_loss": float(log_loss(y_true, scores)),
        "brier_score": float(brier_score_loss(y_true, scores)),
        "bad_rate": float(np.mean(y_true)),
        "approval_rate": float(np.mean(approved)),
        "default_rate_approved": float(
            np.mean(y_true[approved]) if approved.any() else 0
        ),
        "capture_rate": float(sensitivity),
        "psi": (
            population_stability_index(train_scores, scores)
            if train_scores is not None
            else 0.0
        ),
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    return {"metrics": metrics, "plots_dir": str(plots_dir)}
