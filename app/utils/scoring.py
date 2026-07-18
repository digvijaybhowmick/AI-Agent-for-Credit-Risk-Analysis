import numpy as np
from sklearn.metrics import (
    make_scorer,
    recall_score,
    roc_curve,
)


def _positive_scores(values):
    array = np.asarray(values)
    return array[:, 1] if array.ndim == 2 else array


def ks_score(y_true, y_score):
    scores = _positive_scores(y_score)
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.max(tpr - fpr))


def approval_rate_score(y_true, y_score):
    scores = _positive_scores(y_score)
    return float(np.mean(scores < 0.5))


def default_rate_approved_score(y_true, y_score):
    scores = _positive_scores(y_score)
    approved = scores < 0.5
    if not approved.any():
        return 0.0
    return float(np.mean(np.asarray(y_true)[approved]))


def bad_rate_score(y_true, y_score):
    return float(np.mean(y_true))


def get_cv_scorers():
    probability_response = {"response_method": "predict_proba"}
    return {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": "precision",
        "recall": "recall",
        "sensitivity": "recall",
        "specificity": make_scorer(
            recall_score, pos_label=0, zero_division=0
        ),
        "f1": "f1",
        "average_precision": "average_precision",
        "log_loss": "neg_log_loss",
        "brier_score": "neg_brier_score",
        "ks": make_scorer(ks_score, **probability_response),
        "approval_rate": make_scorer(
            approval_rate_score, **probability_response
        ),
        "default_rate_approved": make_scorer(
            default_rate_approved_score, **probability_response
        ),
        "bad_rate": make_scorer(
            bad_rate_score, **probability_response
        ),
        "capture_rate": "recall",
    }
