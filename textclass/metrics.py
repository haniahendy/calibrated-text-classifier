"""Accuracy, log loss, Brier score, calibration error, and temperature scaling."""
import numpy as np
from scipy.optimize import minimize_scalar


def _one_hot(y, classes):
    Y = np.zeros((len(y), len(classes)))
    for index, label in enumerate(classes):
        Y[np.asarray(y) == label, index] = 1.0
    return Y


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def log_loss(y_true, proba, classes):
    Y = _one_hot(y_true, classes)
    proba = np.clip(proba, 1e-15, 1.0)
    return float(-np.mean(np.log((proba * Y).sum(axis=1))))


def brier(y_true, proba, classes):
    Y = _one_hot(y_true, classes)
    return float(np.mean(np.sum((proba - Y) ** 2, axis=1)))


def expected_calibration_error(y_true, proba, classes, bins=15):
    """Top-1 confidence against top-1 accuracy, weighted by bin size."""
    confidence = proba.max(axis=1)
    predicted = np.asarray(classes)[np.argmax(proba, axis=1)]
    correct = (predicted == np.asarray(y_true)).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def fit_temperature(logits, y_true, classes):
    """Find the T that minimises log loss on held-out logits.

    T > 1 softens an overconfident model, T < 1 sharpens an underconfident one,
    and accuracy cannot change because dividing all logits by T is monotone.
    """
    Y = _one_hot(y_true, classes)
    logits = np.asarray(logits, dtype=float)

    def nll(log_t):
        T = np.exp(log_t)
        scaled = logits / T
        scaled -= scaled.max(axis=1, keepdims=True)
        log_proba = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-np.mean((log_proba * Y).sum(axis=1)))

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(50.0)), method="bounded")
    return float(np.exp(result.x))
