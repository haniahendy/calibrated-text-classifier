"""Text classification with an honest look at the probabilities."""
from .data import load_20newsgroups
from .features import tokenize, TfidfVectorizer
from .models import MultinomialNB, SoftmaxRegression
from .metrics import accuracy, log_loss, brier, expected_calibration_error, fit_temperature

__all__ = [
    "load_20newsgroups",
    "tokenize",
    "TfidfVectorizer",
    "MultinomialNB",
    "SoftmaxRegression",
    "accuracy",
    "log_loss",
    "brier",
    "expected_calibration_error",
    "fit_temperature",
]
