"""Checks for the loader, the features, the models and the calibration metrics."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textclass import (  # noqa: E402
    MultinomialNB,
    SoftmaxRegression,
    TfidfVectorizer,
    accuracy,
    brier,
    expected_calibration_error,
    fit_temperature,
    log_loss,
    tokenize,
)
from textclass.data import strip_headers  # noqa: E402
from textclass.models import softmax  # noqa: E402

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


@check
def headers_are_removed_and_the_body_kept():
    text = "From: someone\nSubject: hi\n\nThis is the body."
    assert strip_headers(text) == "This is the body.", strip_headers(text)


@check
def a_document_without_headers_is_untouched():
    assert strip_headers("Just a body.") == "Just a body."


@check
def the_tokenizer_drops_stopwords_and_short_tokens():
    tokens = tokenize("The cat sat on a mat in Cairo")
    assert "the" not in tokens and "on" not in tokens and "a" not in tokens
    assert "cat" in tokens and "cairo" in tokens, tokens


@check
def idf_is_aligned_with_the_vocabulary():
    docs = ["alpha beta beta", "alpha gamma", "delta epsilon zeta"]
    vec = TfidfVectorizer(max_features=10, min_df=1, max_df=1.0, drop_stopwords=False).fit(docs)
    n = len(docs)
    for term, column in vec.vocabulary_.items():
        df = sum(1 for d in docs if term in tokenize(d, drop_stopwords=False))
        expected = np.log((1.0 + n) / (1.0 + df)) + 1.0
        assert abs(vec.idf_[column] - expected) < 1e-12, (term, vec.idf_[column], expected)


@check
def rows_are_l2_normalised():
    docs = ["alpha beta gamma", "beta beta delta"]
    vec = TfidfVectorizer(max_features=10, min_df=1, max_df=1.0, drop_stopwords=False).fit(docs)
    X = vec.transform(docs)
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    assert np.allclose(norms, 1.0), norms


@check
def the_count_matrix_keeps_sublinear_frequencies():
    docs = ["alpha alpha alpha beta"]
    vec = TfidfVectorizer(max_features=10, min_df=1, max_df=1.0, drop_stopwords=False).fit(docs)
    C = vec.transform(docs, tfidf=False)
    dense = C.toarray()[0]
    alpha = dense[vec.vocabulary_["alpha"]]
    beta = dense[vec.vocabulary_["beta"]]
    assert abs(alpha - (1 + np.log(3))) < 1e-12, alpha
    assert abs(beta - 1.0) < 1e-12, beta


@check
def naive_bayes_picks_the_class_with_the_matching_words():
    docs = ["goal match team football", "goal score match", "senate vote election", "senate election vote"]
    y = np.array(["sport", "sport", "politics", "politics"])
    vec = TfidfVectorizer(max_features=50, min_df=1, max_df=1.0, drop_stopwords=False).fit(docs)
    nb = MultinomialNB().fit(vec.transform(docs, tfidf=False), y)
    pred = nb.predict(vec.transform(["football match goal"], tfidf=False))
    assert pred[0] == "sport", pred


@check
def naive_bayes_probabilities_sum_to_one():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.integers(0, 3, size=(40, 12)))
    y = np.array(["a"] * 20 + ["b"] * 20)
    proba = MultinomialNB().fit(X, y).predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)


@check
def logistic_regression_separates_a_simple_problem():
    rng = np.random.default_rng(1)
    X = sp.csr_matrix(np.vstack([rng.normal(1.0, 0.3, size=(40, 5)), rng.normal(-1.0, 0.3, size=(40, 5))]))
    y = np.array(["pos"] * 40 + ["neg"] * 40)
    model = SoftmaxRegression(max_iter=100).fit(X, y)
    assert accuracy(y, model.predict(X)) > 0.95, accuracy(y, model.predict(X))


@check
def metrics_are_zero_for_perfect_predictions():
    classes = np.array(["a", "b"])
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    y = np.array(["a", "b"])
    assert log_loss(y, proba, classes) < 1e-9
    assert brier(y, proba, classes) < 1e-9
    assert expected_calibration_error(y, proba, classes) < 1e-9


@check
def ece_grows_when_confidence_is_wrong():
    classes = np.array(["a", "b"])
    y = np.array(["a"] * 50 + ["b"] * 50)
    confident_and_wrong = np.tile([0.05, 0.95], (100, 1))
    assert expected_calibration_error(y, confident_and_wrong, classes) > 0.4


@check
def temperature_softens_an_overconfident_model():
    rng = np.random.default_rng(2)
    logits = rng.normal(0.0, 6.0, size=(500, 3))
    classes = np.array(["a", "b", "c"])
    y = classes[rng.integers(0, 3, size=500)]  # labels unrelated to the logits
    temperature = fit_temperature(logits, y, classes)
    assert temperature > 1.0, temperature


@check
def temperature_never_changes_the_prediction():
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(50, 4))
    scaled = softmax(logits / 3.0)
    assert np.array_equal(logits.argmax(axis=1), scaled.argmax(axis=1))


def main():
    failures = 0
    for fn in CHECKS:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
