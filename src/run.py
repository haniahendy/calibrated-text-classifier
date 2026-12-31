"""Train two classifiers, then ask whether their probabilities mean anything.

Training uses 80% of the by-date training split; the other 20% is the
validation set the temperature is fitted on. The test split is untouched until
the final table.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textclass import (  # noqa: E402
    MultinomialNB,
    SoftmaxRegression,
    TfidfVectorizer,
    accuracy,
    brier,
    expected_calibration_error,
    fit_temperature,
    load_20newsgroups,
    log_loss,
)
from textclass.models import softmax  # noqa: E402

SEED = 2026
VAL_FRACTION = 0.2
BINS = 15


def split_indices(n, fraction, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    cut = int(round(n * (1.0 - fraction)))
    return order[:cut], order[cut:]


def evaluate(name, proba, y, classes, logits=None, temperature=None):
    if temperature is not None:
        proba = softmax(logits / temperature)
    return {
        "model": name,
        "accuracy": round(accuracy(y, np.asarray(classes)[proba.argmax(axis=1)]), 4),
        "log_loss": round(log_loss(y, proba, classes), 4),
        "brier": round(brier(y, proba, classes), 4),
        "ece": round(expected_calibration_error(y, proba, classes, bins=BINS), 4),
        "mean_confidence": round(float(proba.max(axis=1).mean()), 4),
    }


def main(data_dir="data", out_dir="results"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs, labels = load_20newsgroups(Path(data_dir) / "20news-bydate.tar.gz", "train")
    test_docs, test_labels = load_20newsgroups(Path(data_dir) / "20news-bydate.tar.gz", "test")
    labels = np.array(labels)
    test_labels = np.array(test_labels)
    fit_idx, val_idx = split_indices(len(docs), VAL_FRACTION, SEED)
    print(f"train {len(fit_idx):,} / validation {len(val_idx):,} / test {len(test_docs):,} documents")

    started = time.perf_counter()
    vectorizer = TfidfVectorizer(max_features=30000, min_df=3, max_df=0.5).fit([docs[i] for i in fit_idx])
    X_fit = vectorizer.transform([docs[i] for i in fit_idx])
    X_val = vectorizer.transform([docs[i] for i in val_idx])
    X_test = vectorizer.transform(test_docs)
    C_fit = vectorizer.transform([docs[i] for i in fit_idx], tfidf=False)
    C_val = vectorizer.transform([docs[i] for i in val_idx], tfidf=False)
    C_test = vectorizer.transform(test_docs, tfidf=False)
    features_seconds = time.perf_counter() - started
    print(f"vocabulary {len(vectorizer.vocabulary_):,} terms, built in {features_seconds:.1f} s")

    rows = []
    summary = []

    for name, model, train_matrix, val_matrix, test_matrix in (
        ("naive bayes", MultinomialNB(alpha=1.0), C_fit, C_val, C_test),
        ("logistic regression", SoftmaxRegression(max_iter=300, l2=1e-4), X_fit, X_val, X_test),
    ):
        started = time.perf_counter()
        model.fit(train_matrix, labels[fit_idx])
        fit_seconds = time.perf_counter() - started
        logits_val = model.predict_logits(val_matrix)
        logits_test = model.predict_logits(test_matrix)
        temperature = fit_temperature(logits_val, labels[val_idx], model.classes_)
        raw = evaluate(name, softmax(logits_test), test_labels, model.classes_)
        scaled = evaluate(name, None, test_labels, model.classes_, logits=logits_test, temperature=temperature)
        for row, variant in ((raw, "raw"), (scaled, "temperature-scaled")):
            row["variant"] = variant
            row["temperature"] = round(temperature, 3) if variant != "raw" else 1.0
            row["fit_seconds"] = round(fit_seconds, 1)
            rows.append(row)
        print(f"\n{name} (fit {fit_seconds:.1f} s, T={temperature:.3f})")
        for row in (raw, scaled):
            print(f"  {row['variant']:20s} accuracy {row['accuracy']:.4f}  log loss {row['log_loss']:.4f}  "
                  f"Brier {row['brier']:.4f}  ECE {row['ece']:.4f}  mean confidence {row['mean_confidence']:.4f}")
        summary.append((name, raw, scaled))

    with (out / "calibration.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out / 'calibration.csv'}")
    return rows


if __name__ == "__main__":
    main(*sys.argv[1:])
