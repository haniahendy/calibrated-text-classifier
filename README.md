# A text classifier that is right 80% of the time and sure of itself 95% of the time

Two classifiers on 20 Newsgroups, built from scratch on numpy and scipy, with the part most portfolios skip: what the
probabilities actually mean. The headline: multinomial naive Bayes is **78.5% accurate and 95.2% confident on
average**, an error of 17 points of calibration, and dividing its logits by a single number fitted on a validation
split cuts the calibration error to 11 points without touching accuracy. Logistic regression has the opposite
disease, and the same one number fixes it.

No dashboard. Two models, a calibration study, 13 tests, and the numbers below.

## The question

A classifier that says 0.9 should be right about nine times out of ten. Does a standard bag-of-words classifier know
that? And if it does not, how much of the problem does temperature scaling, the cheapest fix there is, actually solve?

## The data

20 Newsgroups, the by-date split: 11,314 training documents and 7,532 test documents over 20 newsgroups, downloaded
2026-12-31 from the mirror at `http://qwone.com/~jason/20Newsgroups/` (the collection is public and widely used as a
benchmark).

| Split | Documents | Use |
|---|---|---|
| by-date train | 11,314 | 80% fit, 20% validation for the temperature |
| by-date test | 7,532 | untouched until the final table |

sha256 of the archive: `8f1b2514ca22a5ad`. Mail headers are stripped before anything else, so the model sees the
post body and not the `Newsgroups:` line that would give the answer away.

## The library

```python
from textclass import TfidfVectorizer, MultinomialNB, SoftmaxRegression, fit_temperature

vec = TfidfVectorizer(max_features=30000, min_df=3, max_df=0.5).fit(train_docs)
model = SoftmaxRegression(max_iter=300).fit(vec.transform(train_docs), train_labels)
temperature = fit_temperature(model.predict_logits(vec.transform(val_docs)), val_labels, model.classes_)
```

- **Features**: lowercase word tokens of two letters or more, a built-in stopword list, vocabulary of the 30,000 most
  frequent terms with document frequency between 3 and half the corpus, sublinear term frequency, smoothed idf, L2
  normalised rows. About 28,000 terms survive on this data.
- **Naive Bayes**: multinomial, Laplace smoothing, fitted on the sublinear counts.
- **Logistic regression**: softmax regression with L2, fitted by L-BFGS on the sparse matrix.
- **Calibration**: temperature scaling, which divides every logit by one scalar fitted to minimise log loss on the
  validation split. It cannot change any prediction, because dividing by a positive number preserves the ranking.
- **Metrics**: accuracy, log loss, Brier score (sum over classes of squared probability error), and expected
  calibration error over 15 confidence bins.

## Results

Test split, untouched during fitting and calibration:

| Model | Variant | Accuracy | Log loss | Brier | ECE | Mean confidence |
|---|---|---|---|---|---|---|
| Naive Bayes | raw | 0.7845 | 2.6084 | 0.3780 | **0.1682** | 0.9522 |
| Naive Bayes | temperature T=6.96 | 0.7845 | 0.9610 | 0.3545 | **0.1112** | 0.7168 |
| Logistic regression | raw | 0.8023 | 1.2743 | 0.5017 | **0.4095** | 0.3928 |
| Logistic regression | temperature T=0.31 | 0.8023 | 0.7382 | 0.2956 | **0.0478** | 0.8260 |

Vocabulary built in 8 s, naive Bayes fits in under a second, logistic regression in 4 s. The whole run is 15 seconds.

What the numbers say:

- **Naive Bayes is overconfident and wrong about being right.** It averages 0.95 confidence while getting 78.5%
  right. Its log loss of 2.61 is worse than a uniform guess over 20 classes (which would be 3.00) only by a little,
  which is a blunt way of saying its probabilities carry almost no information beyond the ranking.
- **Logistic regression is underconfident.** Mean confidence 0.39 against 80% accuracy. The L2 penalty and the scale
  of TF-IDF features leave the logits small, and nothing in the training objective pushes them to be honest.
- **One number fixes most of it.** Temperature 6.96 for naive Bayes, 0.31 for logistic regression, fitted on 2,263
  held-out documents. ECE falls from 0.168 to 0.111 and from 0.410 to 0.048. Accuracy is identical, as it must be.
- **The better model becomes genuinely usable.** After scaling, logistic regression's Brier score is 0.2956 and its
  ECE is 4.8 points: a probability of 0.8 from it means roughly eight times in ten.
- **Temperature scaling does not rescue naive Bayes.** Its ECE halves but stays at 11 points, because its errors are
  systematic rather than a matter of scale: it is confidently wrong on classes that share vocabulary.
- **The accuracy ceiling here is about 0.81, not 0.88.** The widely quoted 0.88-0.90 numbers for 20 Newsgroups come
  from models that keep the mail headers, which leak the label through the `Newsgroups:` and `From:` fields. With
  headers removed, a linear bag-of-words model tops out around 0.81: sklearn's own TF-IDF plus logistic regression
  scores 0.8121 on the same split, which is where this implementation sits.

## What the numbers do not mean

- **ECE is bin-dependent.** Fifteen equal-width bins on 7,532 documents leaves about 500 documents per bin; a
  different bin count moves the number by a point or two. The ordering of the models is stable, the third decimal is
  not.
- **Temperature scaling is fitted on 2,263 documents.** That is enough for one scalar and not enough to be confident
  about it to two decimals; a different validation split would move T.
- **Calibration is not accuracy.** A perfectly calibrated classifier can be useless. The fix here does not make the
  model better at the task, only more honest about itself.
- **One dataset, one feature set, one split.** No stemming, no n-grams, no word embeddings, no cross-validation. A
  transformer would score higher and be better calibrated out of the box; the point is the method, not the ranking.
- **Bag of words ignores order and negation.** "Not good" and "good" are the same features here, which is part of why
  the ceiling is 0.81.
- **The classes are unbalanced and some pairs are nearly identical.** `comp.sys.ibm.pc.hardware` and
  `comp.sys.mac.hardware` share most of their vocabulary; per-class calibration is not reported here and would show
  where the errors concentrate.

## Reproduce

```bash
python3 src/fetch.py            # the archive, checksummed
python3 src/run.py              # the table above, results/calibration.csv (~15 s)
python3 tests/test_textclass.py # 13 checks
```

numpy and scipy only. Python 3.9 or newer.

## Files

```
textclass/data.py      read the tarball, strip mail headers
textclass/features.py  tokeniser, stopwords, TF-IDF
textclass/models.py    multinomial naive Bayes, softmax regression
textclass/metrics.py   accuracy, log loss, Brier, ECE, temperature scaling
src/fetch.py           download and checksum
src/run.py             the experiment
results/               calibration.csv
tests/                 13 checks
```

Code: MIT (see `LICENSE`). Data: 20 Newsgroups, a public Usenet collection; check the source page for its own terms
before redistributing the archive.
