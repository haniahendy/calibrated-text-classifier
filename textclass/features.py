"""Tokenise and build a TF-IDF matrix, in scipy sparse form."""
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp

TOKEN = re.compile(r"[a-z]{2,}")

#: a short English stopword list: the words that carry no topic signal but
#: appear in almost every document
STOPWORDS = frozenset(
    """a about above after again against all am an and any are aren't as at be because been before being below
    between both but by can cannot could did do does doing down during each few for from further had has have having
    he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
    now of off on once only or other ought our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under until up very was we were what
    when where which while who whom why will with would you your yours yourself yourselves""".split()
)


def tokenize(text, drop_stopwords=True):
    """Lowercase word tokens of two or more letters, optionally without stopwords."""
    tokens = TOKEN.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


class TfidfVectorizer:
    """Sublinear term frequency, smoothed inverse document frequency, L2 rows."""

    def __init__(self, max_features=30000, min_df=3, max_df=0.5, drop_stopwords=True):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.drop_stopwords = drop_stopwords
        self.vocabulary_ = {}
        self.idf_ = None

    def fit(self, documents):
        df = Counter()
        for doc in documents:
            df.update(set(tokenize(doc, self.drop_stopwords)))
        n = len(documents)
        keep = [(term, count) for term, count in df.items() if self.min_df <= count <= self.max_df * n]
        keep.sort(key=lambda kv: (-kv[1], kv[0]))
        keep = keep[: self.max_features]
        # vocabulary and idf must be in the same order: the idf is looked up by
        # column index, so a different ordering silently scrambles the weights
        ordered = sorted(keep)
        self.vocabulary_ = {term: i for i, (term, _) in enumerate(ordered)}
        counts = np.array([count for _, count in ordered], dtype=float)
        self.idf_ = np.log((1.0 + n) / (1.0 + counts)) + 1.0
        return self

    def transform(self, documents, tfidf=True):
        """Sparse matrix; with tfidf=False only the sublinear term frequencies."""
        rows, cols, vals = [], [], []
        for r, doc in enumerate(documents):
            counts = Counter(tokenize(doc, self.drop_stopwords))
            for term, count in counts.items():
                c = self.vocabulary_.get(term)
                if c is None:
                    continue
                rows.append(r)
                cols.append(c)
                vals.append(1.0 + np.log(count))
        matrix = sp.csr_matrix(
            (vals, (rows, cols)), shape=(len(documents), len(self.vocabulary_)), dtype=np.float64
        )
        if not tfidf:
            return matrix
        matrix = matrix.multiply(self.idf_[None, :]).tocsr()
        norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1.0
        return sp.diags(1.0 / norms) @ matrix

    def fit_transform(self, documents):
        return self.fit(documents).transform(documents)
