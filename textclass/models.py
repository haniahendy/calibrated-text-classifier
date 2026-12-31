"""Two classifiers: multinomial naive Bayes and softmax regression."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize


def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.classes_ = None
        self.log_prior_ = None
        self.log_likelihood_ = None

    def fit(self, X, y):
        X = sp.csr_matrix(X)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        counts = np.zeros((n_classes, X.shape[1]))
        class_counts = np.zeros(n_classes)
        for index, label in enumerate(self.classes_):
            rows = y == label
            class_counts[index] = rows.sum()
            counts[index] = np.asarray(X[rows].sum(axis=0)).ravel()
        self.log_prior_ = np.log(class_counts / class_counts.sum())
        smoothed = counts + self.alpha
        self.log_likelihood_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict_logits(self, X):
        return sp.csr_matrix(X) @ self.log_likelihood_.T + self.log_prior_[None, :]

    def predict_proba(self, X):
        return softmax(self.predict_logits(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_logits(X), axis=1)]


class SoftmaxRegression:
    """Multinomial logistic regression fitted by L-BFGS on the sparse matrix."""

    def __init__(self, n_classes=None, l2=1e-4, max_iter=150):
        self.n_classes = n_classes
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.classes_ = None
        self.coef_ = None
        self.intercept_ = None

    def _unpack(self, theta, n_features, n_classes):
        W = theta[: n_features * n_classes].reshape(n_features, n_classes)
        b = theta[n_features * n_classes :]
        return W, b

    def fit(self, X, y):
        X = sp.csr_matrix(X)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        Y = np.zeros((X.shape[0], n_classes))
        for index, label in enumerate(self.classes_):
            Y[y == label, index] = 1.0

        def objective(theta):
            W, b = self._unpack(theta, n_features, n_classes)
            logits = X @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            denom = exp.sum(axis=1, keepdims=True)
            proba = exp / denom
            nll = -np.sum(Y * (logits - np.log(denom))) / X.shape[0]
            grad_logits = (proba - Y) / X.shape[0]
            grad_W = np.asarray(X.T @ grad_logits) + self.l2 * W
            grad_b = grad_logits.sum(axis=0)
            nll += 0.5 * self.l2 * np.sum(W * W)
            return nll, np.concatenate([grad_W.ravel(), grad_b])

        theta0 = np.zeros(n_features * n_classes + n_classes)
        result = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter, "maxcor": 10})
        self.coef_, self.intercept_ = self._unpack(result.x, n_features, n_classes)
        self.n_iter_ = int(result.nit)
        return self

    def predict_logits(self, X):
        return sp.csr_matrix(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        return softmax(self.predict_logits(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_logits(X), axis=1)]
