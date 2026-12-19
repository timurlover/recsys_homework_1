import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix


class EASE:
    def __init__(self, regularization=100.0):
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization должно быть положительным")
        self.regularization = regularization

    def fit(self, X, history=None):
        self.X = csr_matrix(X, dtype=np.float64)
        n_items = self.X.shape[1]
        gram = (self.X.T @ self.X).toarray(order="F")
        np.fill_diagonal(gram, gram.diagonal() + self.regularization)

        factor = cho_factor(gram, lower=True, overwrite_a=True)
        P = cho_solve(factor, np.eye(n_items, order="F"), overwrite_b=True)
        del gram, factor

        P /= -P.diagonal()
        np.fill_diagonal(P, 0.0)
        self.B = np.ascontiguousarray(P)
        return self

    def score(self, users):
        return self.X[np.atleast_1d(users)] @ self.B
