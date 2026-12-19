import numpy as np
from scipy.sparse import csr_matrix


class ItemKNN:
    def __init__(self, neighbors=100, shrinkage=10.0):
        if not isinstance(neighbors, (int, np.integer)) or neighbors < 1:
            raise ValueError("neighbors должно быть положительным целым числом")
        if not np.isfinite(shrinkage) or shrinkage < 0:
            raise ValueError("shrinkage должно быть неотрицательным")
        self.neighbors = neighbors
        self.shrinkage = shrinkage

    def fit(self, X, history=None):
        self.X = csr_matrix(X, dtype=np.float64)

        degree = np.asarray(self.X.sum(axis=1)).ravel()
        weights = 1.0 / np.sqrt(np.maximum(degree, 1.0))
        Z = self.X.multiply(np.sqrt(weights)[:, None]).tocsr()
        W = (Z.T @ Z).tocsr()
        norms = np.sqrt(W.diagonal())
        W.setdiag(0.0)
        W.eliminate_zeros()
        W.sort_indices()

        for i in range(W.shape[0]):
            start, stop = W.indptr[i:i + 2]
            cols = W.indices[start:stop]
            sims = W.data[start:stop]

            sims /= norms[i] * norms[cols] + self.shrinkage
            if sims.size > self.neighbors:
                order = np.argsort(-sims, kind="stable")
                sims[order[self.neighbors:]] = 0.0

        W.eliminate_zeros()
        self.W = W
        return self

    def score(self, users):
        return (self.X[np.atleast_1d(users)] @ self.W).toarray()
