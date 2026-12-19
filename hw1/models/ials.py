import numpy as np


class ImplicitALS:
    def __init__(self, factors=32, regularization=1.0, alpha=4.0, iterations=8, seed=42):
        if factors < 1 or iterations < 1 or regularization <= 0 or alpha < 0:
            raise ValueError("Некорректные параметры iALS")
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def target_values(self, X, history):
        return np.ones(X.nnz, dtype=np.float64)

    def _update(self, P, fixed):
        gram = fixed.T @ fixed + self.regularization * np.eye(self.factors)
        rhs = (1.0 + self.alpha) * (P @ fixed)
        result = np.zeros_like(rhs)

        lengths = np.diff(P.indptr)

        order = np.argsort(lengths)[::-1][:np.count_nonzero(lengths)]
        vectors = np.vstack([fixed, np.zeros(self.factors)])
        start = 0
        while start < len(order):
            width = int(lengths[order[start]])
            size = min(128, max(1, 8192 // width))
            rows = order[start : start + size]
            start += size
            offsets = np.arange(width)
            valid = offsets < lengths[rows, None]
            positions = P.indptr[rows, None] + np.where(valid, offsets, 0)
            neighbors = vectors[np.where(valid, P.indices[positions], -1)]

            lhs = gram + self.alpha * (neighbors.swapaxes(1, 2) @ neighbors)
            result[rows] = np.linalg.solve(lhs, rhs[rows, :, None])[..., 0]
        return result

    def fit(self, X, history):
        P = X.tocsr(copy=True).astype(np.float64, copy=False)
        P.sum_duplicates()
        P.eliminate_zeros()
        if not np.all(P.data == 1):
            raise ValueError("Ожидается бинарная матрица покупок")
        P.data[:] = self.target_values(P, history)
        PT = P.T.tocsr()
        rng = np.random.default_rng(self.seed)
        self.item_factors = rng.normal(0, 0.01, (P.shape[1], self.factors))
        for _ in range(self.iterations):
            self.user_factors = self._update(P, self.item_factors)
            self.item_factors = self._update(PT, self.user_factors)
        return self

    def score(self, users):
        return self.user_factors[users] @ self.item_factors.T
