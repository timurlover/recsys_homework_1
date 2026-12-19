import numpy as np
from scipy import sparse


def _item_features(history, n_items, use_metadata):
    identity = sparse.eye(n_items, dtype=np.float32, format="csr")
    if not use_metadata:
        return identity

    items = history.drop_duplicates("item").set_index("item").loc[range(n_items)]
    blocks = [identity]

    fields = [
        (["COMMODITY_DESC"], 0.35),
        (["COMMODITY_DESC", "SUB_COMMODITY_DESC"], 0.50),
        (["BRAND"], 0.20),
        (["MANUFACTURER"], 0.25),
    ]
    for columns, weight in fields:
        groups = items.groupby(columns, sort=True, observed=True, dropna=False)
        codes = groups.ngroup().to_numpy(dtype=np.int64)
        values = np.full(n_items, weight, dtype=np.float32)
        block = sparse.csr_matrix(
            (values, (np.arange(n_items), codes)), shape=(n_items, groups.ngroups)
        )
        blocks.append(block)
    return sparse.hstack(blocks, format="csr")


def _item_terms(Z, Z2, V, w):
    Q = Z @ V

    bias = Z @ w + 0.5 * ((Q * Q).sum(axis=1) - Z2 @ (V * V).sum(axis=1))
    return Q, bias


def _gradients(params, Z, Z2, rows, cols, degree, reg):
    U, V, w = params
    Q, bias = _item_terms(Z, Z2, V, w)
    G = U @ Q.T
    G += bias
    G -= G.max(axis=1, keepdims=True)
    np.exp(G, out=G)
    G *= (degree / G.sum(axis=1))[:, None]
    G[rows, cols] -= 1

    G /= np.sqrt(np.maximum(degree, 1))[:, None]

    g = G.sum(axis=0)
    dU = G @ Q + reg * U
    dw = Z.T @ g + reg * w
    dV = Z.T @ (G.T @ U + g[:, None] * Q) - (Z2.T @ g)[:, None] * V + reg * V
    return dU, dV, dw


class FactorizationMachine:
    def __init__(self, factors=32, reg=1.5, epochs=50, lr=0.05, seed=42, use_metadata=True):
        self.factors = factors
        self.reg = reg
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.use_metadata = use_metadata

    def fit(self, X, history):
        n_users, n_items = X.shape
        Z = _item_features(history, n_items, self.use_metadata)
        Z2 = Z.power(2)
        rows, cols = X.nonzero()
        degree = np.bincount(rows, minlength=n_users).astype(np.float32)
        rng = np.random.default_rng(self.seed)
        U = rng.normal(0, 0.03, (n_users, self.factors)).astype(np.float32)
        V = rng.normal(0, 0.03, (Z.shape[1], self.factors)).astype(np.float32)
        w = np.zeros(Z.shape[1], dtype=np.float32)
        params = U, V, w

        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for step in range(1, self.epochs + 1):
            gradients = _gradients(params, Z, Z2, rows, cols, degree, self.reg)
            for j, (p, grad) in enumerate(zip(params, gradients)):
                m[j] = 0.9 * m[j] + 0.1 * grad
                v[j] = 0.999 * v[j] + 0.001 * grad * grad
                mean = m[j] / (1 - 0.9**step)
                variance = v[j] / (1 - 0.999**step)
                p -= self.lr * mean / (np.sqrt(variance) + 1e-8)
        self.U = U
        self.Q, self.bias = _item_terms(Z, Z2, V, w)
        return self

    def score(self, users):
        return self.U[users] @ self.Q.T + self.bias
