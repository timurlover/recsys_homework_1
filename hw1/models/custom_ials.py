import numpy as np
import pandas as pd

from .ials import ImplicitALS


class CustomImplicitALS(ImplicitALS):
    def __init__(
        self, factors=32, regularization=1.0, alpha=4.0, iterations=8, seed=42,
        half_life=60.0, repeat_boost=0.5,
    ):
        super().__init__(factors, regularization, alpha, iterations, seed)
        if half_life <= 0 or repeat_boost < 0:
            raise ValueError("Период полураспада должен быть положительным, бонус — неотрицательным")
        self.half_life = half_life
        self.repeat_boost = repeat_boost

    def target_values(self, X, history):
        pairs = history.groupby(["user", "item"], sort=False).agg(
            last=("event_time", "max"), orders=("BASKET_ID", "nunique")
        )
        age = (history["event_time"].max() - pairs["last"]) / pd.Timedelta(days=1)
        recency = 0.5 + 0.5 * np.exp2(-age / self.half_life)
        repeat = 1.0 + self.repeat_boost * (1.0 - 1.0 / pairs["orders"])
        index = pd.MultiIndex.from_arrays(X.nonzero(), names=["user", "item"])
        target = (recency * repeat).reindex(index).to_numpy(dtype=np.float64)
        if len(pairs) != X.nnz or not np.isfinite(target).all():
            raise ValueError("Пары в истории и ненулевые элементы X должны совпадать")
        return target
