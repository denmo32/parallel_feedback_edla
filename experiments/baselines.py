"""
実験・ベンチマーク用 ベースライン (OptimizedBP / LinearClassifier)
"""
from __future__ import annotations

import numpy as np


class OptimizedBP:
    """Adam + BCE 勾配 + 隠れ Tanh/ReLU + 出力 Sigmoid ベースライン (NaN 教師マスク / L2 / Cosine 減衰対応)"""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_hidden: int,
        act: str = "tanh",
        lr: float = 0.01,
        weight_decay: float = 0.0,
        lr_min: float | None = None,
        seed: int = 1,
    ) -> None:
        self.n_in, self.n_out, self.n_hidden = n_in, n_out, n_hidden
        self.act, self.lr = act, float(lr)
        self.weight_decay = float(weight_decay)
        self.lr_min = None if lr_min is None else float(lr_min)
        rng = np.random.default_rng(seed)
        s1 = np.sqrt((2.0 if act == "relu" else 1.0) / n_in)
        self.W1 = rng.normal(0.0, s1, size=(n_hidden, n_in))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / n_hidden), size=(n_out, n_hidden))
        self.b2 = np.zeros(n_out)
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._t = 0
        self.converged_epoch_: int | None = None

    def _params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def count_params(self) -> int:
        return int(sum(v.size for v in self._params().values()))

    @staticmethod
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(np.clip(-x, -60.0, 60.0)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        z1 = X @ self.W1.T + self.b1
        h = np.maximum(0.0, z1) if self.act == "relu" else np.tanh(z1)
        return self._sig(h @ self.W2.T + self.b2)

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        epochs: int = 300,
        batch_size: int = 1,
        shuffle: bool = True,
        tol: float = 0.0,
        seed: int = 1,
    ) -> None:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 30]))
        n, bs = len(X), max(1, batch_size)
        b1, b2, eps = 0.9, 0.999, 1e-8
        valid_all = ~np.isnan(T)
        has_valid_all = bool(np.any(valid_all))
        self.converged_epoch_ = None

        for ep in range(1, epochs + 1):
            if self.lr_min is not None:
                frac = float(ep - 1) / float(max(1, epochs - 1))
                cur_lr = self.lr_min + 0.5 * (self.lr - self.lr_min) * (1.0 + float(np.cos(np.pi * frac)))
            else:
                cur_lr = self.lr

            order = rng.permutation(n) if shuffle else np.arange(n)
            for st in range(0, n, bs):
                idx = order[st : st + bs]
                xb, tb = X[idx], T[idx]
                B = len(xb)
                z1 = xb @ self.W1.T + self.b1
                if self.act == "relu":
                    h = np.maximum(0.0, z1)
                    dh = (z1 > 0.0).astype(float)
                else:
                    h = np.tanh(z1)
                    dh = 1.0 - h * h
                y = self._sig(h @ self.W2.T + self.b2)
                valid_b = ~np.isnan(tb)
                d2 = np.where(valid_b, tb - y, 0.0) / float(B)
                d1 = (d2 @ self.W2) * dh
                grads = {
                    "W2": d2.T @ h - self.weight_decay * self.W2,
                    "b2": np.sum(d2, axis=0),
                    "W1": d1.T @ xb - self.weight_decay * self.W1,
                    "b1": np.sum(d1, axis=0),
                }
                self._t += 1
                lr_t = cur_lr * np.sqrt(1.0 - b2 ** self._t) / (1.0 - b1 ** self._t)
                for k, p in self._params().items():
                    g = grads[k]
                    self._m[k] = b1 * self._m[k] + (1.0 - b1) * g
                    self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g * g)
                    p += lr_t * self._m[k] / (np.sqrt(self._v[k]) + eps)

            if tol > 0.0 and has_valid_all:
                p_all = self.predict(X)
                l1 = float(np.sum(np.abs(T[valid_all] - p_all[valid_all]))) / float(n)
                if bool(np.all((p_all[valid_all] >= 0.5) == (T[valid_all] >= 0.5))) and l1 < tol:
                    self.converged_epoch_ = ep
                    break


class LinearClassifier:
    """隠れ層なしの独立ロジスティック回帰ベースライン (Adam + BCE 勾配, NaN 教師マスク対応)"""

    def __init__(self, n_in: int, n_out: int, lr: float = 0.01, seed: int = 1) -> None:
        self.n_in, self.n_out, self.lr = n_in, n_out, float(lr)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(1.0 / n_in), size=(n_out, n_in))
        self.b = np.zeros(n_out)
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._t = 0
        self.converged_epoch_: int | None = None

    def _params(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b}

    def count_params(self) -> int:
        return int(sum(v.size for v in self._params().values()))

    @staticmethod
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(np.clip(-x, -60.0, 60.0)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._sig(X @ self.W.T + self.b)

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        epochs: int = 300,
        batch_size: int = 1,
        shuffle: bool = True,
        tol: float = 0.0,
        seed: int = 1,
    ) -> None:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 30]))
        n, bs = len(X), max(1, batch_size)
        b1, b2, eps = 0.9, 0.999, 1e-8
        valid_all = ~np.isnan(T)
        has_valid_all = bool(np.any(valid_all))
        self.converged_epoch_ = None

        for ep in range(1, epochs + 1):
            order = rng.permutation(n) if shuffle else np.arange(n)
            for st in range(0, n, bs):
                idx = order[st : st + bs]
                xb, tb = X[idx], T[idx]
                B = len(xb)
                y = self._sig(xb @ self.W.T + self.b)
                valid_b = ~np.isnan(tb)
                d = np.where(valid_b, tb - y, 0.0) / float(B)
                grads = {"W": d.T @ xb, "b": np.sum(d, axis=0)}
                self._t += 1
                lr_t = self.lr * np.sqrt(1.0 - b2 ** self._t) / (1.0 - b1 ** self._t)
                for k, p in self._params().items():
                    g = grads[k]
                    self._m[k] = b1 * self._m[k] + (1.0 - b1) * g
                    self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g * g)
                    p += lr_t * self._m[k] / (np.sqrt(self._v[k]) + eps)

            if tol > 0.0 and has_valid_all:
                p_all = self.predict(X)
                l1 = float(np.sum(np.abs(T[valid_all] - p_all[valid_all]))) / float(n)
                if bool(np.all((p_all[valid_all] >= 0.5) == (T[valid_all] >= 0.5))) and l1 < tol:
                    self.converged_epoch_ = ep
                    break