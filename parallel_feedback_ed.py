"""
Parallel Feedback EDLA (PF-EDLA):
Parallelized EDLA with Jordan-Type Output Feedback (No Direct Self-Recurrence)

先行研究との構造上の対応:
  - 並列チャンネル骨格: Fujita (2026) の parallelized EDLA (出力別独立ネットワーク) に相当
    (feedback=False は独立並列ベースライン)。
  - 出力帰還配線: Jordan (1986) の出力フィードバック配線 (in = [1, X, y_fb]) と同型。
    系列生成ではなく固定入力下の静的固定点緩和 (+ クランプ補完) に用い、
    直接自己帰還 (y_c -> h_j -> y_c) をマスク遮断する。BPTT 不使用で最終状態のみで 1 回局所更新する。

構造特性:
  - 全層標準ロジスティック活性化 σ(u)・定数バイアス 1.0・重み転置なし・BCE 勾配整合則 (lr/4)
  - Layer 1 (DaleHiddenLayer):
      * 外部入力 [1, X] (概ね [0, 1] 推奨): 相補ペア (W_x+ >= 0, W_x- <= 0) による完全局所 LTP (+ mp_alpha)
      * 出力フィードバック y_fb: 単一非負結合 (W_fb >= 0, 零点初期化) + 直接自己帰還遮断マスク
        + 符号射影 LTP/LTD: Π_s(v) = s * max(0, s * v)
  - Layer 2 (DaleOutputLayer):
      * 定数 1.0 を受ける E/I バイアス細胞対 (投射極性 +1 / -1) および隠れ結合 (h_types 厳守) を
        符号射影 LTP/LTD で更新
  - 局所 Kaczmarz (NLMS 型) 正規化により、単一の無次元歩幅 lr (既定 16.0) で異種課題を統一学習する。
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _sigmoid(u: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-u, -60.0, 60.0)))


def _make_rngs(seed: int | None) -> tuple[np.random.Generator, np.random.Generator]:
    if seed is None:
        return np.random.default_rng(), np.random.default_rng()
    s_order, s_y = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(s_order), np.random.default_rng(s_y)


@dataclass
class ParallelFeedbackEDConfig:
    """ParallelFeedbackED のハイパーパラメータ設定。"""

    lr: float = 16.0        # Kaczmarz (NLMS 型) 正規化下の無次元学習歩幅 (出力層単体の局所安定上限 < 32)
    init_gain: float = 5.0  # 隠れ層初期ロジット標準偏差 σ_u1 ≈ 3.0 を決める無次元ゲイン
    n_steps: int = 3        # 出力フィードバック反復緩和ステップ数 T
    mp_alpha: float = 0.0   # Layer 1 外部入力相補ペア蓄積量 M=(W+ + |W-|) による局所メタ可塑性係数
    seed: int | None = 1

    def __post_init__(self) -> None:
        if self.lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {self.lr}.")
        if self.init_gain <= 0.0:
            raise ValueError(f"init_gain must be > 0, got {self.init_gain}.")
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {self.n_steps}.")
        if self.mp_alpha < 0.0:
            raise ValueError(f"mp_alpha must be >= 0, got {self.mp_alpha}.")


class DaleHiddenLayer:
    """
    Layer 1 用厳密 Dale 則隠れ層:
      - 外部入力 [1, X]: 相補ペア (+1 / -1) による完全局所 LTP (+ mp_alpha)
      - 出力フィードバック y_fb: 単一非負結合 (W_fb >= 0, 零点初期化) + 直接自己帰還遮断 + 符号射影 LTP/LTD
      - Kaczmarz 正規化分母: max(1.0, 1 + ||X||^2 + ||y_fb_active||^2)
    """

    def __init__(
        self,
        n_ch: int,
        n_post: int,
        n_inputs: int,
        has_fb: bool,
        post_types: np.ndarray,
        init_gain: float,
        lr: float,
        mp_alpha: float,
        rng: np.random.Generator,
    ) -> None:
        self.n_ch = n_ch
        self.n_post = n_post
        self.n_inputs = n_inputs
        self.has_fb = has_fb
        self.d_x = 1 + n_inputs  # [bias, features...]
        self.lr = float(lr)
        self.mp_alpha = float(mp_alpha)

        self.post_types = np.asarray(post_types, dtype=float)
        self._is_post_exc = (self.post_types > 0.0)[None, None, :]
        self.pre_types_x = np.tile([1.0, -1.0], self.d_x)

        # W_fb は零点初期化 (実行可能集合の境界出発) のため、初期スケールは外部扇入のみで算出する
        s_feat = 2.0 / np.sqrt(1.0 + max(1, n_inputs))
        scale_x = np.full((n_post, 2 * self.d_x), float(init_gain) * s_feat)
        scale_x[:, :2] = float(init_gain)

        self.W_x = rng.random((n_ch, n_post, 2 * self.d_x)) * scale_x[None, :, :] * self.pre_types_x[None, None, :]
        self._M0_x = self.W_x[:, :, 0::2] - self.W_x[:, :, 1::2]

        if has_fb:
            self._fb_mask_2d = np.ones((n_ch, n_ch), dtype=float) - np.eye(n_ch, dtype=float)
            self._fb_mask = self._fb_mask_2d[:, None, :]
            self.W_fb = np.zeros((n_ch, n_post, n_ch), dtype=float)
        else:
            self._fb_mask_2d = np.zeros((n_ch, 0), dtype=float)
            self._fb_mask = np.zeros((n_ch, 1, 0), dtype=float)
            self.W_fb = np.zeros((n_ch, n_post, 0), dtype=float)

    def forward(self, in_1: np.ndarray) -> np.ndarray:
        """in_1: (B, 1 + n_inputs [+ n_ch]) -> post: (B, n_ch, n_post)"""
        B = in_1.shape[0]
        x_part = in_1[:, : self.d_x]
        x_p = np.repeat(x_part, 2, axis=1)
        if B == 1:
            u = (self.W_x @ x_p[0])[None, :, :]
        else:
            u = (x_p @ self.W_x.reshape(self.n_ch * self.n_post, 2 * self.d_x).T).reshape(B, self.n_ch, self.n_post)
        if self.has_fb:
            y_part = in_1[:, self.d_x :]
            w_fb_2d = self.W_fb.reshape(self.n_ch * self.n_post, self.n_ch)
            u = u + (y_part @ w_fb_2d.T).reshape(B, self.n_ch, self.n_post)
        return _sigmoid(u)

    def update(self, in_1: np.ndarray, post: np.ndarray, dp: np.ndarray, dm: np.ndarray) -> None:
        if self.lr <= 0.0:
            return
        B = in_1.shape[0]
        x_part = in_1[:, : self.d_x]
        y_part = in_1[:, self.d_x :] if self.has_fb else None

        norm_x = np.sum(x_part * x_part, axis=1)[:, None]
        if y_part is not None:
            norm_fb = (y_part * y_part) @ self._fb_mask_2d.T
            norm_all = np.maximum(1.0, norm_x + norm_fb)[:, :, None]
        else:
            norm_all = np.maximum(1.0, norm_x)[:, :, None]

        deriv_n = (post * (1.0 - post)) / norm_all
        dp1 = deriv_n * dp[:, :, None]
        dm1 = deriv_n * dm[:, :, None]
        g_exc = np.where(self._is_post_exc, dp1, dm1)
        g_inh = np.where(self._is_post_exc, dm1, dp1)

        sc = self.lr / float(B)
        if B == 1:
            dw_p = sc * (g_exc[0][:, :, None] * x_part[0][None, None, :])
            dw_n = -sc * (g_inh[0][:, :, None] * x_part[0][None, None, :])
        else:
            ch = self.n_ch * self.n_post
            dw_p = sc * (g_exc.reshape(B, ch).T @ x_part).reshape(self.n_ch, self.n_post, self.d_x)
            dw_n = -sc * (g_inh.reshape(B, ch).T @ x_part).reshape(self.n_ch, self.n_post, self.d_x)

        if self.mp_alpha > 0.0:
            dm_acc = np.maximum(0.0, (self.W_x[:, :, 0::2] - self.W_x[:, :, 1::2]) - self._M0_x)
            gate = 1.0 / (1.0 + self.mp_alpha * dm_acc)
            dw_p *= gate
            dw_n *= gate

        self.W_x[:, :, 0::2] += dw_p
        self.W_x[:, :, 1::2] += dw_n

        if y_part is not None:
            e_n = deriv_n * (dp - dm)[:, :, None]
            eff = np.where(self._is_post_exc, e_n, -e_n)
            if B == 1:
                dv_fb = sc * (eff[0][:, :, None] * y_part[0][None, None, :]) * self._fb_mask
            else:
                ch = self.n_ch * self.n_post
                dv_fb = sc * (eff.reshape(B, ch).T @ y_part).reshape(self.n_ch, self.n_post, self.n_ch) * self._fb_mask
            self.W_fb = np.maximum(0.0, self.W_fb + dv_fb) * self._fb_mask


class DaleOutputLayer:
    """
    出力層用 Dale 則層 (Layer 2 用):
      - バイアス列 [Bias+, Bias-]: 定数入力 1.0 を受ける E/I バイアス細胞対 (投射極性 +1 / -1) + 符号射影 LTP/LTD
      - 隠れ結合列: 前シナプス極性 h_types 厳守 + 符号射影 LTP/LTD (符号乗算を省く max/min 等価実装)
      - BCE 勾配整合則 (出力微分約分により歩幅 lr/4) + Kaczmarz 正規化分母 2.0 + ||h||^2
    """

    def __init__(
        self,
        n_ch: int,
        n_hidden: int,
        h_types: np.ndarray,
        lr: float,
        rng: np.random.Generator,
    ) -> None:
        self.n_ch = n_ch
        self.n_hidden = n_hidden
        self.lr = float(lr)

        h_t = np.asarray(h_types, dtype=float)
        self._h_pos = h_t > 0.0
        self.pre_types = np.concatenate([[1.0, -1.0], h_t])

        s_h = 2.0 / np.sqrt(1.0 + max(1, n_hidden))
        self.W = np.empty((n_ch, 2 + n_hidden), dtype=float)
        self.W[:, :2] = rng.random((n_ch, 2)) * np.array([1.0, -1.0])
        self.W[:, 2:] = s_h * rng.random((n_ch, n_hidden)) * h_t[None, :]

    def forward(self, h: np.ndarray) -> np.ndarray:
        """h: (B, n_ch, n_hidden) -> y: (B, n_ch)"""
        u = (self.W[:, 0] + self.W[:, 1])[None, :] + np.sum(self.W[None, :, 2:] * h, axis=2)
        return _sigmoid(u)

    def update(self, h: np.ndarray, err: np.ndarray) -> None:
        if self.lr <= 0.0:
            return
        B = h.shape[0]
        norm_h = 2.0 + np.sum(h * h, axis=2)
        err_n = err / norm_h
        sc = (self.lr / 4.0) / float(B)

        db = sc * np.sum(err_n, axis=0)
        self.W[:, 0] = np.maximum(0.0, self.W[:, 0] + db)
        self.W[:, 1] = np.minimum(0.0, self.W[:, 1] + db)

        dv = sc * np.sum(err_n[:, :, None] * h, axis=0)
        w_new = self.W[:, 2:] + dv
        self.W[:, 2:] = np.where(self._h_pos[None, :], np.maximum(0.0, w_new), np.minimum(0.0, w_new))


class ParallelFeedbackED:
    """
    出力別並列チャンネルと直接自己帰還なし Jordan 型出力フィードバックを備えた誤差拡散ネットワーク (PF-EDLA)。
    入力 X・clamp_vals・init_y は非負 (>= 0.0; シグモイド飽和回避のため X は概ね [0, 1] 推奨)。
    教師値 T の非 NaN 要素は [0, 1] を前提とする。
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        hidden_per_output: int = 24,
        feedback: bool = True,
        cfg: ParallelFeedbackEDConfig | None = None,
    ) -> None:
        if n_inputs < 1 or n_outputs < 1 or hidden_per_output < 1:
            raise ValueError("n_inputs, n_outputs, and hidden_per_output must be >= 1.")
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.hidden_per_output = hidden_per_output
        self.total_hidden = n_outputs * hidden_per_output
        self.feedback = feedback
        self._has_fb = feedback and n_outputs > 1
        self.cfg = cfg or ParallelFeedbackEDConfig()
        self._rng = np.random.default_rng(self.cfg.seed)

        h_types = np.array([-1.0 if i % 2 == 0 else 1.0 for i in range(hidden_per_output)], dtype=float)

        self.layer1 = DaleHiddenLayer(
            n_ch=n_outputs,
            n_post=hidden_per_output,
            n_inputs=n_inputs,
            has_fb=self._has_fb,
            post_types=h_types,
            init_gain=self.cfg.init_gain,
            lr=self.cfg.lr,
            mp_alpha=self.cfg.mp_alpha,
            rng=self._rng,
        )
        self.layer2 = DaleOutputLayer(
            n_ch=n_outputs,
            n_hidden=hidden_per_output,
            h_types=h_types,
            lr=self.cfg.lr,
            rng=self._rng,
        )
        self.converged_epoch_: int | None = None

    def _format_X(self, X: np.ndarray) -> np.ndarray:
        """入力を (B, n_inputs) へ整形する。1D 配列は n_inputs==1 かつ長さ!=1 のみバッチ列扱い。"""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_2d = X_arr[:, None] if (self.n_inputs == 1 and len(X_arr) != 1) else X_arr[None, :]
        elif X_arr.ndim == 2:
            X_2d = X_arr
        else:
            raise ValueError(f"Expected 1D or 2D X, got {X_arr.ndim}D.")
        if X_2d.shape[1] != self.n_inputs:
            raise ValueError(f"Expected X shape (*, {self.n_inputs}), got {X_2d.shape}.")
        if X_2d.shape[0] < 1:
            raise ValueError("X must contain at least 1 sample.")
        if not np.all(np.isfinite(X_2d)) or np.any(X_2d < 0.0):
            raise ValueError("X must be finite and non-negative (>= 0.0).")
        return X_2d

    def _format_T(self, T: np.ndarray, n_samples: int) -> np.ndarray:
        T_2d = np.asarray(T, dtype=float)
        if T_2d.ndim == 0:
            T_2d = T_2d.reshape(1, 1)
        elif T_2d.ndim == 1:
            T_2d = T_2d[:, None] if self.n_outputs == 1 else T_2d[None, :]
        if T_2d.shape != (n_samples, self.n_outputs):
            raise ValueError(f"Expected T shape {(n_samples, self.n_outputs)}, got {T_2d.shape}.")
        non_nan = T_2d[~np.isnan(T_2d)]
        if not np.all(np.isfinite(non_nan)):
            raise ValueError("Non-NaN entries of T must be finite.")
        return T_2d

    def _relax(
        self,
        X: np.ndarray,
        clamp_mask: np.ndarray | None = None,
        clamp_vals: np.ndarray | None = None,
        n_steps: int | None = None,
        init_y: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (clamp_mask is None) != (clamp_vals is None):
            raise ValueError("clamp_mask and clamp_vals must be provided together.")
        X_2d = self._format_X(X)
        B, K = X_2d.shape[0], self.n_outputs
        if n_steps is not None and int(n_steps) < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
        steps = 1 if not self._has_fb else (self.cfg.n_steps if n_steps is None else int(n_steps))

        fixed_1 = np.concatenate([np.ones((B, 1), dtype=float), X_2d], axis=1)
        cm = cv_safe = None
        if clamp_mask is not None and clamp_vals is not None:
            cm = np.broadcast_to(np.asarray(clamp_mask, dtype=bool), (B, K))
            cv = np.broadcast_to(np.asarray(clamp_vals, dtype=float), (B, K))
            active_cv = cv[cm]
            if not np.all(np.isfinite(active_cv)) or np.any(active_cv < 0.0):
                raise ValueError("Clamped entries of clamp_vals must be finite and non-negative (>= 0.0).")
            cv_safe = np.where(cm, cv, 0.0)

        if init_y is None:
            y_fb = np.zeros((B, K), dtype=float)
        elif np.ndim(init_y) == 0:
            val = float(init_y)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError("init_y must be finite and non-negative (>= 0.0).")
            y_fb = np.full((B, K), val, dtype=float)
        else:
            y_fb = np.broadcast_to(np.asarray(init_y, dtype=float), (B, K)).copy()
            if not np.all(np.isfinite(y_fb)) or np.any(y_fb < 0.0):
                raise ValueError("init_y must be finite and non-negative (>= 0.0).")

        if cm is not None and cv_safe is not None:
            y_fb = np.where(cm, cv_safe, y_fb)

        in_1 = h = y = None
        for _ in range(steps):
            in_1 = np.concatenate([fixed_1, y_fb], axis=1) if self._has_fb else fixed_1
            h = self.layer1.forward(in_1)
            y = self.layer2.forward(h)
            y_fb = np.where(cm, cv_safe, y) if (cm is not None and cv_safe is not None) else y
        assert in_1 is not None and h is not None and y is not None
        return y, in_1, h

    def predict(
        self,
        X: np.ndarray,
        clamp_mask: np.ndarray | None = None,
        clamp_vals: np.ndarray | None = None,
        n_steps: int | None = None,
        init_y: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """入力 X（非負 >= 0.0）に対して推論する。clamp_vals はクランプ対象要素のみ非負・有限を検査する。"""
        return self._relax(X, clamp_mask, clamp_vals, n_steps, init_y)[0]

    def train_batch(
        self,
        X: np.ndarray,
        T: np.ndarray,
        clamp_mask: np.ndarray | None = None,
        clamp_vals: np.ndarray | None = None,
        n_steps: int | None = None,
        init_y: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, float]:
        """ミニバッチ (X, T) を緩和し、最終状態の局所誤差で 1 回更新する。戻り値第 2 要素は 1 サンプルあたり有効出力 L1 和の平均。"""
        X_2d = self._format_X(X)
        T_2d = self._format_T(T, X_2d.shape[0])
        y, in_1, h = self._relax(X_2d, clamp_mask, clamp_vals, n_steps, init_y)

        valid = ~np.isnan(T_2d)
        if clamp_mask is not None:
            cm = np.broadcast_to(np.asarray(clamp_mask, dtype=bool), (X_2d.shape[0], self.n_outputs))
            valid = valid & (~cm)
        if not np.any(valid):
            return y, 0.0

        err = np.where(valid, T_2d - y, 0.0)
        dp, dm = np.maximum(0.0, err), np.maximum(0.0, -err)
        self.layer2.update(h, err)
        self.layer1.update(in_1, h, dp, dm)

        l1 = float(np.sum(np.abs(T_2d[valid] - y[valid]))) / float(X_2d.shape[0])
        return y, l1

    def train_step(
        self,
        x: np.ndarray,
        target: np.ndarray,
        clamp_mask: np.ndarray | None = None,
        clamp_vals: np.ndarray | None = None,
        n_steps: int | None = None,
        init_y: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, float]:
        """単一サンプル (x, target) 向けのオンライン学習ラッパー。"""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1 and x_arr.shape[0] != self.n_inputs:
            raise ValueError(
                f"train_step expects a single sample of length {self.n_inputs} for 1D input, "
                f"got shape {x_arr.shape}. Use train_batch or fit for multiple samples."
            )
        pred, l1 = self.train_batch(x_arr, target, clamp_mask, clamp_vals, n_steps, init_y)
        return (pred[0] if x_arr.ndim == 1 else pred), l1

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        epochs: int = 300,
        batch_size: int = 1,
        shuffle: bool = True,
        tol: float = 0.0,
        seed: int | None = None,
        record_history: bool = False,
        require_binary_match: bool = True,
        random_init_y: bool = False,
    ) -> list[float]:
        """データセット (X, T) に対して最大 epochs 回学習する。早期終了判定は init_y=0 推論で行う。"""
        X_2d = self._format_X(X)
        T_2d = self._format_T(T, X_2d.shape[0])
        rng, rng_y = (self._rng, self._rng) if seed is None else _make_rngs(seed)
        n, bs, hist = len(X_2d), max(1, batch_size), []
        valid = ~np.isnan(T_2d)
        has_valid = bool(np.any(valid))
        self.converged_epoch_ = None

        for ep in range(1, epochs + 1):
            order = rng.permutation(n) if shuffle else np.arange(n)
            for st in range(0, n, bs):
                idx = order[st : st + bs]
                iy = rng_y.uniform(0.0, 1.0, size=(len(idx), self.n_outputs)) if (random_init_y and self._has_fb) else None
                self.train_batch(X_2d[idx], T_2d[idx], init_y=iy)
            if tol > 0.0 or record_history:
                p = self.predict(X_2d)
                l1 = float(np.sum(np.abs(T_2d[valid] - p[valid]))) / float(n) if has_valid else 0.0
                hist.append(l1)
                if tol > 0.0 and has_valid and l1 < tol:
                    if (not require_binary_match) or bool(np.all((p[valid] >= 0.5) == (T_2d[valid] >= 0.5))):
                        self.converged_epoch_ = ep
                        break
        return hist


def audit_parallel_feedback_ed(net: ParallelFeedbackED, name: str = "ParallelFeedbackED") -> dict[str, str | int]:
    """極性違反 (外部相補ペア / 内部結合)・直接自己帰還違反・容量指標を外部監査する。"""
    l1, l2 = net.layer1, net.layer2
    ext_v = int(np.sum(l1.W_x * np.sign(l1.pre_types_x)[None, None, :] < -1e-12))
    v1_fb = int(np.sum(l1.W_fb < -1e-12))
    v2 = int(np.sum(l2.W * np.sign(l2.pre_types)[None, :] < -1e-12))

    self_v = 0
    if net._has_fb:
        for c in range(net.n_outputs):
            self_v += int(np.sum(np.abs(l1.W_fb[c, :, c]) > 1e-12))

    H = net.n_outputs * net.hidden_per_output
    in_dof = 1 + net.n_inputs + (net.n_outputs - 1 if net._has_fb else 0)
    l1_dof = H * in_dof
    l2_dof = net.n_outputs * (1 + net.hidden_per_output)
    active_w = l1.W_x.size + (H * (net.n_outputs - 1) if net._has_fb else 0) + l2.W.size
    return {
        "name": name,
        "external_dale_violations": ext_v,
        "internal_dale_violations": v1_fb + v2,
        "self_loop_violations": self_v,
        "total_hidden": H,
        "total_weights": int(l1.W_x.size + l1.W_fb.size + l2.W.size),
        "active_weights": int(active_w),
        "effective_dof": int(l1_dof + l2_dof),
    }