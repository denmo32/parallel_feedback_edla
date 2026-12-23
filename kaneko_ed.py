"""
金子勇氏による誤差拡散学習法 (ED法 / EDLA, 1999) の原典準拠 Python 実装。

C言語サンプル (KanekoErrorDiffusionSample) との対応:
    forward()        ← neuro_output_calc (output_calc.c)
    compute_amines() ← neuro_teach_calc  (teach_calc.c)
    update_weights() ← neuro_weight_calc (weight_calc.c)
    train_step()     ← neuro_calc        (output_calc.c)
    KanekoEDMulti    ← ot > 1 時の独立並列ループ (main.c / neuro.c)

忠実性と意図的相違点:
    - 既定トポロジー (f[3]=f[6]=f[7]=f[11]=1, f[10]=0, hd2=0) の更新式・評価順序・
      D+/D- 切替・奇数バイアス含む f[11]=0 遮断・w != 0 判定は C 実装と一致。
    - 乱数は NumPy default_rng() ([0, 1)) を使用:
      ※ C の rand() % 10000 / 10000.0 と厳密には一致しない。
    - _sigmoid は数値安定性のため指数引数を [-60, 60] にクリップ。
    - 現在の対象範囲は hd2=0 (単一隠れ層)。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np


@dataclass(frozen=True)
class Topology:
    """C 実装の f[] フラグに対応する結合・更新ルール設定。"""

    cut_self_loop: bool = True           # f[3]=1  自己結合を遮断
    cut_recurrence: bool = True          # f[6]=1  再帰結合を遮断 (自己結合は f[3] で制御)
    cut_input_to_output: bool = True     # f[7]=1  input -> output 直接結合を遮断
    cut_inhibitory_input: bool = False   # f[11]=0 奇数バイアス (l=1) および奇数入力を遮断
    weight_decrement: bool = False       # f[10]=1 射影なし双方向更新 (D+ - D-, ow[m] 不使用)
    strict_nonzero_weight: bool = True   # C 実装の if (w != 0) 判定を再現


@dataclass(frozen=True)
class EDParams:
    """C 実装 param_input.c の対話パラメータに対応する設定。"""

    u0: float = 0.4
    u1: float = 1.0
    alpha: float = 0.8
    beta: float = 0.8
    weight_init: float = 1.0       # C: inival1
    bias_weight_init: float = 1.0  # C: inival2
    t_loop: int = 2
    seed: int | None = 1
    topology: Topology = field(default_factory=Topology)

    def __post_init__(self) -> None:
        if self.u0 <= 0.0:
            raise ValueError(f"u0 must be > 0, got {self.u0}.")
        if self.u1 < 0.0:
            raise ValueError(f"u1 must be >= 0, got {self.u1}.")
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}.")
        if self.beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {self.beta}.")
        if self.weight_init < 0.0 or self.bias_weight_init < 0.0:
            raise ValueError("weight_init and bias_weight_init must be >= 0.")
        if self.t_loop < 1:
            raise ValueError(f"t_loop must be >= 1, got {self.t_loop}.")


class KanekoEDNetwork:
    """単一出力 (ot=1) の原典準拠 EDLA ネットワーク。"""

    def __init__(
        self,
        num_inputs: int,
        num_hidden: int,
        params: EDParams | None = None,
    ) -> None:
        if num_inputs < 1 or num_hidden < 1:
            raise ValueError("num_inputs and num_hidden must be >= 1.")
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.params = params or EDParams()
        self.topo = self.params.topology

        n_in_units = 2 * num_inputs
        self.bias_ids = [0, 1]
        self.input_ids = list(range(2, 2 + n_in_units))
        self.output_id = 2 + n_in_units
        self.hidden_ids = list(range(self.output_id + 1, self.output_id + 1 + num_hidden))
        self.n_units = self.output_id + 1 + num_hidden

        self.computed_ids = [self.output_id] + self.hidden_ids
        self._computed_arr = np.array(self.computed_ids, dtype=int)
        self._hidden_arr = np.array(self.hidden_ids, dtype=int)

        # C: ow[k] = ((k+1) % 2) * 2 - 1; ow[in+2] = 1;
        self.cell_type = np.where(np.arange(self.n_units) % 2 == 0, 1.0, -1.0)
        self.cell_type[self.output_id] = 1.0

        self.active = self._build_active_mask()
        self.weights = self._init_weights()

        # update_weights 用の事前計算
        self._active_computed = self.active[self._computed_arr]
        self._ct_computed = self.cell_type[self._computed_arr]
        self._is_pre_exc = (self.cell_type > 0.0)[None, :]
        self._sign_expected = np.outer(self.cell_type, self.cell_type)
        self._sign_computed = self._sign_expected[self._computed_arr]

        # 蓄積量比 (W/W0) 監査用
        self._w0_abs_sum = float(np.sum(np.abs(self.weights)))
        self._w0_ho_abs_sum = float(np.sum(np.abs(self.weights[self.output_id, self._hidden_arr])))

    def _build_active_mask(self) -> np.ndarray:
        active = np.zeros((self.n_units, self.n_units), dtype=bool)
        active[self._computed_arr, :] = True

        # f[6]=1: 再帰結合遮断 (hidden 自己結合のみ一時保持し f[3] で制御)
        if self.topo.cut_recurrence:
            active[np.ix_(self._hidden_arr, self._computed_arr)] = False
            for k in self._hidden_arr:
                active[k, k] = True
            active[self._computed_arr, self.output_id] = False

        # f[7]=1: input -> output 直接結合遮断
        if self.topo.cut_input_to_output:
            active[self.output_id, self.input_ids] = False

        # f[3]=1: 自己結合遮断
        if self.topo.cut_self_loop:
            np.fill_diagonal(active, False)

        # f[11]=0: C の l < in+2 && (l % 2) == 1 に対応 (バイアス l=1 を含む)
        if self.topo.cut_inhibitory_input:
            inh_cols = [m for m in (self.bias_ids + self.input_ids) if m % 2 == 1]
            if inh_cols:
                active[:, inh_cols] = False

        return active

    def _init_weights(self) -> np.ndarray:
        rng = np.random.default_rng(self.params.seed)
        raw = rng.random((self.n_units, self.n_units))
        is_bias = np.zeros(self.n_units, dtype=bool)
        is_bias[self.bias_ids] = True
        scale = np.where(is_bias[None, :], self.params.bias_weight_init, self.params.weight_init)
        weights = raw * scale * np.outer(self.cell_type, self.cell_type)
        weights[~self.active] = 0.0
        return weights

    def _sigmoid(self, u: np.ndarray) -> np.ndarray:
        """C: sigmf(u) = 1 / (1 + exp(-2u/u0)) (オーバーフロー防止クリップ付き)。"""
        z = np.clip(-2.0 * u / self.params.u0, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(z))

    @staticmethod
    def _deriv(y: np.ndarray) -> np.ndarray:
        """C: fabs(ot_ot) * (1 - fabs(ot_ot))。"""
        ay = np.abs(y)
        return ay * (1.0 - ay)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """1 サンプル入力 x (長さ num_inputs) の同期反復順伝播。"""
        act = np.zeros(self.n_units, dtype=float)
        act[self.bias_ids] = self.params.beta
        act[self.input_ids] = np.repeat(x, 2)
        W = self.weights[self._computed_arr]

        for _ in range(self.params.t_loop):
            snapshot = act.copy()
            act[self._computed_arr] = self._sigmoid(W @ snapshot)
        return act

    def compute_amines(self, act: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray, float]:
        """誤差を D+/D- へ分離し隠れ層へ u1 倍で拡散する。"""
        wkb = float(target) - float(act[self.output_id])
        d_plus = np.zeros(self.n_units, dtype=float)
        d_minus = np.zeros(self.n_units, dtype=float)

        if wkb > 0.0:
            d_plus[self.output_id] = wkb
        else:
            d_minus[self.output_id] = -wkb

        d_plus[self.hidden_ids] = d_plus[self.output_id] * self.params.u1
        d_minus[self.hidden_ids] = d_minus[self.output_id] * self.params.u1
        return d_plus, d_minus, abs(wkb)

    def update_weights(self, act: np.ndarray, d_plus: np.ndarray, d_minus: np.ndarray) -> None:
        """C: neuro_weight_calc と等価な重み更新。"""
        if self.params.alpha <= 0.0:
            return
        k_arr = self._computed_arr
        derivs = self._deriv(act[k_arr])
        del_vals = self.params.alpha * np.outer(derivs, act)

        if self.topo.weight_decrement:
            delta_d = d_plus[k_arr] - d_minus[k_arr]
            dw = del_vals * (delta_d * self._ct_computed)[:, None]
        else:
            d_selected = np.where(
                self._is_pre_exc,
                d_plus[k_arr, None],
                d_minus[k_arr, None],
            )
            dw = del_vals * d_selected * self._sign_computed

        mask = (
            (self._active_computed & (self.weights[k_arr] != 0.0))
            if self.topo.strict_nonzero_weight
            else self._active_computed
        )
        self.weights[k_arr] += np.where(mask, dw, 0.0)

    def train_step(self, x: np.ndarray, target: float) -> tuple[float, float]:
        """1 サンプルオンライン学習。(予測値, 絶対誤差) を返す。"""
        act = self.forward(x)
        d_plus, d_minus, err = self.compute_amines(act, target)
        self.update_weights(act, d_plus, d_minus)
        return float(act[self.output_id]), err


class KanekoEDMulti:
    """C 実装の ot > 1 と等価な、出力別独立 KanekoEDNetwork の並列ラッパー (オンライン B=1)。"""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        hidden_per_output: int,
        params: EDParams | None = None,
    ) -> None:
        if n_inputs < 1 or n_outputs < 1 or hidden_per_output < 1:
            raise ValueError("n_inputs, n_outputs, and hidden_per_output must be >= 1.")
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.hidden_per_output = hidden_per_output
        self.params = params or EDParams()

        if self.params.seed is None:
            child_seeds: list[int | None] = [None] * n_outputs
        else:
            seqs = np.random.SeedSequence(self.params.seed).spawn(n_outputs)
            child_seeds = [int(s.generate_state(1)[0]) for s in seqs]

        self.nets = [
            KanekoEDNetwork(n_inputs, hidden_per_output, params=replace(self.params, seed=cs))
            for cs in child_seeds
        ]
        self.converged_epoch_: int | None = None

    def _format_X(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            return X_arr[:, None] if (self.n_inputs == 1 and len(X_arr) != 1) else X_arr[None, :]
        if X_arr.ndim == 2 and X_arr.shape[1] == self.n_inputs:
            return X_arr
        raise ValueError(f"Expected X shape (*, {self.n_inputs}), got {X_arr.shape}.")

    def _format_T(self, T: np.ndarray, n_samples: int) -> np.ndarray:
        T_arr = np.asarray(T, dtype=float)
        if T_arr.ndim == 1:
            T_arr = T_arr[:, None] if self.n_outputs == 1 else T_arr[None, :]
        if T_arr.shape != (n_samples, self.n_outputs):
            raise ValueError(f"Expected T shape {(n_samples, self.n_outputs)}, got {T_arr.shape}.")
        return T_arr

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_2d = self._format_X(X)
        out = np.empty((len(X_2d), self.n_outputs), dtype=float)
        for i in range(len(X_2d)):
            xi = X_2d[i]
            for c, net in enumerate(self.nets):
                out[i, c] = float(net.forward(xi)[net.output_id])
        return out

    def train_step(self, x: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
        x_1d = np.asarray(x, dtype=float)
        t_1d = np.asarray(target, dtype=float)
        pred = np.empty(self.n_outputs, dtype=float)
        l1 = 0.0
        for c, net in enumerate(self.nets):
            yc, err_c = net.train_step(x_1d, float(t_1d[c]))
            pred[c] = yc
            l1 += err_c
        return pred, l1

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        epochs: int = 300,
        shuffle: bool = True,
        tol: float = 0.0,
        seed: int | None = None,
        require_binary_match: bool = True,
    ) -> list[float]:
        X_2d = self._format_X(X)
        T_2d = self._format_T(T, len(X_2d))
        rng = np.random.default_rng(seed)
        n = len(X_2d)
        hist: list[float] = []
        self.converged_epoch_ = None

        for ep in range(1, epochs + 1):
            order = rng.permutation(n) if shuffle else np.arange(n)
            for idx in order:
                self.train_step(X_2d[idx], T_2d[idx])
            if tol > 0.0:
                p = self.predict(X_2d)
                l1 = float(np.mean(np.sum(np.abs(T_2d - p), axis=1)))
                hist.append(l1)
                if l1 < tol and ((not require_binary_match) or bool(np.all((p >= 0.5) == (T_2d >= 0.5)))):
                    self.converged_epoch_ = ep
                    break
        return hist


def audit_kaneko_ed(net: KanekoEDNetwork) -> dict[str, int | float]:
    """原典準拠ネットワークの極性違反数・零点停止数・重み絶対値成長率を計測する。"""
    dale_v = int(np.sum((net.weights * net._sign_expected) < -1e-12))
    zeroed = int(np.sum(net.active & (net.weights == 0.0)))
    w_sum = float(np.sum(np.abs(net.weights)))
    ho_sum = float(np.sum(np.abs(net.weights[net.output_id, net._hidden_arr])))
    return {
        "dale_violations": dale_v,
        "zeroed_active_weights": zeroed,
        "active_weights": int(np.sum(net.active)),
        "weight_growth_ratio": (w_sum / net._w0_abs_sum) if net._w0_abs_sum > 0.0 else 0.0,
        "ho_growth_ratio": (ho_sum / net._w0_ho_abs_sum) if net._w0_ho_abs_sum > 0.0 else 0.0,
    }


def audit_kaneko_multi(multi: KanekoEDMulti) -> dict[str, int | float]:
    """KanekoEDMulti 全チャンネル合算/平均の監査指標を返す。"""
    items = [audit_kaneko_ed(n) for n in multi.nets]
    return {
        "dale_violations": sum(int(d["dale_violations"]) for d in items),
        "zeroed_active_weights": sum(int(d["zeroed_active_weights"]) for d in items),
        "active_weights": sum(int(d["active_weights"]) for d in items),
        "weight_growth_ratio": float(np.mean([float(d["weight_growth_ratio"]) for d in items])),
        "ho_growth_ratio": float(np.mean([float(d["ho_growth_ratio"]) for d in items])),
    }


if __name__ == "__main__":
    net = KanekoEDNetwork(num_inputs=2, num_hidden=8, params=EDParams(seed=1))
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    T = np.array([0, 1, 1, 0], dtype=float)

    print("=== 原典準拠 EDLA (Kaneko, 1999) XOR 動作確認 ===")
    print(f"ユニット数: {net.n_units} | 有効結合数: {int(net.active.sum())}")
    for ep in range(1, 2001):
        err = sum(net.train_step(x, float(t))[1] for x, t in zip(X, T))
        if ep % 200 == 0 or err < 0.1:
            print(f"Epoch {ep:5d} | L1 Error: {err:.6f}")
            if err < 0.1:
                break
    a = audit_kaneko_ed(net)
    print(f"監査: DaleV={a['dale_violations']} ZeroW={a['zeroed_active_weights']} "
          f"W/W0={a['weight_growth_ratio']:.2f} Who/W0={a['ho_growth_ratio']:.2f}")
    for x, t in zip(X, T):
        y = float(net.forward(x)[net.output_id])
        print(f"  Input: {x.astype(int)}  Target: {int(t)}  Output: {y:.6f}")