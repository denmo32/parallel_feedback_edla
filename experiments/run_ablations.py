"""
PF-EDLA 設計原理アブレーション集約スクリプト

タスク構成:
  [旧 Sec 7: 可塑性・表現凍結アブレーション] (標準結果は logs/benchmark_n*.log 参照・重複実行なし)
    - l2_ltd     : (7a) M2 L2-LTD無効化* lr スイープ (H=128, B=4, バイアスLTD/符号射影は維持)
    - freeze_a1b : (7b) A-1b 表現凍結切り分け (W_xのみ凍結 vs L1全凍結)
    - freeze_vis : (7c) 視覚 L1全凍結 ELM 対照 (8x8 / 28x28=784, H=80, B=4)
    - wx_signed  : (7d) 外部入力 W_x を符号射影 LTP/LTD へ切替 (M2 / 28x28 / K1a; M/M0 比較)

  [W_fb アブレーション] (初期 W_x / _M0_x / layer2.W を seed ごとにビット一致固定し単一因子比較)
    - fb_a1b     : A-1b (H=120, T_train=5, max_ep=400, tol=0.05, lr=16.0, B=1) + 固定点検証
    - fb_c1      : C1 [8,4,3] 2D積符号 (run_benchmark.py Sec 2b とデータ・訓練・乱数seedを完全統一)
    - fb_m2      : M2 連続運動学回帰 (H=128, B=4, T=3, 300ep, lr=16.0)

実行例 (リポジトリルートから):
  python -m experiments.run_ablations --n-seeds 1 --no-save-log  # スモーク確認
  python -m experiments.run_ablations --n-seeds 10               # 本番実行 (logs/ablations_n10.log)
  python -m experiments.run_ablations --tasks fb_a1b fb_c1       # 指定タスクのみ
"""
from __future__ import annotations

import argparse
import time
import numpy as np

from experiments.datasets import (
    make_all_3bit_masks,
    make_cycle_product_code,
    make_digits,
    make_digits_28x28,
    make_kinematics_m2,
    make_logic_benchmarks,
)
from experiments.run_benchmark import build_pf, train_c1_product_code, weight_growth_pf
from experiments.utils import audit_checked, fmt_ms, fmt_paired_diff, r2_score, tee_log
from parallel_feedback_ed import (
    DaleHiddenLayer,
    ParallelFeedbackED,
    ParallelFeedbackEDConfig,
    audit_parallel_feedback_ed,
)


class _PFNoL2LTD(ParallelFeedbackED):
    """アブレーション用: Layer 2 隠れ結合 (W[:, 2:]) の抑圧方向更新を無効化 (バイアス LTD・符号射影は維持)。"""

    def train_batch(self, X, T, clamp_mask=None, clamp_vals=None, n_steps=None, init_y=None):
        w_prev = self.layer2.W[:, 2:].copy()
        y, l1 = super().train_batch(X, T, clamp_mask, clamp_vals, n_steps, init_y)
        self.layer2.W[:, 2:] = np.where(
            self.layer2._h_pos[None, :],
            np.maximum(w_prev, self.layer2.W[:, 2:]),
            np.minimum(w_prev, self.layer2.W[:, 2:]),
        )
        return y, l1


class _PFFreezeWxOnly(ParallelFeedbackED):
    """アブレーション用: layer1.W_x のみ凍結し、W_fb と出力層を継続学習する。"""

    def train_batch(self, X, T, clamp_mask=None, clamp_vals=None, n_steps=None, init_y=None):
        wx_prev = self.layer1.W_x.copy()
        y, l1 = super().train_batch(X, T, clamp_mask, clamp_vals, n_steps, init_y)
        self.layer1.W_x[...] = wx_prev
        return y, l1


class _PFWxSignedProj(ParallelFeedbackED):
    """アブレーション用: 外部入力 W_x を LTP のみから符号射影 LTP/LTD へ切替 (実効変化幅を 0.5*dv で整合)。"""

    def train_batch(self, X, T, clamp_mask=None, clamp_vals=None, n_steps=None, init_y=None):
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
        self.layer2.update(h, err)

        l1 = self.layer1
        if l1.lr > 0.0:
            B = in_1.shape[0]
            x_part = in_1[:, : l1.d_x]
            y_part = in_1[:, l1.d_x :] if l1.has_fb else None
            norm_x = np.sum(x_part * x_part, axis=1)[:, None]
            if y_part is not None:
                norm_all = np.maximum(1.0, norm_x + ((y_part * y_part) @ l1._fb_mask_2d.T))[:, :, None]
            else:
                norm_all = np.maximum(1.0, norm_x)[:, :, None]

            e_n = ((h * (1.0 - h)) / norm_all) * err[:, :, None]
            eff = np.where(l1._is_post_exc, e_n, -e_n)
            sc = l1.lr / float(B)
            if B == 1:
                dv_x = (0.5 * sc) * (eff[0][:, :, None] * x_part[0][None, None, :])
            else:
                ch = l1.n_ch * l1.n_post
                dv_x = (0.5 * sc) * (eff.reshape(B, ch).T @ x_part).reshape(l1.n_ch, l1.n_post, l1.d_x)
            if l1.mp_alpha > 0.0:
                dm_acc = np.maximum(0.0, (l1.W_x[:, :, 0::2] - l1.W_x[:, :, 1::2]) - l1._M0_x)
                dv_x *= 1.0 / (1.0 + l1.mp_alpha * dm_acc)
            l1.W_x[:, :, 0::2] = np.maximum(0.0, l1.W_x[:, :, 0::2] + dv_x)
            l1.W_x[:, :, 1::2] = np.minimum(0.0, l1.W_x[:, :, 1::2] + dv_x)

            if y_part is not None:
                if B == 1:
                    dv_fb = sc * (eff[0][:, :, None] * y_part[0][None, None, :]) * l1._fb_mask
                else:
                    ch = l1.n_ch * l1.n_post
                    dv_fb = sc * (eff.reshape(B, ch).T @ y_part).reshape(l1.n_ch, l1.n_post, l1.n_ch) * l1._fb_mask
                l1.W_fb = np.maximum(0.0, l1.W_fb + dv_fb) * l1._fb_mask

        return y, float(np.sum(np.abs(T_2d[valid] - y[valid]))) / float(X_2d.shape[0])


class _AblationHiddenLayer(DaleHiddenLayer):
    """DaleHiddenLayer の単一因子アブレーション版 (allow_self_loop / signed_fb / fb_init_scale)。"""

    signed_fb: bool = False
    allow_self_loop: bool = False

    @classmethod
    def from_base(
        cls,
        base: DaleHiddenLayer,
        *,
        allow_self_loop: bool = False,
        signed_fb: bool = False,
        fb_init_scale: float = 0.0,
        fb_init_seed: int | None = None,
    ) -> _AblationHiddenLayer:
        obj = cls.__new__(cls)
        obj.n_ch = base.n_ch
        obj.n_post = base.n_post
        obj.n_inputs = base.n_inputs
        obj.has_fb = base.has_fb
        obj.d_x = base.d_x
        obj.lr = base.lr
        obj.mp_alpha = base.mp_alpha
        obj.post_types = base.post_types
        obj._is_post_exc = base._is_post_exc
        obj.pre_types_x = base.pre_types_x
        obj.W_x = base.W_x
        obj._M0_x = base._M0_x
        obj.signed_fb = bool(signed_fb)
        obj.allow_self_loop = bool(allow_self_loop)

        if base.has_fb:
            if allow_self_loop:
                obj._fb_mask_2d = np.ones((base.n_ch, base.n_ch), dtype=float)
            else:
                obj._fb_mask_2d = base._fb_mask_2d.copy()
            obj._fb_mask = obj._fb_mask_2d[:, None, :]

            if fb_init_scale > 0.0:
                fb_rng = np.random.default_rng(fb_init_seed)
                if signed_fb:
                    raw = fb_rng.uniform(-fb_init_scale, fb_init_scale, size=base.W_fb.shape)
                else:
                    raw = fb_rng.random(base.W_fb.shape) * float(fb_init_scale)
                obj.W_fb = raw * obj._fb_mask
            else:
                obj.W_fb = np.zeros_like(base.W_fb)
        else:
            obj._fb_mask_2d = base._fb_mask_2d
            obj._fb_mask = base._fb_mask
            obj.W_fb = base.W_fb
        return obj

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
            if self.signed_fb:
                self.W_fb = (self.W_fb + dv_fb) * self._fb_mask
            else:
                self.W_fb = np.maximum(0.0, self.W_fb + dv_fb) * self._fb_mask


def _build_pf_variant(
    cls: type[ParallelFeedbackED],
    n_inputs: int,
    n_outputs: int,
    total_hidden: int,
    *,
    feedback: bool = True,
    n_steps: int = 3,
    lr: float = 16.0,
    mp_alpha: float = 0.0,
    seed: int = 1,
) -> ParallelFeedbackED:
    if total_hidden % n_outputs != 0:
        raise ValueError(f"PF-EDLA requires total_hidden ({total_hidden}) divisible by n_outputs ({n_outputs}).")
    return cls(
        n_inputs,
        n_outputs,
        total_hidden // n_outputs,
        feedback=feedback,
        cfg=ParallelFeedbackEDConfig(lr=lr, n_steps=n_steps, mp_alpha=mp_alpha, seed=seed),
    )


def _build_pf_fb_ablation(
    n_inputs: int,
    n_outputs: int,
    total_hidden: int,
    *,
    feedback: bool = True,
    n_steps: int = 3,
    lr: float = 16.0,
    seed: int = 1,
    allow_self_loop: bool = False,
    signed_fb: bool = False,
    fb_init_scale: float = 0.0,
) -> ParallelFeedbackED:
    """W_x / layer2.W の初期値を seed ごとに厳密固定したまま W_fb 条件のみを切り替える。"""
    net = build_pf(n_inputs, n_outputs, total_hidden, feedback=feedback, n_steps=n_steps, lr=lr, seed=seed)
    if net._has_fb and (allow_self_loop or signed_fb or fb_init_scale > 0.0):
        fb_seed = int(np.random.SeedSequence([seed, 314159]).generate_state(1)[0])
        net.layer1 = _AblationHiddenLayer.from_base(
            net.layer1,
            allow_self_loop=allow_self_loop,
            signed_fb=signed_fb,
            fb_init_scale=fb_init_scale,
            fb_init_seed=fb_seed,
        )
    return net


def _verify_frozen_snapshots(net: ParallelFeedbackED, snaps: list[tuple[str, np.ndarray]]) -> None:
    for attr_path, prev in snaps:
        obj: object = net
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        assert np.array_equal(obj, prev), f"Frozen parameter {attr_path} changed during training."


def _audit_fb_stats(
    net: ParallelFeedbackED,
    *,
    allow_self_loop: bool = False,
    signed_fb: bool = False,
) -> dict[str, float | int]:
    aud = audit_parallel_feedback_ed(net)
    assert aud["external_dale_violations"] == 0
    assert int(np.sum(net.layer2.W * np.sign(net.layer2.pre_types)[None, :] < -1e-12)) == 0
    if not signed_fb:
        assert int(np.sum(net.layer1.W_fb < -1e-12)) == 0
    if not allow_self_loop:
        assert aud["self_loop_violations"] == 0

    if not net._has_fb:
        return {"fb_zero_pct": 0.0, "fb_neg": 0, "fb_self": 0, "fb_mean_abs": 0.0}

    l1 = net.layer1
    active = np.broadcast_to(l1._fb_mask > 0.5, l1.W_fb.shape)
    vals = l1.W_fb[active]
    return {
        "fb_zero_pct": 100.0 * float(np.mean(np.abs(vals) <= 1e-12)),
        "fb_neg": int(np.sum(vals < -1e-12)),
        "fb_self": int(aud["self_loop_violations"]),
        "fb_mean_abs": float(np.mean(np.abs(vals))),
    }


def _eval_fixed_point(
    net: ParallelFeedbackED,
    X: np.ndarray,
    rand_seed: np.random.SeedSequence,
) -> tuple[np.ndarray, float, float]:
    """T=39/40 差分 Δ@40 と U(0,1) 初期値からの T=40 差分 Spread@40 を計算。"""
    p39 = net.predict(X, n_steps=39)
    p40 = net.predict(X, n_steps=40)
    delta40 = float(np.mean(np.abs(p40 - p39)))
    iy = np.random.default_rng(rand_seed).uniform(0.0, 1.0, size=(len(X), net.n_outputs))
    prand40 = net.predict(X, n_steps=40, init_y=iy)
    spread40 = float(np.mean(np.abs(prand40 - p40)))
    return p40, delta40, spread40


FB_VARIANTS: list[tuple[str, dict[str, bool | float]]] = [
    ("std         ", {"allow_self_loop": False, "signed_fb": False, "fb_init_scale": 0.0}),
    ("allow_self  ", {"allow_self_loop": True,  "signed_fb": False, "fb_init_scale": 0.0}),
    ("signed_fb   ", {"allow_self_loop": False, "signed_fb": True,  "fb_init_scale": 0.0}),
    ("rand_fb_0.25", {"allow_self_loop": False, "signed_fb": False, "fb_init_scale": 0.25}),
    ("rand_fb_1.0 ", {"allow_self_loop": False, "signed_fb": False, "fb_init_scale": 1.0}),
]


def _run_l2_ltd(seeds: list[int]) -> None:
    X_ktr, T_ktr, X_kte, T_kte = make_kinematics_m2()
    print("\n[l2_ltd (7a) | M2 L2-LTD無効化* lr スイープ (H=128, B=4, バイアスLTD/符号射影は維持)]")
    for lr_val in (1.0, 2.0, 4.0, 8.0, 16.0):
        maes, r2s = [], []
        ts = time.perf_counter()
        for s in seeds:
            net = _build_pf_variant(_PFNoL2LTD, 2, 4, 128, feedback=True, n_steps=3, lr=lr_val, seed=s)
            net.fit(X_ktr, T_ktr, epochs=300, batch_size=4, seed=s)
            audit_checked(net, f"PF-EDLA NoL2LTD lr={lr_val}")
            pk = net.predict(X_kte)
            maes.append(float(np.mean(np.abs(T_kte - pk))))
            r2s.append(r2_score(T_kte, pk))
        print(f"  PF-EDLA lr={lr_val:4.1f} | MAE:{fmt_ms(maes, 6, 4)} | R2:{fmt_ms(r2s, 6, 3)} | {time.perf_counter() - ts:5.2f}s")


def _run_freeze_a1b(seeds: list[int]) -> None:
    X6, T_chain6 = make_logic_benchmarks()["chain6"]
    print("\n[freeze_a1b (7b) | A-1b 表現凍結切り分け (H=120, T=5, 400ep, tol=0.05; W_fb=0交絡を分離)]")
    for fmode, mlabel in [("wx_only", "W_xのみ凍結"), ("l1", "L1全凍結")]:
        ex, ceps, l1s = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            if fmode == "wx_only":
                net = _build_pf_variant(_PFFreezeWxOnly, 6, 5, 120, feedback=True, n_steps=5, seed=s)
                snaps = [("layer1.W_x", net.layer1.W_x.copy())]
            else:
                net = build_pf(6, 5, 120, feedback=True, n_steps=5, seed=s)
                net.layer1.lr = 0.0
                snaps = [("layer1.W_x", net.layer1.W_x.copy()), ("layer1.W_fb", net.layer1.W_fb.copy())]
            net.fit(X6, T_chain6, epochs=400, batch_size=1, shuffle=False, tol=0.05, seed=s)
            audit_checked(net, f"PF-EDLA A-1b {mlabel}")
            _verify_frozen_snapshots(net, snaps)
            p = net.predict(X6)
            ex.append(100.0 * float(np.all((p >= 0.5) == (T_chain6 >= 0.5))))
            l1s.append(float(np.mean(np.sum(np.abs(T_chain6 - p), axis=1))))
            ceps.append(net.converged_epoch_ if net.converged_epoch_ is not None else 401)
        med = float(np.median(ceps))
        med_s = f"{med:5.1f}" if med <= 400 else "> 400"
        print(f"  PF-EDLA {mlabel:<16} | Exact:{fmt_ms(ex)}% | L1:{fmt_ms(l1s, 6, 4)} | MedEp:{med_s} | {time.perf_counter() - ts:5.2f}s")


def _run_freeze_vis(seeds: list[int]) -> None:
    X_dtr, T_dtr, X_dte, T_dte = make_digits(100, 100, 0.35, 123)
    X_784tr, T_784tr, X_784te, T_784te = make_digits_28x28(100, 200, 0.35, 123)
    print("\n[freeze_vis (7c) | 視覚 L1全凍結 ELM 対照 (H=80, B=4)]")
    for ds_name, Xtr, Ttr, Xte, yte, ep in [
        ("8x8 Digits(0.35)", X_dtr, T_dtr, X_dte, np.argmax(T_dte, axis=1), 150),
        ("28x28=784 Digits", X_784tr, T_784tr, X_784te, np.argmax(T_784te, axis=1), 100),
    ]:
        accs = []
        ts = time.perf_counter()
        for s in seeds:
            net = build_pf(Xtr.shape[1], 10, 80, feedback=True, seed=s)
            net.layer1.lr = 0.0
            snaps = [("layer1.W_x", net.layer1.W_x.copy()), ("layer1.W_fb", net.layer1.W_fb.copy())]
            net.fit(Xtr, Ttr, epochs=ep, batch_size=4, seed=s)
            audit_checked(net, f"PF-EDLA {ds_name} L1全凍結")
            _verify_frozen_snapshots(net, snaps)
            accs.append(100.0 * float(np.mean(np.argmax(net.predict(Xte), axis=1) == yte)))
        print(f"  {ds_name:<16} | PF-EDLA L1全凍結 | Test:{fmt_ms(accs)}% | {time.perf_counter() - ts:5.2f}s")


def _run_wx_signed(seeds: list[int]) -> None:
    X_ktr, T_ktr, X_kte, T_kte = make_kinematics_m2()
    X_784tr, T_784tr, X_784te, T_784te = make_digits_28x28(100, 200, 0.35, 123)
    y_784te = np.argmax(T_784te, axis=1)
    X_ktr2, T_ktr2, X_kte2, T_kte2 = make_digits(200, 100, 0.18, 123)
    tr_cls, te_cls = np.argmax(T_ktr2, axis=1), np.argmax(T_kte2, axis=1)
    tr_p1, tr_p2, te_p1 = (tr_cls < 5), (tr_cls >= 5), (te_cls < 5)
    te_p2 = ~te_p1
    T_k1a_1, T_k1a_2 = T_ktr2[tr_p1].copy(), T_ktr2[tr_p2].copy()
    T_k1a_1[:, 5:] = np.nan
    T_k1a_2[:, :5] = np.nan

    print("\n[wx_signed (7d) | 外部入力 W_x を符号射影 LTP/LTD へ切替 (実効変化量0.5*dv整合; 蓄積倍率 M/M0 を比較)]")
    maes, r2s, grs = [], [], []
    ts = time.perf_counter()
    for s in seeds:
        net = _build_pf_variant(_PFWxSignedProj, 2, 4, 128, feedback=True, n_steps=3, seed=s)
        net.fit(X_ktr, T_ktr, epochs=300, batch_size=4, seed=s)
        audit_checked(net, "PF-EDLA M2 WxSigned")
        pk = net.predict(X_kte)
        maes.append(float(np.mean(np.abs(T_kte - pk))))
        r2s.append(r2_score(T_kte, pk))
        grs.append(weight_growth_pf(net))
    print(f"  PF-EDLA M2    (H=128) | MAE:{fmt_ms(maes,6,4)} | R2:{fmt_ms(r2s,5,3)} | M/M0:{fmt_ms(grs,4,2)} | {time.perf_counter() - ts:5.2f}s")

    accs, grs = [], []
    ts = time.perf_counter()
    for s in seeds:
        net = _build_pf_variant(_PFWxSignedProj, 784, 10, 80, feedback=True, seed=s)
        net.fit(X_784tr, T_784tr, epochs=100, batch_size=4, seed=s)
        audit_checked(net, "PF-EDLA 28x28 WxSigned")
        accs.append(100.0 * float(np.mean(np.argmax(net.predict(X_784te), axis=1) == y_784te)))
        grs.append(weight_growth_pf(net))
    print(f"  PF-EDLA 28x28 (H= 80) | Test:{fmt_ms(accs)}% | M/M0:{fmt_ms(grs,4,2)} | {time.perf_counter() - ts:5.2f}s")

    t1_post, t2_post, t_all, grs = [], [], [], []
    ts = time.perf_counter()
    for s in seeds:
        net = _build_pf_variant(_PFWxSignedProj, 64, 10, 240, feedback=True, mp_alpha=0.0, seed=s)
        net.fit(X_ktr2[tr_p1], T_k1a_1, epochs=80, batch_size=4, seed=s)
        net.fit(X_ktr2[tr_p2], T_k1a_2, epochs=80, batch_size=4, seed=s + 1000)
        audit_checked(net, "PF-EDLA K1a WxSigned")
        p_post = net.predict(X_kte2)
        t1_post.append(100.0 * float(np.mean(np.argmax(p_post[te_p1], axis=1) == te_cls[te_p1])))
        t2_post.append(100.0 * float(np.mean(np.argmax(p_post[te_p2], axis=1) == te_cls[te_p2])))
        t_all.append(100.0 * float(np.mean(np.argmax(p_post, axis=1) == te_cls)))
        grs.append(weight_growth_pf(net))
    print(
        f"  PF-EDLA K1a   (H=240) | T1:{fmt_ms(t1_post)}% | T2:{fmt_ms(t2_post)}% "
        f"| All:{fmt_ms(t_all)}% | M/M0:{fmt_ms(grs,4,2)} | {time.perf_counter() - ts:5.2f}s"
    )


def _run_fb_a1b(seeds: list[int]) -> None:
    X, T = make_logic_benchmarks()["chain6"]
    total_h, max_ep, tol, pf_steps = 120, 400, 0.05, 5
    print(f"\n[fb_a1b | A-1b W_fb アブレーション (H={total_h}, T_train={pf_steps}, max_ep={max_ep}, tol={tol}, lr=16.0, B=1)]")

    ref_ep: list[float] | None = None
    ref_l1: list[float] | None = None
    for name, kw in FB_VARIANTS:
        ex, l1s, ceps, ex40, d40s, sp40s, fb0s, fbns, fbss, fbas = [], [], [], [], [], [], [], [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net = _build_pf_fb_ablation(X.shape[1], T.shape[1], total_h, feedback=True, n_steps=pf_steps, lr=16.0, seed=s, **kw)
            net.fit(X, T, epochs=max_ep, batch_size=1, shuffle=False, tol=tol, seed=s)
            st = _audit_fb_stats(net, allow_self_loop=bool(kw["allow_self_loop"]), signed_fb=bool(kw["signed_fb"]))
            p = net.predict(X)
            p40, d40, sp40 = _eval_fixed_point(net, X, np.random.SeedSequence([s, 50]))
            ex.append(100.0 * float(np.all((p >= 0.5) == (T >= 0.5))))
            l1s.append(float(np.mean(np.sum(np.abs(T - p), axis=1))))
            ceps.append(float(net.converged_epoch_ if net.converged_epoch_ is not None else max_ep + 1))
            ex40.append(100.0 * float(np.all((p40 >= 0.5) == (T >= 0.5))))
            d40s.append(d40)
            sp40s.append(sp40)
            fb0s.append(float(st["fb_zero_pct"]))
            fbns.append(float(st["fb_neg"]))
            fbss.append(float(st["fb_self"]))
            fbas.append(float(st["fb_mean_abs"]))
        med = float(np.median(ceps))
        med_s = f"{med:5.1f}" if med <= max_ep else f">{max_ep:4d}"
        cnt = sum(1 for v in ex if v > 50.0)
        print(
            f"  {name} | Ex:{fmt_ms(ex)}% ({cnt:2d}/{len(seeds)}) | L1:{fmt_ms(l1s,6,4)} | MedEp:{med_s} "
            f"| Ex@40:{fmt_ms(ex40)}% | Δ@40:{fmt_ms(d40s,6,4)} | Sp@40:{fmt_ms(sp40s,6,4)} "
            f"| fb0:{np.mean(fb0s):4.1f}% | neg:{np.mean(fbns):4.1f} | self:{np.mean(fbss):4.1f} "
            f"| |Wfb|:{np.mean(fbas):.3f} | {time.perf_counter()-ts:5.1f}s"
        )
        if ref_ep is None or ref_l1 is None:
            ref_ep, ref_l1 = ceps, l1s
        else:
            print(f"    └─ vs std Ep: {fmt_paired_diff(ceps, ref_ep, dec=1, unit='', higher_is_better=False)}")
            print(f"    └─ vs std L1: {fmt_paired_diff(l1s, ref_l1, dec=4, unit='', higher_is_better=False)}")


def _run_fb_c1(seeds: list[int]) -> None:
    C_code, m_1b, m_2h, m_3e = make_cycle_product_code()
    m_3all = make_all_3bit_masks(8)
    assert len(m_3all) == 56 and len(m_3e) == 52

    X_3all = np.concatenate([np.where(m[None, :], 0.5, C_code) for m in m_3all], axis=0)
    T_3all = np.tile(C_code, (len(m_3all), 1))
    M_3all = np.concatenate([np.broadcast_to(m[None, :], C_code.shape) for m in m_3all], axis=0)
    X_3dec = np.concatenate([np.where(m[None, :], 0.5, C_code) for m in m_3e], axis=0)
    T_3dec = np.tile(C_code, (len(m_3e), 1))

    total_h, epochs = 256, 250
    print(f"\n[fb_c1 | C1 [8,4,3] 2D積符号 W_fb アブレーション (H={total_h}, T_train=3, {epochs}ep×16符号語=4000更新, lr=16.0, B=1)]")
    print("  ※ データ・訓練ループ・固定点乱数 seed は run_benchmark.py Sec 2b と完全統一 (3dec_ex == Sec 2b の 3bit)")

    def _ev_exact(net: ParallelFeedbackED, ml: list[np.ndarray]) -> float:
        return 100.0 * float(
            np.mean([np.mean(np.all((net.predict(np.where(m[None, :], 0.5, C_code)) >= 0.5) == (C_code >= 0.5), axis=1)) for m in ml])
        )

    b1, b2, b3a, b3d = [], [], [], []
    ts = time.perf_counter()
    for s in seeds:
        net = _build_pf_fb_ablation(8, 8, total_h, feedback=False, n_steps=3, lr=16.0, seed=s)
        train_c1_product_code(net, C_code, seed=s, epochs=epochs)
        _audit_fb_stats(net)
        b1.append(_ev_exact(net, m_1b))
        b2.append(_ev_exact(net, m_2h))
        p3a = net.predict(X_3all)
        b3a.append(100.0 * float(np.mean((p3a[M_3all] >= 0.5) == (T_3all[M_3all] >= 0.5))))
        b3d.append(_ev_exact(net, m_3e))
    print(
        f"  fb=F         | 1bit:{fmt_ms(b1)}% | 2hop:{fmt_ms(b2)}% | 3bit_all:{fmt_ms(b3a)}% "
        f"| 3dec_ex:{fmt_ms(b3d)}% | {time.perf_counter()-ts:5.1f}s"
    )

    ref_3a: list[float] | None = None
    ref_3d: list[float] | None = None
    for name, kw in FB_VARIANTS:
        r1, r2, r3a, r3d, r3d40, d40s, sp40s, fb0s, fbns, fbss, fbas = [], [], [], [], [], [], [], [], [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net = _build_pf_fb_ablation(8, 8, total_h, feedback=True, n_steps=3, lr=16.0, seed=s, **kw)
            train_c1_product_code(net, C_code, seed=s, epochs=epochs)
            st = _audit_fb_stats(net, allow_self_loop=bool(kw["allow_self_loop"]), signed_fb=bool(kw["signed_fb"]))
            r1.append(_ev_exact(net, m_1b))
            r2.append(_ev_exact(net, m_2h))
            p3a = net.predict(X_3all)
            r3a.append(100.0 * float(np.mean((p3a[M_3all] >= 0.5) == (T_3all[M_3all] >= 0.5))))
            r3d.append(_ev_exact(net, m_3e))
            p40, d40, sp40 = _eval_fixed_point(net, X_3dec, np.random.SeedSequence([s, 51]))
            r3d40.append(100.0 * float(np.mean(np.all((p40 >= 0.5) == (T_3dec >= 0.5), axis=1))))
            d40s.append(d40)
            sp40s.append(sp40)
            fb0s.append(float(st["fb_zero_pct"]))
            fbns.append(float(st["fb_neg"]))
            fbss.append(float(st["fb_self"]))
            fbas.append(float(st["fb_mean_abs"]))
        print(
            f"  {name} | 1bit:{fmt_ms(r1)}% | 2hop:{fmt_ms(r2)}% | 3bit_all:{fmt_ms(r3a)}% "
            f"| 3dec_ex:{fmt_ms(r3d)}% | @40:{fmt_ms(r3d40)}% | Δ@40:{fmt_ms(d40s,6,4)} | Sp@40:{fmt_ms(sp40s,6,4)} "
            f"| fb0:{np.mean(fb0s):4.1f}% | neg:{np.mean(fbns):4.1f} | self:{np.mean(fbss):4.1f} "
            f"| |Wfb|:{np.mean(fbas):.3f} | {time.perf_counter()-ts:5.1f}s"
        )
        if ref_3a is None or ref_3d is None:
            ref_3a, ref_3d = r3a, r3d
        else:
            print(f"    └─ vs std 3bit_all: {fmt_paired_diff(r3a, ref_3a, dec=2, unit='pt', higher_is_better=True)}")
            print(f"    └─ vs std 3dec_ex : {fmt_paired_diff(r3d, ref_3d, dec=2, unit='pt', higher_is_better=True)}")


def _run_fb_m2(seeds: list[int]) -> None:
    X_tr, T_tr, X_te, T_te = make_kinematics_m2()
    total_h, epochs = 128, 300
    print(f"\n[fb_m2 | M2 連続運動学回帰 W_fb アブレーション (H={total_h}, B=4, T=3, {epochs}ep, lr=16.0)]")

    bf_mae, bf_r2 = [], []
    ts = time.perf_counter()
    for s in seeds:
        net = _build_pf_fb_ablation(2, 4, total_h, feedback=False, n_steps=3, lr=16.0, seed=s)
        net.fit(X_tr, T_tr, epochs=epochs, batch_size=4, shuffle=True, tol=0.0, seed=s)
        _audit_fb_stats(net)
        p = net.predict(X_te)
        bf_mae.append(float(np.mean(np.abs(T_te - p))))
        bf_r2.append(r2_score(T_te, p))
    print(f"  fb=F         | MAE:{fmt_ms(bf_mae,6,4)} | R2:{fmt_ms(bf_r2,6,3)} | {time.perf_counter()-ts:5.1f}s")

    ref_mae: list[float] | None = None
    for name, kw in FB_VARIANTS:
        maes, r2s, fb0s, fbns, fbss, fbas = [], [], [], [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net = _build_pf_fb_ablation(2, 4, total_h, feedback=True, n_steps=3, lr=16.0, seed=s, **kw)
            net.fit(X_tr, T_tr, epochs=epochs, batch_size=4, shuffle=True, tol=0.0, seed=s)
            st = _audit_fb_stats(net, allow_self_loop=bool(kw["allow_self_loop"]), signed_fb=bool(kw["signed_fb"]))
            p = net.predict(X_te)
            maes.append(float(np.mean(np.abs(T_te - p))))
            r2s.append(r2_score(T_te, p))
            fb0s.append(float(st["fb_zero_pct"]))
            fbns.append(float(st["fb_neg"]))
            fbss.append(float(st["fb_self"]))
            fbas.append(float(st["fb_mean_abs"]))
        print(
            f"  {name} | MAE:{fmt_ms(maes,6,4)} | R2:{fmt_ms(r2s,6,3)} "
            f"| fb0:{np.mean(fb0s):4.1f}% | neg:{np.mean(fbns):4.1f} | self:{np.mean(fbss):4.1f} "
            f"| |Wfb|:{np.mean(fbas):.3f} | {time.perf_counter()-ts:5.1f}s"
        )
        if ref_mae is None:
            ref_mae = maes
        else:
            print(f"    └─ vs std MAE: {fmt_paired_diff(maes, ref_mae, dec=4, unit='', higher_is_better=False)}")


ALL_TASKS = ("l2_ltd", "freeze_a1b", "freeze_vis", "wx_signed", "fb_a1b", "fb_c1", "fb_m2")


def main() -> None:
    parser = argparse.ArgumentParser(description="PF-EDLA 設計原理アブレーション集約スクリプト")
    parser.add_argument("--n-seeds", type=int, default=10, help="シード数 (既定: 10)")
    parser.add_argument("--tasks", nargs="+", choices=list(ALL_TASKS), default=list(ALL_TASKS))
    parser.add_argument("--log-file", type=str, default=None, help="ログ保存先")
    parser.add_argument("--no-save-log", action="store_true", help="ログファイル保存をスキップ")
    args = parser.parse_args()

    seeds = list(range(1, args.n_seeds + 1))
    with tee_log("ablations", args.n_seeds, log_file=args.log_file, no_save_log=args.no_save_log):
        t0 = time.perf_counter()
        print("=" * 124)
        print(f"PF-EDLA 設計原理アブレーション | seeds={len(seeds)} | SD=ddof=0 | p=exact sign-flip (n<=14, 最小両側 p=2/2^n)")
        print("=" * 124)
        tasks = set(args.tasks)
        if "l2_ltd" in tasks:
            _run_l2_ltd(seeds)
        if "freeze_a1b" in tasks:
            _run_freeze_a1b(seeds)
        if "freeze_vis" in tasks:
            _run_freeze_vis(seeds)
        if "wx_signed" in tasks:
            _run_wx_signed(seeds)
        if "fb_a1b" in tasks:
            _run_fb_a1b(seeds)
        if "fb_c1" in tasks:
            _run_fb_c1(seeds)
        if "fb_m2" in tasks:
            _run_fb_m2(seeds)
        print("\n" + "=" * 124)
        print(f"完了 (合計所要時間: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()