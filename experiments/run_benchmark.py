"""
PF-EDLA 標準モデル総合ベンチマーク (Sec 0〜6)

セクション構成:
  0) 構造不変条件 (ExtV / DaleV / SelfV) & 容量監査 (Weights / ActiveW / EffDOF)
  1) 多出力論理・階層・連鎖 (fb=T vs fb=F vs Opt-BP; 中間教師有無を明記)
  2) 反復制約充足・固定点収束 (D1a DAG鎖 + C1 [8,4,3] 2D積符号・Opt-BP下限・Spread@40・対応あり検定)
  3) 連続値回帰 & 条件付き補完 (M2; fb=T/F・Opt-BP cos減衰・T1/T3別MAE・未知マスク・T=3統一)
  4) 視覚表現学習 & 高次元少数正例限界 (8x8 Digits + Linear B=1 / 28x28=784 + M/M0 蓄積倍率)
  5) 属性クランプ補完 A-2/C2 (H=104 フェア比較; 標準 / Aug50% / PC50%・Hard(.55)・PM)
  6) 継続学習 (Domain-IL rot90 / Class-IL K1a [推論時IDなし10クラス] + fb=F + Opt-BP L2 / K1b P_T1)

実行例 (リポジトリルートから):
  python -m experiments.run_benchmark --n-seeds 1 --no-save-log  # スモーク確認
  python -m experiments.run_benchmark --n-seeds 10               # 本番実行 (logs/benchmark_n10.log)
  python -m experiments.run_benchmark --sections 0 2 3           # 指定セクションのみ
"""
from __future__ import annotations

import argparse
import time
import numpy as np

from experiments.baselines import LinearClassifier, OptimizedBP
from experiments.datasets import (
    digits_attrs,
    domain_shift_rot90,
    make_cycle_product_code,
    make_digits,
    make_digits_28x28,
    make_kinematics_m2,
    make_logic_benchmarks,
)
from experiments.utils import audit_checked, fmt_ms, fmt_paired_diff, r2_score, tee_log
from parallel_feedback_ed import ParallelFeedbackED, ParallelFeedbackEDConfig


def build_pf(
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
    return ParallelFeedbackED(
        n_inputs,
        n_outputs,
        total_hidden // n_outputs,
        feedback=feedback,
        cfg=ParallelFeedbackEDConfig(lr=lr, n_steps=n_steps, mp_alpha=mp_alpha, seed=seed),
    )


def weight_growth_pf(net: ParallelFeedbackED) -> float:
    """外部入力 W_x 相補ペア蓄積量 M=(W+ + |W-|) 総和の初期値比 (M/M0) を返す。"""
    m_now = net.layer1.W_x[:, :, 0::2] - net.layer1.W_x[:, :, 1::2]
    return float(np.sum(m_now) / np.sum(net.layer1._M0_x))


def train_c1_product_code(net: ParallelFeedbackED, C_code: np.ndarray, seed: int, epochs: int = 250) -> None:
    """C1 [8,4,3] 2D 積符号の共通訓練ループ (16 符号語 × ランダム 1bit 消去 / epoch)。"""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 61]))
    for _ in range(epochs):
        for idx in rng.permutation(len(C_code)):
            x_in = C_code[idx].copy()
            x_in[rng.integers(0, C_code.shape[1])] = 0.5
            net.train_step(x_in, C_code[idx])


def run_sec0_audit(include_bp: bool) -> float:
    ts = time.perf_counter()
    print("\n--- 0) 構造不変条件 (ExtV / DaleV / SelfV) & 容量監査 ---")
    for n_in, dim_tag in [(64, "64->10"), (784, "784->10")]:
        bp_ref = OptimizedBP(n_in, 10, 240, act="tanh", lr=0.01, seed=1)
        for total_h, budget_tag in [(80, "Compact"), (240, "Iso    ")]:
            for fb in (True, False):
                fb_tag = "fb=T" if fb else "fb=F"
                label = f"PF-EDLA    {budget_tag} ({dim_tag}, H={total_h}, {fb_tag})"
                net = build_pf(n_in, 10, total_h, feedback=fb, seed=1)
                a = audit_checked(net, label)
                if fb and total_h == 240:
                    assert int(a["effective_dof"]) == bp_ref.count_params()
                print(
                    f"  {a['name']:<42} | Ext:{a['external_dale_violations']} "
                    f"Dale:{a['internal_dale_violations']} Self:{a['self_loop_violations']} | H:{a['total_hidden']:3d} "
                    f"| Weights:{a['total_weights']:6d} | ActiveW:{a['active_weights']:6d} "
                    f"| EffDOF:{a['effective_dof']:6d}"
                )
        if include_bp:
            lin_ref = LinearClassifier(n_in, 10, lr=0.01, seed=1)
            print(f"  {'Opt-BP':<10} Iso     ({dim_tag}, H=240, FF  ) | Params:{bp_ref.count_params():6d}")
            print(f"  {'Linear':<10} None    ({dim_tag}, H=  0, FF  ) | Params:{lin_ref.count_params():6d}")
    return time.perf_counter() - ts


def run_sec1_logic(seeds: list[int], include_bp: bool) -> float:
    pf_time = 0.0
    benches = make_logic_benchmarks()
    tasks = [
        ("3論理 [XOR,AND,OR] (H=48, T=3)", *benches["3logic"], 48, 3, 300, 0.05),
        ("4bit階層パリティ [中間教師あり] (H=48, T=3)", *benches["4par"], 48, 3, 500, 0.05),
        ("A2 共有潜在h6 [中間教師なし] (H=144, T=3)", *benches["a2"], 144, 3, 600, 0.05),
        ("A-1b 6bit 4ホップ連鎖 [中間教師あり] (H=120, T=5)", *benches["chain6"], 120, 5, 400, 0.05),
    ]

    print("\n--- 1) 多出力論理・階層・連鎖 (Online B=1, tol=0.05統一, fb=T vs fb=F vs Opt-BP) ---")
    for name, X, T, total_h, steps, max_ep, tol in tasks:
        print(f"  [{name}]")
        for fb in (True, False):
            tag = f"PF-EDLA    ({'fb=T' if fb else 'fb=F'})"
            ex, ceps, l1s = [], [], []
            ts = time.perf_counter()
            for s in seeds:
                net = build_pf(X.shape[1], T.shape[1], total_h, feedback=fb, n_steps=steps, seed=s)
                net.fit(X, T, epochs=max_ep, batch_size=1, shuffle=False, tol=tol, seed=s)
                audit_checked(net, f"{name} {tag}")
                p = net.predict(X)
                ex.append(100.0 * float(np.all((p >= 0.5) == (T >= 0.5))))
                l1s.append(float(np.mean(np.sum(np.abs(T - p), axis=1))))
                ceps.append(net.converged_epoch_ if net.converged_epoch_ is not None else max_ep + 1)
            dt = time.perf_counter() - ts
            pf_time += dt
            med = float(np.median(ceps))
            med_s = f"{med:5.1f}" if med <= max_ep else f">{max_ep:4d}"
            pass_cnt = sum(1 for v in ex if v > 50.0)
            print(
                f"    {tag:<18} | Exact:{fmt_ms(ex)}% ({pass_cnt:2d}/{len(seeds)}) "
                f"| L1:{fmt_ms(l1s, 6, 4)} | MedEp:{med_s} | {dt:5.2f}s"
            )
        if include_bp:
            ex, ceps, l1s = [], [], []
            ts = time.perf_counter()
            for s in seeds:
                net_bp = OptimizedBP(X.shape[1], T.shape[1], total_h, act="tanh", lr=0.01, seed=s)
                net_bp.fit(X, T, epochs=max_ep, batch_size=1, shuffle=False, tol=tol, seed=s)
                p = net_bp.predict(X)
                ex.append(100.0 * float(np.all((p >= 0.5) == (T >= 0.5))))
                l1s.append(float(np.mean(np.sum(np.abs(T - p), axis=1))))
                ceps.append(net_bp.converged_epoch_ if net_bp.converged_epoch_ is not None else max_ep + 1)
            dt = time.perf_counter() - ts
            med = float(np.median(ceps))
            med_s = f"{med:5.1f}" if med <= max_ep else f">{max_ep:4d}"
            pass_cnt = sum(1 for v in ex if v > 50.0)
            print(
                f"    {'Opt-BP':<10} (FF  ) | Exact:{fmt_ms(ex)}% ({pass_cnt:2d}/{len(seeds)}) "
                f"| L1:{fmt_ms(l1s, 6, 4)} | MedEp:{med_s} | {dt:5.2f}s"
            )
    return pf_time


def run_sec2_fixed_point(seeds: list[int], include_bp: bool) -> float:
    pf_time = 0.0
    X6, T_chain6 = make_logic_benchmarks()["chain6"]
    test_steps = [1, 3, 5, 10, 20, 40]

    print("\n--- 2) 反復制約充足 & 固定点収束 (BPTTなし) ---")
    print("  [2a. D1a DAG鎖外挿 (A-1b, T_train=5 -> T_test=1..40, tol=0.02, H=120)]")
    for rand_iy, mode_tag in [(False, "標準 (init_y=0)     "), (True, "rand_init_y=True    ")]:
        label = f"PF-EDLA    {mode_tag}"
        accs = {t: [] for t in test_steps}
        accs_rand, d40, sp40 = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net = build_pf(6, 5, 120, feedback=True, n_steps=5, seed=s)
            net.fit(X6, T_chain6, epochs=400, batch_size=1, shuffle=False, tol=0.02, seed=s, random_init_y=rand_iy)
            audit_checked(net, label)
            for t in test_steps:
                p = net.predict(X6, n_steps=t)
                accs[t].append(100.0 * float(np.mean(np.all((p >= 0.5) == (T_chain6 >= 0.5), axis=1))))
            p39 = net.predict(X6, n_steps=39)
            p40 = net.predict(X6, n_steps=40)
            ry0 = np.random.default_rng(np.random.SeedSequence([s, 50])).uniform(0.0, 1.0, size=T_chain6.shape)
            pr = net.predict(X6, n_steps=40, init_y=ry0)
            d40.append(float(np.mean(np.abs(p40 - p39))))
            sp40.append(float(np.mean(np.abs(p40 - pr))))
            accs_rand.append(100.0 * float(np.mean(np.all((pr >= 0.5) == (T_chain6 >= 0.5), axis=1))))
        dt = time.perf_counter() - ts
        pf_time += dt
        step_str = " ".join(f"T={t}:{fmt_ms(accs[t])}%" for t in test_steps)
        print(
            f"    {label:<32} | {step_str} | rand@40:{fmt_ms(accs_rand)}% "
            f"| Δ@40={fmt_ms(d40, 6, 4)} | Spread@40={fmt_ms(sp40, 6, 4)} | {dt:5.2f}s"
        )

    C_code, m_1b, m_2h, m_3e = make_cycle_product_code()
    X_3e = np.concatenate([np.where(m[None, :], 0.5, C_code) for m in m_3e], axis=0)
    T_3e = np.tile(C_code, (len(m_3e), 1))
    c1_steps = [1, 3, 5, 10, 20, 40]

    print("  [2b. C1 [8,4,3] 2D積符号 (1bit消去=0.5で250ep×16符号語=4000更新 -> 1/2/3bit復号 & 循環固定点, H=256)]")
    res_r3: dict[bool, list[float]] = {}
    for fb in (False, True):
        tag = f"PF-EDLA    ({'fb=T' if fb else 'fb=F'})"
        r1, r2, r3 = [], [], []
        r3_steps = {t: [] for t in c1_steps}
        fp_rand40, fp_d40, fp_sp40 = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net = build_pf(8, 8, 256, feedback=fb, seed=s)
            train_c1_product_code(net, C_code, seed=s, epochs=250)
            audit_checked(net, tag)

            def _ev(ml: list[np.ndarray]) -> float:
                return 100.0 * float(
                    np.mean([np.mean(np.all((net.predict(np.where(m[None, :], 0.5, C_code)) >= 0.5) == (C_code >= 0.5), axis=1)) for m in ml])
                )

            r1.append(_ev(m_1b))
            r2.append(_ev(m_2h))
            r3.append(_ev(m_3e))
            if fb:
                for t in c1_steps:
                    pt = net.predict(X_3e, n_steps=t)
                    r3_steps[t].append(100.0 * float(np.mean(np.all((pt >= 0.5) == (T_3e >= 0.5), axis=1))))
                p39 = net.predict(X_3e, n_steps=39)
                p40 = net.predict(X_3e, n_steps=40)
                ry0 = np.random.default_rng(np.random.SeedSequence([s, 51])).uniform(0.0, 1.0, size=T_3e.shape)
                pr40 = net.predict(X_3e, n_steps=40, init_y=ry0)
                fp_rand40.append(100.0 * float(np.mean(np.all((pr40 >= 0.5) == (T_3e >= 0.5), axis=1))))
                fp_d40.append(float(np.mean(np.abs(p40 - p39))))
                fp_sp40.append(float(np.mean(np.abs(p40 - pr40))))
        dt = time.perf_counter() - ts
        pf_time += dt
        res_r3[fb] = r3
        print(f"    {tag:<18} | 1bit:{fmt_ms(r1)}% | 2hop:{fmt_ms(r2)}% | 3bit:{fmt_ms(r3)}% | {dt:5.2f}s")
        if fb:
            st_str = " ".join(f"T={t}:{fmt_ms(r3_steps[t])}%" for t in c1_steps)
            print(
                f"      └─ 3bit推移 | {st_str} | rand@40:{fmt_ms(fp_rand40)}% "
                f"| Δ@40={fmt_ms(fp_d40, 6, 4)} | Spread@40={fmt_ms(fp_sp40, 6, 4)}"
            )
    print(f"      └─ 3bit対応あり検定 (fb=T - fb=F) | {fmt_paired_diff(res_r3[True], res_r3[False])}")

    if include_bp:
        r1, r2, r3 = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net_bp = OptimizedBP(8, 8, 256, act="tanh", lr=0.01, seed=s)
            rng = np.random.default_rng(np.random.SeedSequence([s, 61]))
            for _ in range(250):
                for idx in rng.permutation(len(C_code)):
                    x_in = C_code[idx].copy()
                    x_in[rng.integers(0, 8)] = 0.5
                    net_bp.fit(x_in[None, :], C_code[idx : idx + 1], epochs=1, batch_size=1, shuffle=False, seed=s)
            for acc_l, ml in [(r1, m_1b), (r2, m_2h), (r3, m_3e)]:
                acc_l.append(
                    100.0
                    * float(np.mean([np.mean(np.all((net_bp.predict(np.where(m[None, :], 0.5, C_code)) >= 0.5) == (C_code >= 0.5), axis=1)) for m in ml]))
                )
        print(f"    {'Opt-BP':<10} (FF  ) | 1bit:{fmt_ms(r1)}% | 2hop:{fmt_ms(r2)}% | 3bit:{fmt_ms(r3)}% | {time.perf_counter() - ts:5.2f}s")
    return pf_time


def run_sec3_m2(seeds: list[int], include_bp: bool) -> float:
    pf_time = 0.0
    X_ktr, T_ktr, X_kte, T_kte = make_kinematics_m2()
    X_miss = X_kte.copy()
    X_miss[:, 1] = 0.5
    m_seen = np.array([True, False, True, False])    # x, r クランプ -> y(T1), cosθ2(T3) 推定
    m_unseen = np.array([False, True, True, False])  # y, r クランプ -> x(T0), cosθ2(T3) 推定

    print("\n--- 3) M2 連続運動学回帰 & 条件付き欠損補完 (H=128, 全評価 T=3 統一, T3=T2^2) ---")
    maes_t, r2s_t = [], []
    std_f1, std_c1, std_f3, std_c3, std_fm, std_cm = [], [], [], [], [], []
    pc_cln, pc_f1, pc_c1, pc_f3, pc_c3, pc_fm, pc_cm = [], [], [], [], [], [], []
    un_f0, un_c0, un_f3, un_c3, un_fm, un_cm = [], [], [], [], [], []
    ts = time.perf_counter()
    for s in seeds:
        nk = build_pf(2, 4, 128, feedback=True, n_steps=3, seed=s)
        nk.fit(X_ktr, T_ktr, epochs=300, batch_size=4, seed=s)
        audit_checked(nk, "PF-EDLA M2")
        pk = nk.predict(X_kte)
        maes_t.append(float(np.mean(np.abs(T_kte - pk))))
        r2s_t.append(r2_score(T_kte, pk))

        pf = nk.predict(X_miss)
        pc = nk.predict(X_miss, clamp_mask=m_seen, clamp_vals=T_kte)
        std_f1.append(float(np.mean(np.abs(T_kte[:, 1] - pf[:, 1]))))
        std_c1.append(float(np.mean(np.abs(T_kte[:, 1] - pc[:, 1]))))
        std_f3.append(float(np.mean(np.abs(T_kte[:, 3] - pf[:, 3]))))
        std_c3.append(float(np.mean(np.abs(T_kte[:, 3] - pc[:, 3]))))
        std_fm.append(float(np.mean(np.abs(T_kte[:, [1, 3]] - pf[:, [1, 3]]))))
        std_cm.append(float(np.mean(np.abs(T_kte[:, [1, 3]] - pc[:, [1, 3]]))))

        nk_pc = build_pf(2, 4, 128, feedback=True, n_steps=3, seed=s)
        rng_o = np.random.default_rng(np.random.SeedSequence([s, 20]))
        rng_pc = np.random.default_rng(np.random.SeedSequence([s, 96]))
        for _ in range(300):
            order = rng_o.permutation(len(X_ktr))
            for st in range(0, len(X_ktr), 4):
                idx = order[st : st + 4]
                xb, tb = X_ktr[idx], T_ktr[idx]
                if rng_pc.random() < 0.5:
                    xb_m = xb.copy()
                    xb_m[:, 1] = 0.5
                    nk_pc.train_batch(xb_m, tb, clamp_mask=m_seen, clamp_vals=tb)
                else:
                    nk_pc.train_batch(xb, tb)
        audit_checked(nk_pc, "PF-EDLA M2 PC50%")
        pc_cln.append(float(np.mean(np.abs(T_kte - nk_pc.predict(X_kte)))))
        p_pf = nk_pc.predict(X_miss)
        p_pc = nk_pc.predict(X_miss, clamp_mask=m_seen, clamp_vals=T_kte)
        pc_f1.append(float(np.mean(np.abs(T_kte[:, 1] - p_pf[:, 1]))))
        pc_c1.append(float(np.mean(np.abs(T_kte[:, 1] - p_pc[:, 1]))))
        pc_f3.append(float(np.mean(np.abs(T_kte[:, 3] - p_pf[:, 3]))))
        pc_c3.append(float(np.mean(np.abs(T_kte[:, 3] - p_pc[:, 3]))))
        pc_fm.append(float(np.mean(np.abs(T_kte[:, [1, 3]] - p_pf[:, [1, 3]]))))
        pc_cm.append(float(np.mean(np.abs(T_kte[:, [1, 3]] - p_pc[:, [1, 3]]))))

        p_un = nk_pc.predict(X_miss, clamp_mask=m_unseen, clamp_vals=T_kte)
        un_f0.append(float(np.mean(np.abs(T_kte[:, 0] - p_pf[:, 0]))))
        un_c0.append(float(np.mean(np.abs(T_kte[:, 0] - p_un[:, 0]))))
        un_f3.append(float(np.mean(np.abs(T_kte[:, 3] - p_pf[:, 3]))))
        un_c3.append(float(np.mean(np.abs(T_kte[:, 3] - p_un[:, 3]))))
        un_fm.append(float(np.mean(np.abs(T_kte[:, [0, 3]] - p_pf[:, [0, 3]]))))
        un_cm.append(float(np.mean(np.abs(T_kte[:, [0, 3]] - p_un[:, [0, 3]]))))
    dt = time.perf_counter() - ts
    pf_time += dt
    print(f"  PF-EDLA    (fb=T, B=4) | MAE:{fmt_ms(maes_t, 6, 4)} | R2:{fmt_ms(r2s_t, 5, 3)} | {dt:5.2f}s")
    print(
        f"    ├─ 標準 既知[T,F,T,F] | T1(y): {fmt_ms(std_f1,6,4)}->{fmt_ms(std_c1,6,4)} "
        f"| T3(cosθ2): {fmt_ms(std_f3,6,4)}->{fmt_ms(std_c3,6,4)} | 合算: {fmt_ms(std_fm,6,4)}->{fmt_ms(std_cm,6,4)}"
    )
    print(
        f"    ├─ PC50 既知[T,F,T,F] | Clean:{fmt_ms(pc_cln,6,4)} | T1(y): {fmt_ms(pc_f1,6,4)}->{fmt_ms(pc_c1,6,4)} "
        f"| T3(cosθ2): {fmt_ms(pc_f3,6,4)}->{fmt_ms(pc_c3,6,4)} | 合算: {fmt_ms(pc_fm,6,4)}->{fmt_ms(pc_cm,6,4)}"
    )
    print(
        f"    └─ PC50 未知[F,T,T,F] | T0(x): {fmt_ms(un_f0,6,4)}->{fmt_ms(un_c0,6,4)} "
        f"| T3(cosθ2): {fmt_ms(un_f3,6,4)}->{fmt_ms(un_c3,6,4)} | 合算: {fmt_ms(un_fm,6,4)}->{fmt_ms(un_cm,6,4)}"
    )

    maes_f, r2s_f = [], []
    ts_f = time.perf_counter()
    for s in seeds:
        nk_f = build_pf(2, 4, 128, feedback=False, n_steps=3, seed=s)
        nk_f.fit(X_ktr, T_ktr, epochs=300, batch_size=4, seed=s)
        audit_checked(nk_f, "PF-EDLA M2 fb=F")
        pk_f = nk_f.predict(X_kte)
        maes_f.append(float(np.mean(np.abs(T_kte - pk_f))))
        r2s_f.append(r2_score(T_kte, pk_f))
    dt_f = time.perf_counter() - ts_f
    pf_time += dt_f
    print(f"  PF-EDLA    (fb=F, B=4) | MAE:{fmt_ms(maes_f, 6, 4)} | R2:{fmt_ms(r2s_f, 5, 3)} | {dt_f:5.2f}s")
    print(f"    └─ MAE対応あり検定 (fb=T - fb=F) | {fmt_paired_diff(maes_t, maes_f, dec=4, unit='', higher_is_better=False)}")

    maes_b1, r2s_b1 = [], []
    ts_b1 = time.perf_counter()
    for s in seeds:
        nk1 = build_pf(2, 4, 128, feedback=True, n_steps=3, seed=s)
        nk1.fit(X_ktr, T_ktr, epochs=300, batch_size=1, seed=s)
        audit_checked(nk1, "PF-EDLA M2 B=1")
        pk1 = nk1.predict(X_kte)
        maes_b1.append(float(np.mean(np.abs(T_kte - pk1))))
        r2s_b1.append(r2_score(T_kte, pk1))
    dt_b1 = time.perf_counter() - ts_b1
    pf_time += dt_b1
    print(f"  PF-EDLA    (fb=T, B=1) | MAE:{fmt_ms(maes_b1, 6, 4)} | R2:{fmt_ms(r2s_b1, 5, 3)} | {dt_b1:5.2f}s")

    if include_bp:
        for tag, lr0, lr_min in [("lr=0.02定数", 0.02, None), ("lr=0.01->5e-4 cos", 0.01, 5e-4)]:
            maes_bp, r2s_bp = [], []
            ts = time.perf_counter()
            for s in seeds:
                nbp = OptimizedBP(2, 4, 128, act="tanh", lr=lr0, lr_min=lr_min, seed=s)
                nbp.fit(X_ktr, T_ktr, epochs=300, batch_size=4, seed=s)
                pk = nbp.predict(X_kte)
                maes_bp.append(float(np.mean(np.abs(T_kte - pk))))
                r2s_bp.append(r2_score(T_kte, pk))
            print(f"  {'Opt-BP':<10} ({tag:<17}) | MAE:{fmt_ms(maes_bp, 6, 4)} | R2:{fmt_ms(r2s_bp, 5, 3)} | {time.perf_counter() - ts:5.2f}s")
    return pf_time


def run_sec4_digits(seeds: list[int], include_bp: bool) -> float:
    pf_time = 0.0
    X_dtr, T_dtr, X_dte, T_dte = make_digits(100, 100, 0.35, 123)
    te_lbl = np.argmax(T_dte, axis=1)

    print("\n--- 4) 視覚表現学習 & 高次元・少数正例限界 (noise=0.35) ---")
    print("  [4a. 8x8 合成 Digits (n=100/100, 左右±1pxシフト, 150ep)]")
    for total_h, b_tag in [(80, "Compact"), (240, "Iso    ")]:
        for fb in (True, False):
            fb_tag = "fb=T" if fb else "fb=F"
            acc_b4, acc_b1 = [], []
            ts = time.perf_counter()
            for s in seeds:
                nd4 = build_pf(64, 10, total_h, feedback=fb, seed=s)
                nd4.fit(X_dtr, T_dtr, epochs=150, batch_size=4, seed=s)
                audit_checked(nd4, f"PF-EDLA 8x8 H={total_h} {fb_tag} B4")
                acc_b4.append(100.0 * float(np.mean(np.argmax(nd4.predict(X_dte), axis=1) == te_lbl)))

                nd1 = build_pf(64, 10, total_h, feedback=fb, seed=s)
                nd1.fit(X_dtr, T_dtr, epochs=150, batch_size=1, seed=s)
                audit_checked(nd1, f"PF-EDLA 8x8 H={total_h} {fb_tag} B1")
                acc_b1.append(100.0 * float(np.mean(np.argmax(nd1.predict(X_dte), axis=1) == te_lbl)))
            dt = time.perf_counter() - ts
            pf_time += dt
            print(f"    PF-EDLA    {b_tag}(H={total_h:3d}, {fb_tag}) | B4:{fmt_ms(acc_b4)}% | B1:{fmt_ms(acc_b1)}% | {dt:5.2f}s")
    if include_bp:
        bp4, lin4, lin1 = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            nbp = OptimizedBP(64, 10, 240, act="tanh", lr=0.01, seed=s)
            nbp.fit(X_dtr, T_dtr, epochs=150, batch_size=4, seed=s)
            bp4.append(100.0 * float(np.mean(np.argmax(nbp.predict(X_dte), axis=1) == te_lbl)))
        print(f"    {'Opt-BP':<10} Iso    (H=240, FF  ) | B4:{fmt_ms(bp4)}% | B1:   ---     | {time.perf_counter() - ts:5.2f}s")
        ts = time.perf_counter()
        for s in seeds:
            nl4 = LinearClassifier(64, 10, lr=0.01, seed=s)
            nl4.fit(X_dtr, T_dtr, epochs=150, batch_size=4, seed=s)
            lin4.append(100.0 * float(np.mean(np.argmax(nl4.predict(X_dte), axis=1) == te_lbl)))
            nl1 = LinearClassifier(64, 10, lr=0.01, seed=s)
            nl1.fit(X_dtr, T_dtr, epochs=150, batch_size=1, seed=s)
            lin1.append(100.0 * float(np.mean(np.argmax(nl1.predict(X_dte), axis=1) == te_lbl)))
        print(f"    {'Linear':<10} None   (H=  0, FF  ) | B4:{fmt_ms(lin4)}% | B1:{fmt_ms(lin1)}% | {time.perf_counter() - ts:5.2f}s")

    X_784tr, T_784tr, X_784te, T_784te = make_digits_28x28(100, 200, 0.35, 123)
    y_tr_lbl, y_te_lbl = np.argmax(T_784tr, axis=1), np.argmax(T_784te, axis=1)

    print("  [4b. 28x28=784 拡大シフト Digits (n=100/200, 2D±2px=25位置シフト, B=4, 100ep)]")
    for total_h, b_tag in [(80, "Compact"), (240, "Iso    ")]:
        for fb in (True, False):
            fb_tag = "fb=T" if fb else "fb=F"
            tr_a, te_a, grs = [], [], []
            w_cnt = act_cnt = 0
            ts = time.perf_counter()
            for s in seeds:
                net = build_pf(784, 10, total_h, feedback=fb, seed=s)
                net.fit(X_784tr, T_784tr, epochs=100, batch_size=4, seed=s)
                a = audit_checked(net, f"PF-EDLA 28x28 H={total_h} {fb_tag}")
                w_cnt, act_cnt = int(a["total_weights"]), int(a["active_weights"])
                tr_a.append(100.0 * float(np.mean(np.argmax(net.predict(X_784tr), axis=1) == y_tr_lbl)))
                te_a.append(100.0 * float(np.mean(np.argmax(net.predict(X_784te), axis=1) == y_te_lbl)))
                grs.append(weight_growth_pf(net))
            dt = time.perf_counter() - ts
            pf_time += dt
            print(
                f"    PF-EDLA    {b_tag}(H={total_h:3d}, {fb_tag}) (W={w_cnt:6d}/Act={act_cnt:6d}) "
                f"| Train:{fmt_ms(tr_a)}% | Test:{fmt_ms(te_a)}% | M/M0:{fmt_ms(grs, 4, 2)} | {dt:5.2f}s"
            )
    if include_bp:
        for label, is_lin in [("Opt-BP Iso    (H=240, FF  )", False), ("Linear None   (H=  0, FF  )", True)]:
            tr_a, te_a = [], []
            w_cnt = 0
            ts = time.perf_counter()
            for s in seeds:
                net_b = LinearClassifier(784, 10, lr=0.01, seed=s) if is_lin else OptimizedBP(784, 10, 240, act="tanh", lr=0.01, seed=s)
                w_cnt = net_b.count_params()
                net_b.fit(X_784tr, T_784tr, epochs=100, batch_size=4, seed=s)
                tr_a.append(100.0 * float(np.mean(np.argmax(net_b.predict(X_784tr), axis=1) == y_tr_lbl)))
                te_a.append(100.0 * float(np.mean(np.argmax(net_b.predict(X_784te), axis=1) == y_te_lbl)))
            print(f"    {label:<28} (P={w_cnt:6d}) | Train:{fmt_ms(tr_a)}% | Test:{fmt_ms(te_a)}% | {time.perf_counter() - ts:5.2f}s")
    return pf_time


def run_sec5_clamp_c2(seeds: list[int]) -> float:
    pf_time = 0.0
    X_ctr, T_ctr10, X_ccln, T_ccln10 = make_digits(100, 100, 0.22, 123)
    _, _, X_chrd, T_chrd10 = make_digits(100, 100, 0.55, 456)
    T_ctr = np.concatenate([T_ctr10, digits_attrs(T_ctr10)], axis=1)
    T_chrd = np.concatenate([T_chrd10, digits_attrs(T_chrd10)], axis=1)
    T_ccln = np.concatenate([T_ccln10, digits_attrs(T_ccln10)], axis=1)
    mask_attr = np.zeros(13, dtype=bool)
    mask_attr[10:] = True
    attr_lut = digits_attrs(np.eye(10, dtype=float))
    td_cln = np.argmax(T_ccln10, axis=1)
    td_hrd = np.argmax(T_chrd10, axis=1)

    print("\n--- 5) A-2/C2 属性クランプ補完 (H=104 フェア比較; 標準 vs Aug50% vs PC50%) ---")
    for mode_name in ("標準  ", "Aug50%", "PC50% "):
        cln = []
        h_fr, h_cl, h_pm = [], [], []
        o_fr, o_cl, o_pm = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            nc = build_pf(64, 13, 104, feedback=True, seed=s)
            if mode_name == "標準  ":
                nc.fit(X_ctr, T_ctr, epochs=150, batch_size=4, seed=s)
            else:
                use_clamp_tr = mode_name == "PC50% "
                rng_o = np.random.default_rng(np.random.SeedSequence([s, 20]))
                rng_a = np.random.default_rng(np.random.SeedSequence([s, 95]))
                for _ in range(150):
                    order = rng_o.permutation(len(X_ctr))
                    for st in range(0, len(X_ctr), 4):
                        idx = order[st : st + 4]
                        xb, tb = X_ctr[idx], T_ctr[idx]
                        if rng_a.random() < 0.5:
                            xb_m = xb.copy()
                            xb_m[rng_a.random(xb_m.shape) < 0.70] = 0.0
                            if use_clamp_tr:
                                nc.train_batch(xb_m, tb, clamp_mask=mask_attr, clamp_vals=tb)
                            else:
                                nc.train_batch(xb_m, tb)
                        else:
                            nc.train_batch(xb, tb)
            audit_checked(nc, f"PF-EDLA C2 {mode_name}")

            cln.append(100.0 * float(np.mean(np.argmax(nc.predict(X_ccln)[:, :10], axis=1) == td_cln)))

            pf_h = nc.predict(X_chrd)[:, :10]
            pc_h = nc.predict(X_chrd, clamp_mask=mask_attr, clamp_vals=T_chrd)[:, :10]
            cand_h = np.all(attr_lut[None, :, :] == T_chrd[:, None, 10:], axis=2)
            h_fr.append(100.0 * float(np.mean(np.argmax(pf_h, axis=1) == td_hrd)))
            h_cl.append(100.0 * float(np.mean(np.argmax(pc_h, axis=1) == td_hrd)))
            h_pm.append(100.0 * float(np.mean(np.argmax(np.where(cand_h, pf_h, -1.0), axis=1) == td_hrd)))

            X_occ = X_ccln.copy()
            X_occ[np.random.default_rng(np.random.SeedSequence([s, 91])).random(X_occ.shape) < 0.70] = 0.0
            pf_o = nc.predict(X_occ)[:, :10]
            pc_o = nc.predict(X_occ, clamp_mask=mask_attr, clamp_vals=T_ccln)[:, :10]
            cand_o = np.all(attr_lut[None, :, :] == T_ccln[:, None, 10:], axis=2)
            o_fr.append(100.0 * float(np.mean(np.argmax(pf_o, axis=1) == td_cln)))
            o_cl.append(100.0 * float(np.mean(np.argmax(pc_o, axis=1) == td_cln)))
            o_pm.append(100.0 * float(np.mean(np.argmax(np.where(cand_o, pf_o, -1.0), axis=1) == td_cln)))
        dt = time.perf_counter() - ts
        pf_time += dt
        print(
            f"  PF-EDLA    {mode_name} | Clean:{fmt_ms(cln)}% "
            f"| Hard(.55): {fmt_ms(h_fr)}%->{fmt_ms(h_cl)}% (PM:{fmt_ms(h_pm)}%) "
            f"| 70%遮蔽: {fmt_ms(o_fr)}%->{fmt_ms(o_cl)}% (PM:{fmt_ms(o_pm)}%) | {dt:5.2f}s"
        )
    return pf_time


def run_sec6_continual(seeds: list[int], include_bp: bool) -> float:
    pf_time = 0.0
    X_atr, T_atr, X_ate, T_ate = make_digits(100, 100, 0.15, 123)
    X_btr_r, T_btr, X_bte_r, T_bte = make_digits(100, 100, 0.15, 789)
    X_btr, X_bte = domain_shift_rot90(X_btr_r), domain_shift_rot90(X_bte_r)

    print("\n--- 6) 継続学習: Domain-IL (90°回転シフト) & Class-IL (0..4 -> 5..9, 推論時IDなし10クラス評価) ---")
    print("  [6a. Domain-IL (DomA -> DomB=90°回転, noise=0.15統一, 80ep)]")
    for total_h in (80, 240):
        for mp_alpha in (0.0, 1.0):
            ab, aa, ba = [], [], []
            ts = time.perf_counter()
            for s in seeds:
                net = build_pf(64, 10, total_h, feedback=True, mp_alpha=mp_alpha, seed=s)
                net.fit(X_atr, T_atr, epochs=80, batch_size=4, seed=s)
                ab.append(100.0 * float(np.mean(np.argmax(net.predict(X_ate), axis=1) == np.argmax(T_ate, axis=1))))
                net.fit(X_btr, T_btr, epochs=80, batch_size=4, seed=s + 1000)
                audit_checked(net, f"DomIL PF-EDLA H={total_h} α={mp_alpha}")
                aa.append(100.0 * float(np.mean(np.argmax(net.predict(X_ate), axis=1) == np.argmax(T_ate, axis=1))))
                ba.append(100.0 * float(np.mean(np.argmax(net.predict(X_bte), axis=1) == np.argmax(T_bte, axis=1))))
            dt = time.perf_counter() - ts
            pf_time += dt
            print(f"    PF-EDLA    (H={total_h:3d}, α={mp_alpha:.1f}) | DomA: {fmt_ms(ab)}% -> {fmt_ms(aa)}% | DomB: {fmt_ms(ba)}% | {dt:5.2f}s")
    if include_bp:
        ab, aa, ba = [], [], []
        ts = time.perf_counter()
        for s in seeds:
            net_bp = OptimizedBP(64, 10, 240, act="tanh", lr=0.01, seed=s)
            net_bp.fit(X_atr, T_atr, epochs=80, batch_size=4, seed=s)
            ab.append(100.0 * float(np.mean(np.argmax(net_bp.predict(X_ate), axis=1) == np.argmax(T_ate, axis=1))))
            net_bp.fit(X_btr, T_btr, epochs=80, batch_size=4, seed=s + 1000)
            aa.append(100.0 * float(np.mean(np.argmax(net_bp.predict(X_ate), axis=1) == np.argmax(T_ate, axis=1))))
            ba.append(100.0 * float(np.mean(np.argmax(net_bp.predict(X_bte), axis=1) == np.argmax(T_bte, axis=1))))
        print(f"    {'Opt-BP':<10} (H=240, L2=0) | DomA: {fmt_ms(ab)}% -> {fmt_ms(aa)}% | DomB: {fmt_ms(ba)}% | {time.perf_counter() - ts:5.2f}s")

    X_ktr2, T_ktr2, X_kte2, T_kte2 = make_digits(200, 100, 0.18, 123)
    tr_cls, te_cls = np.argmax(T_ktr2, axis=1), np.argmax(T_kte2, axis=1)
    tr_p1, tr_p2, te_p1 = (tr_cls < 5), (tr_cls >= 5), (te_cls < 5)
    te_p2 = ~te_p1
    T_k1a_1, T_k1a_2 = T_ktr2[tr_p1].copy(), T_ktr2[tr_p2].copy()
    T_k1a_1[:, 5:] = np.nan
    T_k1a_2[:, :5] = np.nan

    print("  [6b. Class-IL K1a (訓練時のみ旧クラスNaNマスク, 推論時はタスクIDなし全10クラスargmax)]")
    k1a_rows: list[tuple[str, bool, int, bool, float, float]] = [
        ("PF-EDLA    (H= 80, fb=T, α=0.0)", True, 80, True, 0.0, 0.0),
        ("PF-EDLA    (H= 80, fb=T, α=1.0)", True, 80, True, 1.0, 0.0),
        ("PF-EDLA    (H=240, fb=T, α=0.0)", True, 240, True, 0.0, 0.0),
        ("PF-EDLA    (H=240, fb=T, α=1.0)", True, 240, True, 1.0, 0.0),
        ("PF-EDLA    (H=240, fb=T, α=3.0)", True, 240, True, 3.0, 0.0),
        ("PF-EDLA    (H=240, fb=F, α=0.0)", True, 240, False, 0.0, 0.0),
    ]
    if include_bp:
        k1a_rows.append(("Opt-BP     (H=240, L2=0.0)", False, 240, False, 0.0, 0.0))
        k1a_rows.append(("Opt-BP     (H=240, L2=1e-3)", False, 240, False, 0.0, 1e-3))

    for label, is_pf, total_h, fb, mp_a, wd in k1a_rows:
        t1_pre, t1_post, t2_post, t_all = [], [], [], []
        ts = time.perf_counter()
        for s in seeds:
            if not is_pf:
                net_bp = OptimizedBP(64, 10, total_h, act="tanh", lr=0.01, weight_decay=wd, seed=s)
                net_bp.fit(X_ktr2[tr_p1], T_k1a_1, epochs=80, batch_size=4, seed=s)
                p_pre = net_bp.predict(X_kte2)
                t1_pre.append(100.0 * float(np.mean(np.argmax(p_pre[te_p1], axis=1) == te_cls[te_p1])))
                net_bp.fit(X_ktr2[tr_p2], T_k1a_2, epochs=80, batch_size=4, seed=s + 1000)
                p_post = net_bp.predict(X_kte2)
            else:
                net = build_pf(64, 10, total_h, feedback=fb, mp_alpha=mp_a, seed=s)
                net.fit(X_ktr2[tr_p1], T_k1a_1, epochs=80, batch_size=4, seed=s)
                p_pre = net.predict(X_kte2)
                t1_pre.append(100.0 * float(np.mean(np.argmax(p_pre[te_p1], axis=1) == te_cls[te_p1])))
                net.fit(X_ktr2[tr_p2], T_k1a_2, epochs=80, batch_size=4, seed=s + 1000)
                audit_checked(net, label)
                p_post = net.predict(X_kte2)
            t1_post.append(100.0 * float(np.mean(np.argmax(p_post[te_p1], axis=1) == te_cls[te_p1])))
            t2_post.append(100.0 * float(np.mean(np.argmax(p_post[te_p2], axis=1) == te_cls[te_p2])))
            t_all.append(100.0 * float(np.mean(np.argmax(p_post, axis=1) == te_cls)))
        dt = time.perf_counter() - ts
        if is_pf:
            pf_time += dt
        print(
            f"    {label:<32} | T1: {fmt_ms(t1_pre)}% -> {fmt_ms(t1_post)}% "
            f"| T2: {fmt_ms(t2_post)}% | All: {fmt_ms(t_all)}% | {dt:5.2f}s"
        )

    print("  [6c. Class-IL K1b (旧クラスへ0.0明示教示, H=240; P_T1はT1正解クラス平均予測確率)]")
    k1b_entries = [True, *([False] if include_bp else [])]
    for is_pf in k1b_entries:
        label = f"{'PF-EDLA' if is_pf else 'Opt-BP':<10} (H=240, 0.0教示)"
        t1_pre, t1_post, t2_post, t_all = [], [], [], []
        prob_pre, prob_post = [], []
        ts = time.perf_counter()
        for s in seeds:
            if not is_pf:
                net_b = OptimizedBP(64, 10, 240, act="tanh", lr=0.01, seed=s)
                net_b.fit(X_ktr2[tr_p1], T_ktr2[tr_p1], epochs=80, batch_size=4, seed=s)
                p_pre = net_b.predict(X_kte2)
                net_b.fit(X_ktr2[tr_p2], T_ktr2[tr_p2], epochs=80, batch_size=4, seed=s + 1000)
                p_post = net_b.predict(X_kte2)
            else:
                net = build_pf(64, 10, 240, feedback=True, mp_alpha=0.0, seed=s)
                net.fit(X_ktr2[tr_p1], T_ktr2[tr_p1], epochs=80, batch_size=4, seed=s)
                p_pre = net.predict(X_kte2)
                net.fit(X_ktr2[tr_p2], T_ktr2[tr_p2], epochs=80, batch_size=4, seed=s + 1000)
                audit_checked(net, label)
                p_post = net.predict(X_kte2)
            t1_pre.append(100.0 * float(np.mean(np.argmax(p_pre[te_p1], axis=1) == te_cls[te_p1])))
            t1_post.append(100.0 * float(np.mean(np.argmax(p_post[te_p1], axis=1) == te_cls[te_p1])))
            t2_post.append(100.0 * float(np.mean(np.argmax(p_post[te_p2], axis=1) == te_cls[te_p2])))
            t_all.append(100.0 * float(np.mean(np.argmax(p_post, axis=1) == te_cls)))
            prob_pre.append(float(np.mean(p_pre[te_p1, te_cls[te_p1]])))
            prob_post.append(float(np.mean(p_post[te_p1, te_cls[te_p1]])))
        dt = time.perf_counter() - ts
        if is_pf:
            pf_time += dt
        print(
            f"    {label:<25} | T1: {fmt_ms(t1_pre)}% -> {fmt_ms(t1_post)}% | T2: {fmt_ms(t2_post)}% "
            f"| All: {fmt_ms(t_all)}% | P_T1: {fmt_ms(prob_pre,5,3)}->{fmt_ms(prob_post,5,3)} | {dt:5.2f}s"
        )
    return pf_time


def main() -> None:
    parser = argparse.ArgumentParser(description="PF-EDLA 標準モデル総合ベンチマーク (Sec 0〜6)")
    parser.add_argument("--n-seeds", type=int, default=10, help="シード数 (既定: 10)")
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=["0", "1", "2", "3", "4", "5", "6"],
        default=["0", "1", "2", "3", "4", "5", "6"],
        help="実行セクション選択 (既定: 0〜6 すべて)",
    )
    parser.add_argument("--no-bp", action="store_true", help="Opt-BP / Linear ベースラインをスキップ")
    parser.add_argument("--log-file", type=str, default=None, help="ログ保存先")
    parser.add_argument("--no-save-log", action="store_true", help="ログファイル保存をスキップ")
    args = parser.parse_args()

    include_bp = not args.no_bp
    seeds = list(range(1, args.n_seeds + 1))

    with tee_log("benchmark", args.n_seeds, log_file=args.log_file, no_save_log=args.no_save_log):
        t_all = time.perf_counter()
        models_lbl = "PF-EDLA / Opt-BP / Linear" if include_bp else "PF-EDLA"
        print("=" * 124)
        print(
            f"PF-EDLA 総合ベンチマーク: {models_lbl} | init_gain=5.0, lr=16.0, "
            f"BCE勾配整合則(固定), seeds={len(seeds)} (合成データseed固定)"
        )
        print("統計規約: SD=ddof=0 | 対応あり検定=exact sign-flip (n<=14 全列挙, 最小両側 p=2/2^n)")
        print("=" * 124)

        pf_time_total = 0.0
        secs = set(args.sections)
        if "0" in secs:
            pf_time_total += run_sec0_audit(include_bp)
        if "1" in secs:
            pf_time_total += run_sec1_logic(seeds, include_bp)
        if "2" in secs:
            pf_time_total += run_sec2_fixed_point(seeds, include_bp)
        if "3" in secs:
            pf_time_total += run_sec3_m2(seeds, include_bp)
        if "4" in secs:
            pf_time_total += run_sec4_digits(seeds, include_bp)
        if "5" in secs:
            pf_time_total += run_sec5_clamp_c2(seeds)
        if "6" in secs:
            pf_time_total += run_sec6_continual(seeds, include_bp)

        print("\n" + "=" * 124)
        print(f"PF-EDLA 累計検証時間: {pf_time_total:.2f}s | 全工程完了 (合計所要時間: {time.perf_counter() - t_all:.1f} sec)")


if __name__ == "__main__":
    main()