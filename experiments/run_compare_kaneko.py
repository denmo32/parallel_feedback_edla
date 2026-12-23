"""
Kaneko (1999) 原典準拠ベースライン vs PF-EDLA 直接比較 + 対称スイープ (オンライン B=1 統一)

比較対象:
  - Kaneko f[10]=0: 単調 LTP (既定: u0=0.4, u1=1.0, beta=0.8, t_loop=2, weight_init=1.0)
  - Kaneko f[10]=1: 射影なし双方向更新 (weight_decrement=True, strict_nonzero_weight=True)
  - PF-EDLA (fb=F / fb=T): init_gain=5.0, BCE勾配整合則, 符号射影 LTP/LTD

対象タスク:
  - 3logic: 基礎論理 [XOR, AND, OR] (H=48, h=16/out, max_ep=300, tol=0.05)
  - a1b:    6bit 4ホップ連鎖 [中間教師あり] (H=120, h=24/out, max_ep=400, tol=0.05; 対称スイープ統合)
  - m2:     2リンク連続運動学回帰 (H=128, h=32/out, 300ep, B=1 統一; 下端スイープ統合)

実行例 (リポジトリルートから):
  python -m experiments.run_compare_kaneko --n-seeds 1 --no-save-log  # スモーク確認
  python -m experiments.run_compare_kaneko --n-seeds 10               # 本番実行 (logs/compare_kaneko_n10.log)
  python -m experiments.run_compare_kaneko --tasks a1b m2             # 指定タスクのみ
"""
from __future__ import annotations

import argparse
import time
import numpy as np

from experiments.datasets import make_kinematics_m2, make_logic_benchmarks
from experiments.utils import audit_checked, fmt_ms, r2_score, tee_log
from kaneko_ed import EDParams, KanekoEDMulti, Topology, audit_kaneko_multi
from parallel_feedback_ed import ParallelFeedbackED, ParallelFeedbackEDConfig


def _run_logic_task(
    name: str,
    X: np.ndarray,
    T: np.ndarray,
    h_per_out: int,
    pf_steps: int,
    max_ep: int,
    tol: float,
    seeds: list[int],
    kaneko_alphas_ltp: list[float],
    kaneko_alphas_bidir: list[float],
    pf_lrs: list[float],
    include_pf: bool,
) -> None:
    print(f"\n[{name} | h={h_per_out}/out, max_ep={max_ep}, tol={tol}, B=1, shuffle=False]")
    for wdec, mode_lbl, alphas in (
        (False, "f[10]=0 LTPのみ", kaneko_alphas_ltp),
        (True, "f[10]=1 射影なし", kaneko_alphas_bidir),
    ):
        for alpha in alphas:
            ex, ceps, l1s, dales, zeros, grs, hos = [], [], [], [], [], [], []
            ts = time.perf_counter()
            for s in seeds:
                params = EDParams(alpha=alpha, seed=s, topology=Topology(weight_decrement=wdec))
                net = KanekoEDMulti(X.shape[1], T.shape[1], h_per_out, params=params)
                net.fit(X, T, epochs=max_ep, shuffle=False, tol=tol, seed=s)
                a = audit_kaneko_multi(net)
                p = net.predict(X)
                ex.append(100.0 * float(np.all((p >= 0.5) == (T >= 0.5))))
                l1s.append(float(np.mean(np.sum(np.abs(T - p), axis=1))))
                ceps.append(net.converged_epoch_ if net.converged_epoch_ is not None else max_ep + 1)
                dales.append(float(a["dale_violations"]))
                zeros.append(float(a["zeroed_active_weights"]))
                grs.append(float(a["weight_growth_ratio"]))
                hos.append(float(a["ho_growth_ratio"]))
            dt = time.perf_counter() - ts
            med = float(np.median(ceps))
            med_s = f"{med:5.1f}" if med <= max_ep else f">{max_ep:4d}"
            pass_cnt = sum(1 for v in ex if v > 50.0)
            print(
                f"  Kaneko ({mode_lbl}) α={alpha:4.2f} | Exact:{fmt_ms(ex)}% ({pass_cnt:2d}/{len(seeds)}) "
                f"| L1:{fmt_ms(l1s,6,4)} | MedEp:{med_s} | DaleV:{np.mean(dales):5.1f} "
                f"| ZeroW:{np.mean(zeros):4.1f} | W/W0:{np.mean(grs):4.2f} | Who/W0:{np.mean(hos):5.2f} | {dt:5.2f}s"
            )

    if include_pf:
        for fb in (False, True):
            tag = "fb=T" if fb else "fb=F"
            for lr in pf_lrs:
                ex, ceps, l1s = [], [], []
                ts = time.perf_counter()
                for s in seeds:
                    net = ParallelFeedbackED(
                        X.shape[1], T.shape[1], h_per_out, feedback=fb,
                        cfg=ParallelFeedbackEDConfig(lr=lr, n_steps=pf_steps, seed=s),
                    )
                    net.fit(X, T, epochs=max_ep, batch_size=1, shuffle=False, tol=tol, seed=s)
                    audit_checked(net, f"{name} PF-EDLA {tag} lr={lr}")
                    p = net.predict(X)
                    ex.append(100.0 * float(np.all((p >= 0.5) == (T >= 0.5))))
                    l1s.append(float(np.mean(np.sum(np.abs(T - p), axis=1))))
                    ceps.append(net.converged_epoch_ if net.converged_epoch_ is not None else max_ep + 1)
                dt = time.perf_counter() - ts
                med = float(np.median(ceps))
                med_s = f"{med:5.1f}" if med <= max_ep else f">{max_ep:4d}"
                pass_cnt = sum(1 for v in ex if v > 50.0)
                print(
                    f"  PF-EDLA ({tag}, lr={lr:4.1f})       | Exact:{fmt_ms(ex)}% ({pass_cnt:2d}/{len(seeds)}) "
                    f"| L1:{fmt_ms(l1s,6,4)} | MedEp:{med_s} | DaleV:  0.0 | {dt:5.2f}s"
                )


def _run_m2(seeds: list[int], include_pf: bool) -> None:
    X_tr, T_tr, X_te, T_te = make_kinematics_m2()
    h_per_out = 32  # H=128
    epochs = 300
    print(f"\n[M2 連続運動学回帰 | h={h_per_out}/out (H=128), {epochs}ep, オンライン B=1 統一]")

    for wdec, mode_lbl, alphas in (
        (False, "f[10]=0 LTPのみ", [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80]),
        (True, "f[10]=1 射影なし", [0.05, 0.10, 0.20, 0.40, 0.80]),
    ):
        for alpha in alphas:
            maes, r2s, dales, zeros, grs, hos = [], [], [], [], [], []
            ts = time.perf_counter()
            for s in seeds:
                params = EDParams(alpha=alpha, seed=s, topology=Topology(weight_decrement=wdec))
                net = KanekoEDMulti(2, 4, h_per_out, params=params)
                net.fit(X_tr, T_tr, epochs=epochs, shuffle=True, tol=0.0, seed=s)
                a = audit_kaneko_multi(net)
                p = net.predict(X_te)
                maes.append(float(np.mean(np.abs(T_te - p))))
                r2s.append(r2_score(T_te, p))
                dales.append(float(a["dale_violations"]))
                zeros.append(float(a["zeroed_active_weights"]))
                grs.append(float(a["weight_growth_ratio"]))
                hos.append(float(a["ho_growth_ratio"]))
            dt = time.perf_counter() - ts
            print(
                f"  Kaneko ({mode_lbl}) α={alpha:5.3f} | MAE:{fmt_ms(maes,6,4)} | R2:{fmt_ms(r2s,6,3)} "
                f"| DaleV:{np.mean(dales):5.1f} | ZeroW:{np.mean(zeros):4.1f} "
                f"| W/W0:{np.mean(grs):5.2f} | Who/W0:{np.mean(hos):6.2f} | {dt:5.2f}s"
            )

    if include_pf:
        for fb in (False, True):
            tag = "fb=T" if fb else "fb=F"
            for lr in (4.0, 8.0, 16.0):
                maes, r2s = [], []
                ts = time.perf_counter()
                for s in seeds:
                    net = ParallelFeedbackED(
                        2, 4, h_per_out, feedback=fb,
                        cfg=ParallelFeedbackEDConfig(lr=lr, n_steps=3, seed=s),
                    )
                    net.fit(X_tr, T_tr, epochs=epochs, batch_size=1, shuffle=True, tol=0.0, seed=s)
                    audit_checked(net, f"M2 PF-EDLA {tag} lr={lr}")
                    p = net.predict(X_te)
                    maes.append(float(np.mean(np.abs(T_te - p))))
                    r2s.append(r2_score(T_te, p))
                dt = time.perf_counter() - ts
                print(
                    f"  PF-EDLA ({tag}, lr={lr:4.1f})       | MAE:{fmt_ms(maes,6,4)} | R2:{fmt_ms(r2s,6,3)} "
                    f"| DaleV:  0.0 | {dt:5.2f}s"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaneko (1999) 原典準拠 EDLA vs PF-EDLA 比較・対称スイープ")
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--tasks", nargs="+", choices=["3logic", "a1b", "m2"], default=["3logic", "a1b", "m2"])
    parser.add_argument("--skip-pf", action="store_true", help="PF-EDLA 実行をスキップ")
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--no-save-log", action="store_true")
    args = parser.parse_args()

    seeds = list(range(1, args.n_seeds + 1))
    with tee_log("compare_kaneko", args.n_seeds, log_file=args.log_file, no_save_log=args.no_save_log):
        t0 = time.perf_counter()
        print("=" * 124)
        print(f"Kaneko (1999) 原典準拠 EDLA (u0=0.4, u1=1.0, beta=0.8, t_loop=2) vs PF-EDLA | B=1, seeds={len(seeds)} | SD=ddof=0")
        print("=" * 124)
        benches = make_logic_benchmarks()
        tasks = set(args.tasks)
        if "3logic" in tasks:
            _run_logic_task(
                "3logic [XOR,AND,OR]", *benches["3logic"], 16, 3, 300, 0.05, seeds,
                [0.20, 0.80], [0.20, 0.80], [16.0], not args.skip_pf,
            )
        if "a1b" in tasks:
            _run_logic_task(
                "A-1b 6bit 4ホップ連鎖 [中間教師あり]", *benches["chain6"], 24, 5, 400, 0.05, seeds,
                [0.02, 0.05, 0.10, 0.20, 0.40, 0.80], [0.20, 0.40, 0.80],
                [1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0], not args.skip_pf,
            )
        if "m2" in tasks:
            _run_m2(seeds, not args.skip_pf)
        print("\n" + "=" * 124)
        print(f"完了 (合計所要時間: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()