"""
experiments 共通ユーティリティ:
  - FlushingTeeStream / tee_log: 標準出力と logs/*.log への同時書き出し
  - audit_checked: PF-EDLA 構造不変条件 (ExtV / DaleV / SelfV == 0) の外部監査
  - fmt_ms / exact_sign_flip_pvalue / fmt_paired_diff: 統計整形 (ddof=0 統一)
  - r2_score: 決定係数
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Iterator, TextIO
import numpy as np

from parallel_feedback_ed import ParallelFeedbackED, audit_parallel_feedback_ed


class FlushingTeeStream:
    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._secondary.write(data)
        self._primary.flush()
        self._secondary.flush()
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()


@contextmanager
def tee_log(
    log_stem: str,
    n_seeds: int,
    *,
    log_file: str | None = None,
    no_save_log: bool = False,
) -> Iterator[Path | None]:
    """logs/{log_stem}_n{n_seeds}.log へ同時出力するコンテキストマネージャ。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if no_save_log:
        yield None
        return

    default_log = Path(__file__).resolve().parent.parent / "logs" / f"{log_stem}_n{n_seeds}.log"
    log_path = Path(log_file) if log_file else default_log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    orig_stdout = sys.stdout
    try:
        with log_path.open("w", encoding="utf-8", newline="\n") as fh:
            sys.stdout = FlushingTeeStream(orig_stdout, fh)  # type: ignore[assignment]
            try:
                yield log_path
            finally:
                sys.stdout = orig_stdout
    finally:
        sys.stdout = orig_stdout
    print(f"[Saved log] {log_path}")


def audit_checked(net: ParallelFeedbackED, tag: str) -> dict[str, str | int]:
    """外部監査を実行し、ExtV / DaleV / SelfV が全て 0 であることを assert する。"""
    res = audit_parallel_feedback_ed(net, tag)
    for k in ("external_dale_violations", "internal_dale_violations", "self_loop_violations"):
        assert res[k] == 0, f"{k} violation in {tag}: {res}"
    return res


def fmt_ms(vals: list[float] | np.ndarray, w_mean: int = 5, dec: int = 1) -> str:
    """シード平均±標準偏差 (ddof=0) を整形して返す。"""
    arr = np.asarray(vals, dtype=float)
    return f"{float(np.mean(arr)):{w_mean}.{dec}f}±{float(np.std(arr, ddof=0)):{max(4, dec + 2)}.{dec}f}"


def exact_sign_flip_pvalue(diff: np.ndarray) -> float:
    """
    対応あり差分に対する両側 sign-flip 検定 p 値を返す。
    n <= 14 では全 2^n 通りを厳密列挙 (n=10 の最小両側 p = 2/1024 ≈ 0.0020)、
    n > 14 ではモンテカルロ 10,000 回で近似する。
    """
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n == 0 or np.all(np.abs(d) <= 1e-12):
        return 1.0
    mean_abs = abs(float(np.mean(d)))
    if n <= 14:
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = ((idx >> np.arange(n, dtype=np.uint32)) & 1).astype(float)
        signs = bits * 2.0 - 1.0
        perm_means = (signs @ d) / float(n)
        return float(np.mean(np.abs(perm_means) >= mean_abs - 1e-12))
    rng = np.random.default_rng(0)
    signs = rng.choice([-1.0, 1.0], size=(10000, n))
    perm_means = (signs @ d) / float(n)
    return float((int(np.sum(np.abs(perm_means) >= mean_abs - 1e-12)) + 1) / 10001.0)


def fmt_paired_diff(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    *,
    dec: int = 1,
    unit: str = "pt",
    higher_is_better: bool = True,
) -> str:
    """対応あり差分 (a - b) の平均±SD (ddof=0)・勝敗・exact sign-flip 両側 p 値を整形して返す。"""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=0))
    wins = int(np.sum(d > 1e-12)) if higher_is_better else int(np.sum(d < -1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    p = exact_sign_flip_pvalue(d)
    p_s = "p<0.0001" if p < 1e-4 else f"p={p:.4f}"
    tie_s = f" (tie {ties})" if ties > 0 else ""
    return f"Δ(a-b)={mean_d:+.{dec}f}±{sd_d:.{dec}f}{unit} | win {wins}/{n}{tie_s} | {p_s}"


def r2_score(T: np.ndarray, P: np.ndarray) -> float:
    """決定係数 R^2 を返す。"""
    return 1.0 - float(np.sum((T - P) ** 2) / np.sum((T - np.mean(T, axis=0)) ** 2))