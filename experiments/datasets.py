"""
実験・ベンチマーク用 合成データセット生成ユーティリティ
注: 各合成データ生成関数はモデル間ペア比較の分散を抑えるため固定 seed を使用する
    (± の標準偏差はモデル初期化・ミニバッチ順等のアルゴリズム側分散のみを反映)。
"""
from __future__ import annotations

import numpy as np

_DIGITS_TMPL_8X8 = [
    ["..####..", ".#....#.", ".#...##.", ".#..#.#.", ".#.#..#.", ".##...#.", ".#....#.", "..####.."],
    ["...##...", "..###...", "...##...", "...##...", "...##...", "...##...", "...##...", ".######."],
    ["..####..", ".#....#.", "......#.", "....##..", "..##....", ".#......", ".#....#.", ".######."],
    ["..####..", ".#....#.", "......#.", "..###...", "......#.", "......#.", ".#....#.", "..####.."],
    ["....##..", "...###..", "..#.##..", ".#..##..", ".######.", "....##..", "....##..", "....##.."],
    [".######.", ".#......", ".#####..", "......#.", "......#.", "......#.", ".#....#.", "..####.."],
    ["..####..", ".#......", ".#......", ".#####..", ".#....#.", ".#....#.", ".#....#.", "..####.."],
    [".######.", ".#....#.", ".....#..", "....#...", "...#....", "...#....", "...#....", "...#...."],
    ["..####..", ".#....#.", ".#....#.", "..####..", ".#....#.", ".#....#.", ".#....#.", "..####.."],
    ["..####..", ".#....#.", ".#....#.", "..#####.", "......#.", "......#.", ".....#..", "..###..."],
]


def bin_inputs(n_bits: int) -> np.ndarray:
    """n_bits 全 2^n_bits 通りの二値入力行列を返す。"""
    return np.array(
        [[(i >> b) & 1 for b in range(n_bits - 1, -1, -1)] for i in range(1 << n_bits)],
        dtype=float,
    )


def make_logic_benchmarks() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    4 種の多出力論理ベンチマークを返す:
      - 3logic: [XOR, AND, OR] (2 入力, 3 出力, 独立可)
      - 4par:   [x0^x1, x2^x3, y0^y1] (4 入力, 3 出力, 中間教師あり)
      - a2:     [h6^x3, h6^x4, h6^(x3&x5)] where h6=x0^x1^x2 (6 入力, 3 出力, 中間教師なし)
      - chain6: [x0^x1, ..., x0^..^x5] (6 入力, 5 出力, 中間教師あり・4 ホップ連鎖)
    """
    X2 = bin_inputs(2)
    T_3logic = np.array([[0, 0, 0], [1, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)

    X4 = bin_inputs(4)
    y0 = X4[:, 0].astype(int) ^ X4[:, 1].astype(int)
    y1 = X4[:, 2].astype(int) ^ X4[:, 3].astype(int)
    T_4par = np.stack([y0, y1, y0 ^ y1], axis=1).astype(float)

    X6 = bin_inputs(6)
    Xi = X6.astype(int)
    h6 = Xi[:, 0] ^ Xi[:, 1] ^ Xi[:, 2]
    T_a2 = np.stack([h6 ^ Xi[:, 3], h6 ^ Xi[:, 4], h6 ^ (Xi[:, 3] & Xi[:, 5])], axis=1).astype(float)

    ys = [Xi[:, 0] ^ Xi[:, 1]]
    for b in range(2, 6):
        ys.append(ys[-1] ^ Xi[:, b])
    T_chain6 = np.stack(ys, axis=1).astype(float)

    return {"3logic": (X2, T_3logic), "4par": (X4, T_4par), "a2": (X6, T_a2), "chain6": (X6, T_chain6)}


def make_cycle_product_code() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """C1 [8,4,3] 2D 積符号の全 16 符号語と 1bit / 2hop / 3bit 一意復号可能消去マスク (52 通り) を返す。"""
    D4 = bin_inputs(4).astype(int)
    C_code = np.stack(
        [
            D4[:, 0], D4[:, 1], D4[:, 2], D4[:, 3],
            D4[:, 0] ^ D4[:, 1], D4[:, 2] ^ D4[:, 3],
            D4[:, 0] ^ D4[:, 2], D4[:, 1] ^ D4[:, 3],
        ],
        axis=1,
    ).astype(float)
    m_1b = [np.eye(8, dtype=bool)[k] for k in range(8)]
    m_2h = [
        np.eye(8, dtype=bool)[a] | np.eye(8, dtype=bool)[b]
        for a, b in [(0, 4), (1, 4), (2, 5), (3, 5), (0, 6), (2, 6), (1, 7), (3, 7)]
    ]
    m_3e: list[np.ndarray] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for k in range(j + 1, 8):
                m = np.zeros(8, dtype=bool)
                m[[i, j, k]] = True
                if len(np.unique(C_code[:, ~m], axis=0)) == len(C_code):
                    m_3e.append(m)
    return C_code, m_1b, m_2h, m_3e


def make_all_3bit_masks(n_bits: int = 8) -> list[np.ndarray]:
    """n_bits 符号語に対する全 3bit 消去マスク (n_bits=8 なら C(8,3)=56 通り) を返す。"""
    masks: list[np.ndarray] = []
    for i in range(n_bits):
        for j in range(i + 1, n_bits):
            for k in range(j + 1, n_bits):
                m = np.zeros(n_bits, dtype=bool)
                m[[i, j, k]] = True
                masks.append(m)
    return masks


def make_kinematics_m2() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    M2 2 リンク平面アーム順運動学回帰 (120 訓練 / 120 評価):
      入力: [X0, X1] ~ U(0, 1)^2, θ1 = π X0, θ2 = π (X1 - 0.5)
      出力: T = [T0=0.5+0.25*x, T1=0.5+0.25*y, T2=0.5*r, T3=0.5+0.5*cos(θ2)]
            (値域: T0..T2 ∈ [0, 1], T3 ∈ [0.5, 1.0]; 恒等式 T3 = T2^2)
    """
    rng = np.random.default_rng(99)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        X = rng.uniform(0.0, 1.0, size=(n, 2))
        th1, th2 = np.pi * X[:, 0], np.pi * (X[:, 1] - 0.5)
        cx, cy = np.cos(th1) + np.cos(th1 + th2), np.sin(th1) + np.sin(th1 + th2)
        T = np.stack([0.5 + 0.25 * cx, 0.5 + 0.25 * cy, 0.5 * np.hypot(cx, cy), 0.5 + 0.5 * np.cos(th2)], axis=1)
        return X, T

    return (*_gen(120), *_gen(120))


def make_digits(
    n_train: int,
    n_test: int,
    noise_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """8x8=64 次元合成 Digits (左右 ±1px の 3 位置シフト + ガウスノイズ, [0, 1] クリップ) を返す。"""
    base_d = np.array([[[1.0 if c == "#" else 0.0 for c in r] for r in t] for t in _DIGITS_TMPL_8X8], dtype=float)
    rng = np.random.default_rng(seed)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        lbl = np.array([i % 10 for i in range(n)], dtype=int)
        rng.shuffle(lbl)
        X = np.empty((n, 64), dtype=float)
        for i, d in enumerate(lbl):
            dx = int(rng.integers(-1, 2))
            img = np.zeros((8, 8))
            if dx == 0:
                img[:] = base_d[d]
            elif dx > 0:
                img[:, dx:] = base_d[d][:, :-dx]
            else:
                img[:, :dx] = base_d[d][:, -dx:]
            X[i] = np.clip(img + rng.normal(0.0, noise_std, size=(8, 8)), 0.0, 1.0).ravel()
        return X, np.eye(10, dtype=float)[lbl]

    return (*_gen(n_train), *_gen(n_test))


def make_digits_28x28(
    n_train: int,
    n_test: int,
    noise_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """8x8 テンプレートを 3 倍拡大 (24x24) し 28x28=784 次元内で 2D ±2px (25 位置) シフト + ノイズを加えたデータを返す。"""
    base_8 = np.array([[[1.0 if c == "#" else 0.0 for c in r] for r in t] for t in _DIGITS_TMPL_8X8], dtype=float)
    base_24 = np.kron(base_8, np.ones((1, 3, 3), dtype=float))
    rng = np.random.default_rng(seed)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        lbl = np.array([i % 10 for i in range(n)], dtype=int)
        rng.shuffle(lbl)
        X = np.empty((n, 784), dtype=float)
        for i, d in enumerate(lbl):
            dy = int(rng.integers(-2, 3))
            dx = int(rng.integers(-2, 3))
            img = np.zeros((28, 28), dtype=float)
            img[2 + dy : 26 + dy, 2 + dx : 26 + dx] = base_24[d]
            X[i] = np.clip(img + rng.normal(0.0, noise_std, size=(28, 28)), 0.0, 1.0).ravel()
        return X, np.eye(10, dtype=float)[lbl]

    return (*_gen(n_train), *_gen(n_test))


def digits_attrs(T_oh: np.ndarray) -> np.ndarray:
    """10 クラス one-hot ラベルから 3 属性 [偶数, >=5, 閉ループ有無] を返す。"""
    d = np.argmax(T_oh, axis=1)
    return np.stack(
        [
            np.isin(d, [0, 2, 4, 6, 8]).astype(float),
            (d >= 5).astype(float),
            np.isin(d, [0, 4, 6, 8, 9]).astype(float),
        ],
        axis=1,
    )


def domain_shift_rot90(Xf: np.ndarray) -> np.ndarray:
    """Domain-IL 用ドメインシフト: 画像を反時計回り 90° 回転する (輝度分布・ノイズ強度を保持)。"""
    imgs = Xf.reshape(-1, 8, 8)
    return np.rot90(imgs, k=1, axes=(1, 2)).reshape(-1, 64).copy()