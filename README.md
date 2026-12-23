# Parallel Feedback EDLA (PF-EDLA)
**厳密 Dale 則・Jordan 型出力フィードバック・符号射影 LTP/LTD を備えた並列フィードバック誤差拡散学習法**

金子勇 (Isamu Kaneko) 氏考案の「誤差拡散学習法 / Error Diffusion Learning Algorithm」を拡張するプロジェクトです。

なお、金子本人及び日本語圏での通称は「ED 法」ですが、以下 2 点の理由から本プロジェクトでは「EDLA」と呼称します。

①考案者金子の公開ページ `<title>` の表記が「EDLA」であること

②先行研究・現代体系化版である Fujita (2026) の命名が「EDLA」であること

ただし、両者を区別する文脈においては金子オリジナル版を「ED 法」と呼称します。

本研究では、EDLA を基盤に多出力と連続値回帰の強化を目指したリファレンス実装を示します。

※名称中の「Feedback」は FA/DFA における誤差フィードバック行列ではなく、**Jordan (1986) 型の出力値帰還（`y_fb`）**を指します。

> **共通制約**：重み転置なし ／ 出力単位のスカラー誤差拡散 ／ 内部結合での単一細胞 Dale 則厳守（`Dale=0`） ／ 直接自己帰還の遮断（`Self=0`） ／ BPTT 不使用 ／ 補助損失不使用 ／ BCE 勾配整合則（出力層 `lr/4`）固定

---

## 1. 背景とプロジェクトの柱

### 1.1 開発経緯
EDLA は 1 ユニット 1 出力を基本とし、多出力時は出力ごとにネットワークを複数並列化する構成が前提です。

初期研究での単一ネットワーク多出力化試行は、Direct Feedback Alignment に近い形へ帰結しました。

そこで、金子氏の「バックプロパゲーションを避け、生物学的妥当性を重視する」という思想、および原典の並列構成の追求に立ち返り、

Dale 則を守りながら並列出力間の協調と連続値回帰を改善する方法を探った結果、以下の 2 つの柱に行き着きました。

### 1.2 本プロジェクトの 2 つの柱

#### ① Jordan 型出力フィードバックによる協調多出力・制約充足・不動点収束
* **課題と設計**：独立並列構成（`fb=F`；旧表記 `no-FB`）は他出力の状態を参照できないため、多段依存・制約充足・欠損補完に限界があります。直接自己帰還を遮断（`Self=0`）した単一非負・零点初期化の `W_fb` により、BPTT なしで反復緩和させます。
* **多段連鎖・符号復号での協調効果**：
  * `A-1b` 4 ホップ連鎖（`T_train=5`）：統一歩幅 `lr=16.0` で `fb=F: 10.0% (>400ep)`（`lr` スイープ最良 `lr=8.0` でも `80.0%, 209.5ep`）→ **`fb=T: 100.0% (33.0ep)`**。さらに `fb=T` は **`lr=1.0〜32.0` の全域で `100.0% (10/10)`** を維持し、同一 `lr=8.0` 比で 4.3 倍高速収束（`48.5ep` vs `209.5ep`）、`lr=16.0` 比較では 6.3 倍高速収束（`33.0ep` vs `209.5ep`）します。
  * `C1 [8,4,3]` 2D 積符号 3bit 消去復号（`T_train=3`, `4,000` 更新）：`fb=F: 72.1±2.1%` → **`fb=T: 90.5±1.8%`（`+18.4±3.0pt`, win 10/10, `p=0.0020`）**（※ FF の `Opt-BP` は `93.7±1.4%` を達成しており、本結果は「並列 Dale 則 EDLA 下での協調上積みと BPTT なし不動点収束」を示します）。
  * **`Self=0`（直接自己帰還遮断）の寄与**：自己帰還を許容すると、`C1 [8,4,3]`（`Sec 2b` 統一・`4,000` 更新）の `T=3` 復号では `2hop: 98.1% → 94.5%`・`3bit_all: 93.0% → 91.4%`（`Δ=-1.60±0.52pt, win 0/10, p=0.0020`）・`3dec_ex: 90.5% → 86.4%`（`Δ=-4.04±1.19pt, win 0/10, p=0.0020`）と **10/10 全シードで低下**します（`T=40` では `93.1% vs 92.4%`、`Sp@40: 0.0001 vs 0.0000`）。また `A-1b` の `T=40` 外挿でも **`Ex@40: 100.0% → 70.0±45.8%`**・`Spread@40: 0.0000 → 0.0148±0.0138` へ不動点収束が崩れます（静的回帰 `M2` では差なし）。
  * `M2` 連続運動学回帰（`B=4`）：`fb=F: 0.0139` → **`fb=T: 0.0126`（`-0.0013±0.0011`, win 9/10, `p=0.0078`）**。
* **クランプ条件下の補完**：`A-2/C2` `70%遮蔽` では、遮蔽データ拡張のみ（`Aug50%`）が `46.8%` に留まるのに対し、`PC50%` クランプ推論は **`82.7±3.2%`** まで回復してオラクル属性事後マスク `PM`（`82.7%`）に到達しました。未見劣化 `Hard(.55)` でもクランプ併用時は `PC50%` 内で `59.2% → 77.3%`（`+18.1pt`；`Aug50%` クランプ `57.8%` 比 `+19.5pt`、`標準` クランプ `73.8%` 比 `+3.5pt`）へ改善します（※非クランプ時は `69.7% → 59.2%` と低下します。§1.4 参照）。
* **BPTT なしでの不動点収束（実測）**：循環依存のある `C1 [8,4,3]`（`T_train=3`）および 4 ホップ DAG 鎖 `A-1b`（`T_train=5`）の双方で、推論時 `T=40`・検証した初期値（`init_y=0` および $U(0, 1)$）から **`Δ@40 = 0.0000±0.0000`・`Spread@40 = 0.0000±0.0000`** へ収束します（`C1`: `T=1: 30.3% → T=3: 90.5% → T=40: 92.4%`、`D1a`: 標準 `init_y=0` 訓練のまま `T=40 / rand@40: 100.0%`）。※全初期値に対する大域的収束・収縮性の理論保証ではありません。

#### ② 非吸収的・符号射影による双方向可塑性（LTP/LTD）と厳密 Single-Rail 連続回帰
* **課題と設計**：外部入力 `W_x` は E/I 相補ペア（Dual-Rail）のため LTP のみでも実効重み $W_+ - |W_-|$ を増減できますが、内部結合（`W_fb`, 出力層）は単一極性（Single-Rail）のため LTP のみでは各結合の絶対値を縮小できません。

一方で符号射影なしの減算更新は零点交差で極性が反転し、Dale 則と両立しません。

本実装では閉半直線への非吸収的零点射影 $\Pi_s(w + \Delta w)$ を内部・帰還・バイアス対に導入し、**厳密 Dale 則と双方向更新（LTP/LTD）を両立**させました。

| 更新規則の類型 | 絶対値の縮小（抑圧） | Dale 則（隠れ→出力結合について） | 零点到達時の振る舞い |
| :--- | :---: | :---: | :--- |
| **単調 LTP（増強のみ）**※Kaneko (1999) `f[10]=0`・Fujita (2026) 標準 `EDLA.py` | 不可 | 厳守 | 非ゼロ結合のみ単調増加（重み膨張しうる） |
| **射影なしの双方向更新**※Kaneko (1999) `f[10]=1` 等 | 可 | 非保証（零点交差で反転） | ゼロ除外実装（`if w != 0`）では理論上停止しうる（※実測は全条件 `ZeroW=0.0`、主問題は符号反転 `DaleV`） |
| **符号射影 LTP/LTD**※本実装 | 可 | 厳守 | 誤差反転時に再活性化可能 |

* **実証結果**：
  * `M2` 連続運動学回帰（`B=4`, 統一歩幅 `lr=16.0`）で、本設定の `Opt-BP cos`（`MAE 0.0165`）を上回る **`0.0126 (R²=0.990)`** を達成しました。
  * 出力層隠れ結合の抑圧方向のみを無効化（`L2-LTD無効化*`）すると、**統一歩幅 `lr=16.0` で $R^2: 0.990 \to 0.711$（`MAE 0.0628`）に悪化**し、`lr=1.0〜16.0` スイープ最良の `lr=4.0` でも **`MAE 0.0180`（標準比 +43% 悪化, `R²=0.983`）** に留まります（単調 LTP で回帰が原理的に不可能なわけではなく、精度・安定性面で双方向可塑性が大きく優位）。
  * **`Kaneko (1999)` 原典準拠比較（`B=1` 統一、`M2`）**でも、`f[10]=0` は `α=0.005〜0.800` スイープで `α=0.050` が MAE 最良点（`MAE 0.0336, R²=0.935, Who/W0=4.84×`）であり、`f[10]=1` は最良 `α=0.100–0.200` で `MAE 0.0277–0.0279 (DaleV≈102–104)` に留まるのに対し、`PF-EDLA` は **`DaleV=0` を厳守したまま `MAE 0.0094 (R²=0.994)`** を記録しました（誤差約 1/3〜1/3.6）。

### 1.3 その他の実証知見
* **単一の無次元歩幅で異種課題を統一学習**：局所 Kaczmarz（NLMS / normalized adaptive law 型）正規化と `lr=16.0` のみで、論理連鎖・符号復号・連続回帰・画像識別・継続学習を横断的に学習します。
* **ドメイン変化・クラス追加下での忘却抑制（継続学習）**：90° 回転シフト `Domain-IL`（`H=240`）で正則化なし `Opt-BP` が `DomA: 92.0% → 17.0%` へ壊滅的に忘却する中、`mp_alpha=1.0` の `PF-EDLA` は `DomB: 100.0%` を維持したまま **`DomA: 84.4±3.5%`** を保持しました。

### 1.4 境界条件・負の結果
* **純粋な画像識別での `y_fb` 効果は軽微**：`8x8` Digits における `fb=T` と `fb=F` の差は **`±0.4pt` 以内**、`28x28` では **`±0.1pt` 以内**です。また `M2` のオンライン **`B=1` では `fb=F (0.0092)` と `fb=T (0.0094)` がほぼ同等**です（`fb=T` の優位は `B=4` や欠損補完で発現）。
* **`A-1b` 対称スイープにおける `Kaneko (f[10]=0)` / `PF-EDLA (fb=F)`**：`Kaneko (f[10]=0)` は `α=0.02` で `100.0% (10/10)` の二値完全一致を達成しますが、`400ep` 時点で `L1=0.0936 > tol=0.05`（`MedEp>400`, `Who/W0=5.01`）であり、`α=0.10/0.20` では `90%/80% (118.5/80.5ep)`、`α=0.40/0.80` では `50%/10%` へ崩れます。また `PF-EDLA (fb=F)` も `lr=16.0` では `10.0%` ながら **`lr=8.0` で `80.0% (L1=0.0491, 209.5ep)`** を達成します（ただし `lr=1.0〜32.0` 全域で `100.0%`・`lr=16.0` で `33.0ep` の `fb=T` が信頼性・歩幅頑健性・速度で最良）。
* **`W_fb` 零点初期化・非負制約の単体効果は限定的**：学習後の `W_fb` 零点率 `fb0` は `0.4%〜1.5%` と密に成長し、ランダム正初期値 $U(0, 0.25 / 1.0)$ とは精度差がほぼありません。符号自由 `signed_fb` とは `C1` の `T=40` で `93.0%` vs `std 92.4%`、`T=3` の立ち上がりでは `std` が名目上わずかに上回ります（`3bit_all: 93.0% vs 92.3%, p=0.0293`、`3dec_ex: 90.5% vs 88.8%, p=0.0488`；多重比較補正前、`Δ@40`/`Sp@40`/`|W_fb|` も `std` が小さい）。
* **条件付き補完の限界とトレードオフ**：`M2` の `PC50%`（既知 `[T,F,T,F]`）は `Clean` MAE が増加します（`0.0126 → 0.0225`）。未知マスク `[F,T,T,F]` では恒等関係 $T_3 = T_2^2$ が転移する（`-66.0%`）一方、訓練時にクランプしなかった方向 `T0(x)` は **`-4.3%`** に留まります（クランプバッチで `T0` が常に損失マスク除外されるため）。`A-2/C2` の `PC50%` でも `Clean` 精度低下（`-2.6pt`）と `Hard(.55)` 非クランプ精度低下（`69.7% → 59.2%`）を伴います。※ `A-2/C2` ではクランプ非使用の `Aug50%` でも `Clean` が `91.2% → 88.8%` と同様に低下しており（`PC50%`: `88.6%`）、クリーン訓練配分の希釈／補完タスクとの競合が主因と考えられます（teacher forcing と free-running の不一致による *exposure bias* も寄与しうる一因です）。
* **高次元・少数正例合成課題では線形下限未満**：`8x8 Digits(0.35)` では同一 `B=4` で `Linear`（`77.3±0.5%`）を上回りますが、**`28x28=784`（`n_train=100 << d=784`・各クラス 10 枚・25 位置シフト）では `Linear`（`82.5±0.8%`）に対し `Compact 76.2%` / `Iso 78.8%`** と下回ります（`ActiveW=379,220` vs `Linear=7,850`）。
* **外部入力 `W_x` の蓄積量と `mp_alpha` のトレードオフ**：`W_x` を符号射影 LTP/LTD にすると精度はほぼ同等のまま `28x28` の蓄積倍率 `M/M0` を `1.31 → 1.00` に抑えられますが、`M` の単調増加を利用する経験量ゲート `mp_alpha` が働きにくくなります。
* **`K1a` 継続学習の解釈範囲**：`K1a`（訓練時旧クラス `NaN` マスク）における `PF-EDLA` の高保持率（`fb=F: 93.7%`, `fb=T α=0: 94.7%`）の主因は、**出力別チャンネル分離＋`NaN` マスク**による勾配非干渉です。

---

## 2. クイックスタート・API 設定

```python
import numpy as np
from parallel_feedback_ed import ParallelFeedbackED, ParallelFeedbackEDConfig

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
T = np.array([[0, 0, 0], [1, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)

# hidden_per_output は「1 出力あたりの隠れユニット数 h」。X / init_y は非負 (>= 0.0, X は概ね [0, 1] 推奨)
net = ParallelFeedbackED(
    n_inputs=2,
    n_outputs=3,
    hidden_per_output=16,
    feedback=True,
    cfg=ParallelFeedbackEDConfig(n_steps=3, seed=1),
)
net.fit(X, T, epochs=300, batch_size=1, shuffle=False, tol=0.05)
pred = net.predict(X)
```

| `ParallelFeedbackEDConfig` | 既定値 | 役割 |
| :--- | :---: | :--- |
| `lr` | `16.0` | Kaczmarz 正規化下の無次元学習歩幅（単層局所安定上限 `< 32`） |
| `init_gain` | `5.0` | 隠れ層初期ロジット標準偏差 $\sigma_{u_1} \approx 3.0$ を決めるゲイン |
| `n_steps` | `3` | 出力フィードバック反復回数 $T$（`A-1b` / `D1a` では `5`） |
| `mp_alpha` | `0.0` | Layer 1 外部入力 `W_x` のメタ可塑性係数 |

---

## 3. 主要検証結果（10 シード要約）

全セクション（Sec 0〜8）・容量監査・統計検定・略語定義・解釈注記の正本は [**`docs/benchmarks.md`**](docs/benchmarks.md) に集約しています。標準偏差は記述統計・対応あり差分とも `ddof=0`、対応あり p 値は exact paired sign-flip test（`n=10` 全 1,024 通り、最小両側 `p=0.0020`）。

容量比較の主指標は学習可能重み数 **`ActiveW`**（固定ゼロマスク除外）とし、`EffDOF`（符号制約付き実効接続数上限）・`Weights`（総パラメータ数）を併記します。記号定義：`DaleV`=極性違反数、`ZeroW`=零点停止した有効結合数、`W/W0`・`Who/W0`=全結合／隠れ→出力結合の絶対値総和の初期値比、`Opt-BP cos`=Adam `lr=0.01→5e-4` cosine 減衰。

全 `PF-EDLA` 標準試行で `Ext=0, Dale=0, Self=0`。

| 検証項目（代表条件） | `fb=F` | **`PF-EDLA` (`fb=T`)** | 参考比較 |
| :--- | :---: | :---: | :---: |
| **4 ホップ連鎖 `A-1b`** (`H=120, T=5`, 中間教師あり) | `lr=16`: 10.0% (`>400ep`) / `lr=8`: 80.0% (`209.5ep`) | **100.0% (`33.0ep`)**（`lr=1〜32` 全域 100%） | `Kaneko f[10]=0 α=0.02`: 100.0% (`>400ep, L1 0.094`) / `α=0.20`: 80.0% (`80.5ep`) / `Opt-BP`: 100.0% (`293.5ep`)† |
| **循環積符号 `C1 [8,4,3]`** (`3bit`, `H=256`, `4,000`更新) | 72.1±2.1% | **90.5±1.8%** (`+18.4±3.0pt, p=0.0020`) | `Opt-BP FF`: 93.7±1.4% |
| **`Self=0` 遮断アブレーション**（`C1` `3dec_ex` / `A-1b Ex@40`） | --- | **90.5% / 100.0%** | `allow_self`: **86.4%** (`p=0.0020`) / **70.0%** (`Sp@40=0.0148`) |
| **不動点収束 `D1a` / `C1`** (`T=40`, 検証初期値) | --- | **Δ@40=`0.0000` / Spread@40=`0.0000`** | --- |
| **属性クランプ補完 `A-2/C2`** (`70%遮蔽`, `H=104`) | `Aug50%`: 46.8% | **`PC50%`: 82.7±3.2%** (`PM 82.7%`) | --- |
| **連続回帰 `M2`** (`B=4, H=128`, MAE) | 0.0139±0.0007 | **0.0126±0.0009** (`R²=0.990`) | `Opt-BP cos`: 0.0165 / `LTD無効化 lr=4`: 0.0180 |
| **連続回帰 `M2`** (`B=1, H=128`, MAE) | 0.0092±0.0014 | **0.0094±0.0009** (`R²=0.994`) | `Kaneko f[10]=0 α=0.050`(最良): 0.0336 / `f[10]=1`: 0.0277 (`DaleV=101.6`)† |
| **高次元少数正例 `28x28=784`** (`H=240`) | 78.9±1.6% | 78.8±1.5% | `Opt-BP`: 83.5% / **`Linear`: 82.5%** |

*† `Opt-BP` との `MedEp` 差はオプティマイザ・歩幅（Kaczmarz `lr=16.0` vs Adam `lr=0.01`）が異なるため単純な速度優位とは見なしません。また `Kaneko (1999)` 比較（§1.2② / §1.4 / `docs/benchmarks.md` Sec 8）では、`α` が $u$ 空間（$\sigma(5u)$・MSE・正規化なし：$\Delta y \approx 5\alpha\,(y(1-y))^2\,e\sum_m \text{act}_m^2$）、`lr` がロジット空間（$\sigma(u)$・BCE・Kaczmarz あり：$\Delta y \le \frac{\text{lr}}{16}e$）で**両歩幅は数値として直接対応しない**点に留意してください。*

---

## 4. アーキテクチャ・設計原理・層別仕様

```text
  [入力層]                       [K 本の独立サブネット群]              [出力]
  bias (1.0)    ─┐
  外部入力 X    ─┼─▶ (Ch 0: h 個の E/I 隠れユニット) ──▶ y_0 ─┐
  他出力 y_fb   ─┤─▶ (Ch 1: h 個の E/I 隠れユニット) ──▶ y_1 ─┼─▶ 次ステップ y_fb (W_fb >= 0)
  (W_fb >= 0)    └─▶ (Ch K: h 個の E/I 隠れユニット) ──▶ y_K ─┘   (直接自己帰還のみ 0 マスク)
```

* **誤差混線の完全遮断**：出力 $k$ の誤差 $e_k = T_k - y_k$ を $D_k^+ = \max(0, e_k)$ / $D_k^- = \max(0, -e_k)$ へ分離し、自チャンネルの $h$ ユニットのみへスカラー拡散します（`feedback=False` は Fujita, 2026 型の独立並列ベースライン）。
* **容量恒等式**：総隠れ数 $H = K h$ のとき、`feedback=True` の符号制約付き実効接続数上限 `EffDOF` は $H(1 + d_{\text{in}} + K) + K$ で **`Opt-BP` と一致**します（`fb=F` では `Opt-BP` より小さくなります）。

全層標準ロジスティック活性化 $\sigma(u)$・定数バイアス `1.0`・初期ゲイン `init_gain = 5.0`・BCE 勾配整合則を採用します。

1. **感覚入力と内部細胞間結合の Dale 則分離**
   * **外部入力（感覚インターフェース）**：非負入力 `[1, X]`（シグモイド飽和回避のため $X \in [0, 1]$ 程度を推奨）を同一値 $x$ の E/I 複製ペア（前方抑制的ペア表現；網膜の $x$ / $1-x$ とは異なる）として受容し、極性に合致した局所 LTP のみで学習します（蓄積量 $M = W_+ + |W_-|$ は単調増加）。
   * **内部結合（Single-Rail Cellular Dale）**：`h -> y`, `y_fb -> h` の全内部結合で Dual-Rail や出力複製を排し、1 細胞の全投射を単一極性に厳格固定します（E: $\ge 0$, I: $\le 0$, 帰還 $y_{\text{fb}} \ge 0$）。バイアスと外部入力を Dual-Rail、隠れ→出力を Single-Rail とする構造分離自体は原典 ED 法（Kaneko, 1999）と共通しつつ、本実装は出力帰還を含む全内部結合へ厳密な単一細胞極性を拡張しています。
2. **経路別の層別可塑性（外部入力＝単調 LTP ／ 内部・帰還・バイアス＝符号射影 LTP/LTD）**
   * 出力層・出力フィードバック・E/I バイアス細胞対では、前シナプス極性 $s_j \in \{+1, -1\}$（帰還 $y_{\text{fb}}$ は $s_j = +1$）の閉半直線への射影を各更新後に適用し、増強・抑圧の双方を許します：
     $$\Pi_{s_j}(v) = s_j \max(0,\; s_j v), \qquad w \leftarrow \Pi_{s_j}(w + \Delta w)$$
   * **零点の非吸収性と境界初期化**：符号は前シナプス極性のみを参照し、更新量 $\Delta w$ も $w$ に依存しないため、零点に到達した結合も誤差反転時に再活性化しえます。$W_{\text{fb}}$ は零点境界から出発することで初期の不要な正の DC バイアス混入を避け、`fb=F` と同一の初期順伝播状態から学習を開始します（学習後は `fb0=0.4%〜1.5%` と密結合へ成長し、ランダム正初期値とも精度はほぼ同等；`docs/benchmarks.md` Sec 7e–7g）。
   * **外部入力 `W_x` を単調 LTP とする設計理由**：精度上の必然ではなく（符号射影 LTP/LTD 化でも精度同等；`docs/benchmarks.md` Sec 7d）、経験量ゲート `mp_alpha` が蓄積量 $M$ の単調増加に依存するためです。
   * **バイアス E/I 細胞対の挙動**：定数入力 `1.0` を受ける投射極性 `+1 / -1` の細胞対です。零点未到達時は両列が同量 `+db` 動くため同相量 $b_+ + |b_-|$ は一定に保たれ、片側が零点に到達した後に余剰同相成分が縮退します（到達後は分母に `2.0` が残るまま片側のみ動くためバイアス寄与分の実効更新幅が半減）。
   * 同一隠れ細胞上で、`W_x`（単調 LTP）と `W_fb`（符号射影 LTP/LTD）の 2 規則が同居します。
3. **直接自己帰還なし Jordan 型出力フィードバック（BPTT 不使用）**
   * 出力 $y^{(t)} \in [0, 1]^K$ を非負結合 $W_{\text{fb}} \ge 0$ で隠れ層へ帰還（`[1, X, y_fb]`）し、$T$ ステップ緩和後に**最終状態のみで 1 回局所更新**します。
   * 直接自己帰還 `y_c -> h_j -> y_c` はマスク遮断（`1 - I`）し、他出力経由の間接循環のみ許容します。教師値 `NaN` マスク（Jordan, 1986 の *don't-care conditions* に対応）およびクランプ（`clamp_mask`, `clamp_vals`；クランプ対象要素のみ非負・有限を検査）に対応します。
4. **層別の実装仕様・局所 Kaczmarz（NLMS / normalized adaptive law 型）正規化 (`lr = 16.0`)**
   * **Layer 1 (`DaleHiddenLayer`)**：`W_fb` が零点初期化のため、初期スケールは外部扇入のみで算出（`s_feat = init_gain * 2 / sqrt(1 + max(1, n_inputs))`；バイアス列は `init_gain`）。`W_fb` は 2D 行列積（`matmul`）で計算。正規化分母：
     $$\text{norm}_{1,b,c} = \max\!\left(1.0,\; 1 + \|x_b\|^2 + \sum_{k \neq c} y_{\text{fb},b,k}^2\right)$$
   * **Layer 2 (`DaleOutputLayer`)**：E/I バイアス細胞対と隠れ結合列の双方を `pre_types` に従う符号射影 LTP/LTD（符号乗算を省く `max/min` 等価実装）および BCE 勾配整合則（歩幅 `lr/4`；連続値 $T \in [0, 1]$ でも $y=T$ を一意の最小点に保持）で更新。正規化分母：$\text{norm}_{2,b,c} = 2.0 + \|h_{b,c}\|^2$。
   * 形式上は適応制御の **normalized adaptive law**（$\dot\theta = -\Gamma \varepsilon \xi / (1 + \xi^\top \xi)$；Ioannou & Sun, 1996）と同一です。**隠れ層活性 $h$ を固定し出力層の全結合（バイアス対＋隠れ結合）を更新する単層近似下**において、バイアス 2 列の同量更新・零点未到達・$B=1$ では分母が厳密に約分されて $\Delta u = \frac{\text{lr}}{4} e$、1 次近似 $\Delta y \le \frac{\text{lr}}{16} e$ より単層局所安定上限 `lr < 32`・単調減衰上限 **`lr = 16.0`** が得られます（第 1 層も同様に $\Delta h \approx \text{lr}\,(\sigma'(u))^2 e \le \frac{\text{lr}}{16} e$）。
5. **外部入力結合 `layer1.W_x` の局所メタ可塑性 `mp_alpha`**
   * 相補ペア蓄積量 $M = W_+ + |W_-|$ に応じて更新ゲート $\frac{1}{1 + \alpha_{\text{mp}} \max(0, M - M_0)}$ を外部入力結合 `W_x` のみに掛けます（出力層と `W_fb` は非適用）。

---

## 5. 先行研究との関係・用語のスコープ

| 観点 | 先行研究 | 継承している骨格 | 本プロジェクトでの位置づけ・相違 |
| :--- | :--- | :--- | :--- |
| **原典思想・構造** | Kaneko (1999)（Web 公開の未査読提案・C サンプル；2000 年査読不採択記録あり） | BP 回避・Dual-Rail 入力/バイアス・Single-Rail 出力・スカラー拡散（金子氏自身がドーパミン A9/A10 系・前頭前野・オペラント強化を想定） | 原典既定 `f[6]=1` は非再帰・`f[10]=0` は単調 LTP。スカラー誤差拡散は三因子則（Frémaux & Gerstner, 2016; Gerstner et al., 2018）の系譜に近いが、チャンネル単位スカラーかつ時間遅延適格性トレースは非使用 |
| **並列出力骨格** | Parallelized EDLA (Fujita, 2026) | 出力別の独立隠れチャンネル | 査読済みの現代的体系化。`PF-EDLA` は各チャンネル間を直接自己帰還なし `y_fb` で結合（`fb=F` が独立対照） |
| **出力帰還配線** | Jordan Network (Jordan, 1986; CogSci / TR 8604) | `[1, X, y_fb]` の出力→隠れ帰還、*don't-care conditions*（`NaN` マスク） | **線形 state units（出力→state 固定重み `1`・減衰 $\mu$）を持たず、学習可能な $W_{\text{fb}} \ge 0$ で直接帰還**。Jordan (1986) の吸引子は**周期軌道（limit cycle）**、本実装の `Δ@40=0` は**不動点（fixed point；実測、収縮性の理論保証なし）**。直接自己帰還遮断（`Self=0`）の効果を `C1`・`A-1b` で実証 |
| **符号制約付き更新** | Kaneko (1999) / Fujita (2026) / Yamada et al. (2026) / Cornford et al. (2021, 2026) | 符号固定の系譜。射影による符号維持は Cornford et al. (2021) 等と同型（Cornford et al., 2026 は乗法的 Exponentiated Gradient であり別機構） | 単調 LTP や射影なし減算更新とは異なり、厳密単一線路・バイアス E/I 対・非吸収的零点射影 $\Pi_s$ の層別配置により Dale 則と抑圧を両立し、LTD 優位性を `lr` スイープ込みで実証 |

> **関連手法との対比**：Layer 1 の実効更新は符号整合性に依存する sign-concordant feedback（Liao et al., 2016）の系譜にあります（固定ランダム行列の FA [Lillicrap et al., 2016] と異なり、Dale 則が符号を保存）。混合符号密行列の DFA（Nøkland, 2016）とは内部 Dale 則の前提が異なるため未比較です。また CNN スケーリングを達成した Yamada et al. (2026)（Dual-Stream 4 非負行列・`modulo error routing` 等）や、非負二重チャネル＋局所 Hebb で BP を厳密復元する Abel & Ullman (2026) に対し、本研究は `y_fb` による反復制約充足・厳密単一線路での連続回帰・`B=1` から動く normalized adaptive law 正規化という相補軸に焦点を当てています。
>
> **用語の注釈**：
> 1. **`LTP/LTD`**：現象論的呼称であり、特定の生物物理機構ではなく増強・抑圧の双方向更新を指します。
> 2. **局所性の範囲**：Kaczmarz 分母は適応制御の normalized adaptive law（Ioannou & Sun, 1996）と同型の正規化であり、同一細胞への全前シナプス活性二乗和を参照するため単一シナプス局所性とは区別されます。単層 1 次安定条件も大域収束保証ではありません。
> 3. **Teacher Forcing との関係**：中間出力教師あり課題（`4par` / `A-1b`）は概念的に近い側面を持ちますが、クランプ時以外はモデル自身の予測値 $y$ を反復帰還させて学習しています（`A2` には中間教師はありません）。
> 4. **一次資料の扱い**：Kaneko (1999) の各資料はレポジトリに同梱していません。本人の論文、C 言語サンプル、HTML 解説の原本はリンクを参照してください。

---

## 6. 限界と今後の課題

* **入出力制約**：入力・クランプ値は非負（$X \ge 0$, 概ね `[0, 1]` 推奨）、教師・出力は $[0, 1]$ / $(0, 1)$。一般実数回帰には ON/OFF 2 チャンネル化やスケーリングが必要。
* **特徴非共有・高次元限界**：出力数 $K$ あたりの隠れ数 $h$ を固定して $K$ を増やすと Layer 1 重み数が $O(K \cdot d_{\text{in}} \cdot h)$ で膨張し、出力間で特徴を共有できないため、`28x28=784`（`n_train=100 << d=784`）では `Linear` を下回ります。→ 共有層を併用した拡張は別プロジェクトで検討・分離。
* **小規模合成・小バッチ前提**：ミニバッチ時は更新回数が `1/B` に減り、$B \gg 4$ では収束が鈍化します。
* **非単調・教師なし中間 `NaN` 連鎖の限界**：`A-1b` の中間出力を隠して最終出力のみ教示する非単調 XOR 連鎖は、BPTT なし・転置なしスカラー拡散では解けません（環境順モデルを介する遠隔教師問題 [*distal teacher problem*; Jordan & Rumelhart, 1992] と同型の信用割当構造を、重み転置なし制約下で未解決の事例）。
* **明示的抑制教示下の較正崩壊（`K1b`）**：負例 `0.0` の連続教示で `P_T1` が `0.995 → 0.501` に低下し、約半数超で誤分類が生じます。
* **将来タスク**：
  * **C 言語オリジナル版と `kaneko_ed.py` の直接数値照合（差分テスト）**
  * **`Fujita (2026)` 公開リポジトリ（`EDLA` / `EDLA_RMS` / `EDLA_RMS_no_negative_in_the_last_layer`）の精査・直接比較**
  * **実データ評価**（`load_digits` / MNIST / CIFAR-10 等）および EWC 等の標準継続学習手法との比較
  * **バイアス LTD・`W_fb` LTD 無効化の切り分け**、**線形 state unit ＋減衰 $\mu$ との外挿比較**、**`W_x` 符号射影版での `mp_alpha` 再設計**、`28x28` の `init_gain`/重み減衰調整、`W_fb` 構造可視化、低次元制御／TD 誤差タスクへの応用

---

## 7. 実行・ファイル構成

```text
./
├── README.md                    # プロジェクト概要・API・要約
├── parallel_feedback_ed.py      # PF-EDLA コア実装本体
├── kaneko_ed.py                 # Kaneko (1999) 原典準拠参考実装
├── experiments/                 # 検証・アブレーション・先行比較一式
│   ├── __init__.py
│   ├── run_benchmark.py         # 標準 PF-EDLA 総合ベンチマーク (Sec 0〜6)
│   ├── run_ablations.py         # 設計原理アブレーション集約 (Sec 7)
│   ├── run_compare_kaneko.py    # Kaneko 比較 + 対称スイープ (Sec 8)
│   ├── baselines.py             # OptimizedBP / LinearClassifier
│   ├── datasets.py              # 合成データ生成
│   └── utils.py                 # Tee ロガー・監査・統計整形 (ddof=0)・exact sign-flip 検定
├── docs/
│   ├── benchmarks.md            # 全検証数値・統計検定・注釈の正本
│   └── prior_edla_comparison.md # 先行 EDLA 実装照合メモ
└── logs/                        # 10 シード再現ログ
    ├── benchmark_n10.log
    ├── ablations_n10.log
    └── compare_kaneko_n10.log
```

```bash
python -m experiments.run_benchmark --n-seeds 10       # logs/benchmark_n10.log
python -m experiments.run_ablations --n-seeds 10       # logs/ablations_n10.log
python -m experiments.run_compare_kaneko --n-seeds 10  # logs/compare_kaneko_n10.log
python kaneko_ed.py                                    # 原典準拠 XOR 動作確認
```

全数値表は [`docs/benchmarks.md`](docs/benchmarks.md)、先行実装照合メモは [`docs/prior_edla_comparison.md`](docs/prior_edla_comparison.md) を参照してください。

---

## 8. 著者からの注釈・謝辞

本プロジェクトは、金子勇氏への敬意と、氏が ED 法を完成させる前に急逝された無念を晴らし、その可能性を現代に繋ぎたいという個人的な想いから着手したものです。

著者は機械学習の専門知識を持たない個人研究者であり、理論整理・実装・検証の大部分は複数の AI アシスタントの支援によって行われています。

数理的・技術的細部の全てを著者自身が完全に把握しているわけではありませんが、公開したコードと実験結果が専門家の皆様の議論や新たな知見の契機となることを願っております。

また、PF-EDLA の初期プロト実装に当たっては、@FanaticPond3462 氏による「Scoped Error Diffusion」を参考にさせていただきました。

最終的な完成実装とは異なりますが、多出力 ED 法改良の動機づけとして多大な影響を受けました。

先例として引用すると共に、この場を借りて深くお礼申し上げます。

2026 Norimichi Takaki

---

## 参考文献

* **EDLA（ED 法）一次資料**
  * 金子 勇 (Isamu Kaneko), 誤差拡散学習法のサンプルプログラム, 1999. (Internet Archive)
    * 現存最新版: <https://web.archive.org/web/20070128235739/http://homepage1.nifty.com/kaneko/ed.htm>
    * 現存最古版: <https://web.archive.org/web/19991124023203/http://village.infoweb.ne.jp/~fwhz9346/ed.htm>
* **誤差拡散法の現代的評価・応用**
  * Kazuhisa Fujita (2026), *"A Diagnostic Evaluation of Neural Networks Trained with the Error Diffusion Learning Algorithm"*, *Discover Artificial Intelligence*, Vol. 6, Article 386. DOI: <https://doi.org/10.1007/s44163-026-01137-y> / arXiv: <https://arxiv.org/abs/2504.14814> / GitHub: <https://github.com/KazuhisaFujita/EDLA>
  * Yutaro Yamada, Luca Grillotti, Rujikorn Charakorn, Sebastian Risi, David Ha, and Robert Tjarko Lange (2026), *"Diffusing Blame: Task-Dependent Credit Assignment in Biologically Plausible Dual-Stream Networks"*, *ALIFE 2026*, Article 78. DOI: <https://doi.org/10.1162/ISAL.a.1004> / arXiv: <https://arxiv.org/abs/2606.31700>
* **トポロジー上の先行研究（出力フィードバック・遠隔教師）**
  * Michael I. Jordan (1986), *"Attractor Dynamics and Parallelism in a Connectionist Sequential Machine"*, *Proceedings of the Eighth Annual Conference of the Cognitive Science Society*, pp. 531–546.
  * Michael I. Jordan (1986), *"Serial Order: A Parallel Distributed Processing Approach"*, ICS Report 8604, UC San Diego (reprinted in *Advances in Psychology*, Vol. 121, pp. 471–495, 1997). DOI: <https://doi.org/10.1016/S0166-4115(97)80111-2>
  * Michael I. Jordan and David E. Rumelhart (1992), *"Forward Models: Supervised Learning with a Distal Teacher"*, *Cognitive Science*, 16(3), 307–354. DOI: <https://doi.org/10.1207/s15516709cog1603_1>
* **適応制御（Normalized Adaptive Law）・三因子則**
  * Petros A. Ioannou and Jing Sun (1996), *Robust Adaptive Control*, Prentice Hall (reprinted by Dover, 2012).
  * Nicolas Frémaux and Wulfram Gerstner (2016), *"Neuromodulated Spike-Timing-Dependent Plasticity, and Theory of Three-Factor Learning Rules"*, *Frontiers in Neural Circuits*, 9, 85. DOI: <https://doi.org/10.3389/fncir.2015.00085>
  * Wulfram Gerstner, Marco Lehmann, Vasiliki Vasilaki, and Richard Naud (2018), *"Eligibility Traces and Plasticity on Behavioral Time Scales: Experimental Support of NeoHebbian Three-Factor Learning Rules"*, *Frontiers in Neural Circuits*, 12, 53. DOI: <https://doi.org/10.3389/fncir.2018.00053>
* **Sign-concordant Feedback / FA / DFA**
  * Qianli Liao, Joel Z. Leibo, and Tomaso Poggio (2016), *"How Important Is Weight Symmetry in Backpropagation?"*, *AAAI 2016*. arXiv: <https://arxiv.org/abs/1510.05067>
  * Timothy P. Lillicrap et al. (2016), *"Random synaptic feedback weights support error backpropagation for deep learning"*, *Nature Communications*, 7, 13276. DOI: <https://doi.org/10.1038/ncomms13276>
  * Arild Nøkland (2016), *"Direct Feedback Alignment Provides Learning in Deep Neural Networks"*, *NeurIPS 2016*, 29, 1037–1045. arXiv: <https://arxiv.org/abs/1609.01596>
* **Dale 則下の符号制約付き更新**
  * Jonathan Cornford, Damjan Kalajdzievski, Marco Leite, Amélie Lamarquette, Dimitri M. Kullmann, and Blake A. Richards (2021), *"Learning to Live with Dale's Principle: ANNs with Separate Excitatory and Inhibitory Units"*, *ICLR 2021*. OpenReview: <https://openreview.net/forum?id=eU776ZYxEpz> / bioRxiv DOI: <https://doi.org/10.1101/2020.11.02.364968>
  * Jonathan Cornford, Roman Pogodin, Arna Ghosh, Kaiwen Sheng, Brendan A. Bicknell, Olivier Codol, Pingsheng Li, Beverley A. Clark, Guillaume Lajoie, and Blake A. Richards (2026), *"Exponentiated gradient learning yields brain-like synaptic distributions"*, *Neuron*. DOI: <https://doi.org/10.1016/j.neuron.2026.08.026>
  * Tal Abel and Shimon Ullman (2026), *"Learning in Deep Networks under Dale's Constraint"*, arXiv: <https://arxiv.org/abs/2608.06963>
* **Scoped Error Diffusion 初出記事**
  * @FanaticPond3462 (2024), *ED法で複数出力してみた(XOR 正答率:100%)*, Qiita: <https://qiita.com/FanaticPond3462/items/6b079916d16d1ff2dc83>