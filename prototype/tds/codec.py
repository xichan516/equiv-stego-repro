"""码本与编解码：把比特写进主题单纯形上的"形态"，而不是写进文本内容。

三种码本（对应 04 / 05 / 06 三份文档）：
    ordered  : 对 θ 的分量做降序排列后编码 —— 置换不变，抗"主题重编号"
    plain    : 直接按主题编号编码 —— 脆弱示范，重拟合模型即可破坏
    dithered : 码字 + 密钥抖动（扩频），把码字原子抹成连续分布，抗形态检测
"""

from __future__ import annotations

import numpy as np

from .model import js

EPS = 1e-12


def _kl(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    p = p / p.sum()
    q = np.maximum(q / q.sum(), EPS)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


def _sorted_simplex(x):
    x = np.maximum(np.asarray(x, float), 0)
    s = x.sum()
    if s <= 0:
        x = np.ones_like(x)
        s = x.sum()
    return np.sort(x / s)[::-1]


def _js_rows(P: np.ndarray) -> np.ndarray:
    """(n,K) 行的两两 JS 距离矩阵，向量化计算。"""
    P = np.maximum(np.asarray(P, float), 1e-12)
    p = P[:, None, :]
    q = P[None, :, :]
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log2(p / m), axis=-1) + 0.5 * np.sum(q * np.log2(q / m), axis=-1)


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _ball(center, radius, m, rng, ordered=True):
    """在 KL 几何下的 θ 单纯形球内均匀取点（log-ratio 坐标 + 尺度标定）。

    直接对 θ 做几何混合是不行的：扰动 ε 造成的 JS 是 ε 的二次量，
    用线性混合强度当半径会让所有候选点挤在中心附近（实测 dmin 差 50 倍）。
    这里在 log-ratio 坐标里取单位方向，再用二分把步长标定到目标 JS 半径。
    """
    logc = np.log(np.maximum(center, 1e-12))
    d = rng.normal(size=(m, center.shape[0]))
    d -= d.mean(axis=1, keepdims=True)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    probe = d[:64]
    lo, hi = 1e-6, 6.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        c = _softmax(logc + mid * probe)
        if np.mean([js(x, center) for x in c]) > radius:
            hi = mid
        else:
            lo = mid
    g = 0.5 * (lo + hi)
    s = rng.uniform(0.0, 1.0, size=m)
    pts = _softmax(logc + (g * s)[:, None] * d)
    pts = pts / pts.sum(axis=1, keepdims=True)
    if ordered:
        pts = np.sort(pts, axis=1)[:, ::-1]
    return pts


def pack_ball(center, radius, n_words, key=0, conc=0.7, ordered=True, pool_size=700):
    """在码球 B(center, radius) 内做 maximin 贪心装填。

    返回 (码字数组, 实际最小成对 JS 距离)。
    只要码球里有点就能装满 2^bit 个码字，代价是最小距离随比特数快速收缩 ——
    这个收缩就是容量的真实形状。
    """
    rng = np.random.default_rng(key)
    P = _ball(center, radius, pool_size, rng, ordered)
    if len(P) < n_words:
        raise ValueError(f"码球太小：radius={radius:.4f} 内只有 {len(P)} 个候选点，"
                         f"装不下 {n_words} 个码字；加大改写预算或减少比特数")
    D = _js_rows(P)
    keep = [int(np.argmax(D.sum(axis=1)))]
    mind = D[keep[0]].copy()
    for _ in range(n_words - 1):
        mind = np.minimum(mind, D[keep[-1]])
        j = int(np.argmax(mind))
        keep.append(j)
        mind = np.minimum(mind, D[j])
    sel = P[keep]
    dmin = float(_js_rows(sel)[np.triu_indices(n_words, 1)].min())
    return sel, dmin


def reach_radius(c, docs, frac, n_trial=12, seed=0):
    """实测可达半径：给定"可改写 frac 比例的可变槽位"，θ 平均能被推动多远（JS）。

    docs: [(concepts, surfaces), ...]。这是码球半径的物理来源：
    码字必须落在可达集内，否则永远编码不出来。
    """
    V = c.profile.shape[1]
    rng = np.random.default_rng(seed)
    K = c.profile.shape[0]
    out = []
    for con, surf in docs[:n_trial]:
        th0 = np.asarray(_counts(surf, V)) @ c.profile.T
        th0 = th0 / th0.sum()
        tgt = np.sort(rng.dirichlet(np.full(K, 0.4)))[::-1]
        nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
        new, _ = shape_surfaces(c, con, surf, tgt, budget=max(1, int(frac * nvar)))
        th1 = np.asarray(_counts(new, V)) @ c.profile.T
        th1 = th1 / th1.sum()
        out.append(js(th0, th1))
    return float(np.mean(out))


def _counts(surfaces, V):
    x = np.zeros(V)
    for w in surfaces:
        x[w] += 1
    return x


class SimplexCodebook:
    """θ 空间码本。

    关键约束（实测得出，见 ../../05_容量与不可检测性.md）：
    码字必须落在**可达集**内。给定改写预算 δ，θ 最多只能被推动 r_reach(δ) 的距离，
    超出可达集的码字永远解不出来。所以码本由两个参数定义：
        center : 码球中心（语料的自然 θ 质心）
        radius : 码球半径，取 ≈ 0.9 × 实测可达半径
    ordered=True 时码字与解码都在"降序排列后的单纯形"上，天然对主题编号置换免疫。
    min_js 控制码字间最小 JS 距离 —— 它就是信道的最小可分距离，
    必须显著大于 θ̂ 的估计噪声与语料自然变异，否则误码爆炸；半径不够时会逐级放宽并记录。
    """

    def __init__(self, K: int, n_bits: int, key: int = 0, conc: float = 0.55,
                 ordered: bool = True, min_js: float | None = None,
                 dither: float = 0.0, center: np.ndarray | None = None,
                 radius: float = 0.12):
        self.K, self.n_bits, self.ordered = K, int(n_bits), ordered
        self.dither = dither
        self.radius = radius
        self.n_words = 2 ** n_bits
        rng = np.random.default_rng(key)
        ctr = np.full(K, 1.0 / K) if center is None else np.asarray(center, float)
        ctr = _sorted_simplex(ctr) if ordered else ctr / np.sum(ctr)
        self.center = ctr
        self.codebook, self.min_js_eff = pack_ball(
            ctr, radius, self.n_words, key=key + 7, conc=conc, ordered=ordered)
        self.min_js_req = min_js if min_js is not None else self.min_js_eff

    # ------------------------------------------------------------------ API
    def encode(self, index: int, per_doc_seed: int | None = None) -> np.ndarray:
        """返回目标形态（理想 θ）。dither>0 时附加密钥抖动。"""
        c = self.codebook[int(index)].copy()
        if self.dither > 0 and per_doc_seed is not None:
            r = np.random.default_rng(per_doc_seed)
            jitter = r.dirichlet(np.full(self.K, 1.0 / max(self.dither, 1e-3) ** 2))
            c = c * (1 - self.dither) + jitter * self.dither
            c = _sorted_simplex(c) if self.ordered else c / c.sum()
        return c

    def decode(self, theta_hat: np.ndarray) -> int:
        """最大似然解码：min_c KL(θ̂ ‖ c)。"""
        v = _sorted_simplex(theta_hat) if self.ordered else np.asarray(theta_hat, float)
        return int(np.argmin([_kl(v, c) for c in self.codebook]))

    def decode_soft(self, thetas: np.ndarray) -> int:
        """重复码的软判决：多份 θ̂ 先平均再一次 ML（等价于重复码的 ML 合并）。"""
        return self.decode(np.mean(np.asarray(thetas, float), axis=0))

    def bits(self, index: int) -> str:
        return format(int(index), f"0{self.n_bits}b")


def ber(index_true, index_hat, n_bits: int) -> float:
    """码字索引的比特级误码率。"""
    def to_bits(x):
        return np.array([int(ch) for ch in format(int(x) % (2 ** n_bits), f"0{n_bits}b")])
    A = np.array([to_bits(i) for i in np.atleast_1d(index_true)])
    B = np.array([to_bits(i) for i in np.atleast_1d(index_hat)])
    return float((A != B).mean())


# ------------------------------------------------------------- 载体塑造（编码）
def shape_surfaces(c, concepts, cover, target, budget, rng=None, mode="shape"):
    """贪心塑造：在"同一概念换词面"的约束下，把诱导主题分布推向 target。

    语义（概念序列）严格不变，代价只体现在表层用词偏移率。
    mode="rewrite" 时做对照实验：自由改写（不看目标，随机重选词面），
    这是对付分布域载荷最有效的攻击形态。
    返回 (new_surfaces, n_changed)。
    """
    V = c.profile.shape[1]
    K = c.profile.shape[0]
    cur = list(cover)
    mass = c.profile @ np.bincount(cur, minlength=V).astype(float)
    slots = [i for i, ci in enumerate(concepts) if len(c.variants[ci]) > 1]
    if not slots:
        return cur, 0

    if mode == "rewrite" and rng is not None:                # 自由改写攻击
        for i in slots:
            cur[i] = int(rng.choice(c.variants[concepts[i]]))
        return cur, sum(1 for a, b in zip(cur, cover) if a != b)

    Sm = max(len(c.variants[concepts[i]]) for i in slots)
    cand = np.zeros((len(slots), Sm), dtype=int)             # 候选词面（含原词面）
    delta = np.zeros((len(slots), Sm, K))
    for si, i in enumerate(slots):
        old = cur[i]
        for j, w in enumerate(c.variants[concepts[i]]):
            cand[si, j] = w
            delta[si, j] = c.profile[:, w] - c.profile[:, old]
    alive = np.ones(len(slots), dtype=bool)
    changed = 0
    for _ in range(budget):
        grad = -target / np.maximum(mass, EPS) + 1.0 / mass.sum()
        gain = -(delta * grad[None, None, :]).sum(axis=2)     # (slots, Sm)
        gain[~alive] = -np.inf
        gain[np.arange(len(slots))[:, None] == np.arange(Sm)[None, :] & False] = gain[
            np.arange(len(slots))[:, None] == np.arange(Sm)[None, :]]
        flat = np.argmax(gain)
        si, j = divmod(int(flat), Sm)
        g = gain[si, j]
        if not np.isfinite(g) or g <= 1e-12:
            break
        cur[slots[si]] = int(cand[si, j])
        mass = mass + delta[si, j]
        alive[si] = False
        changed += 1
    return cur, changed
