"""度量层：词的分散度/区分度、文本的信息质量、语料的退化诊断。

对应 ../技术文档.md 与论文第 4 节。
    02_词汇分散度与区分度.md   （TDS / ITF / 杠杆）
    03_主题形态学与排序信息.md （形态指标、退化诊断、自然变异半径）
"""

from __future__ import annotations

import numpy as np

from .model import entropy, js

EPS = 1e-12


# --------------------------------------------------------------------- 词级
def word_dispersion(profile: np.ndarray) -> dict:
    """profile: (K, V) 词主题画像 P(k|w)，列归一。

    返回每个词的一组分散度指标（长度 V 的向量）。
    """
    p = profile / np.maximum(profile.sum(axis=0, keepdims=True), EPS)
    K = p.shape[0]
    h = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=0) / np.log(K)   # [0,1] 分散度
    purity = p.max(axis=0)                                                  # [1/K,1]
    itf = 1.0 - h                                                           # 主题逆频（区分度）
    k_eff = np.exp(-np.sum(np.where(p > 0, p * np.log(p + EPS), 0.0), axis=0))
    return dict(tds=h, itf=itf, purity=purity, k_eff=k_eff)


def word_leverage(profile: np.ndarray, theta_bar: np.ndarray) -> np.ndarray:
    """分布杠杆 / 区分度 L(w) = KL(p_w ‖ θ̄)，单位 bit。

    推导：I(w ; z) = Σ_k p_k(w) log2(p_k(w)/θ̄_k) = KL(p_w ‖ θ̄)，
    即"知道词 w 出现了"对主题的不确定性减少量 —— 这正是词的区分度。
    它与分散度的关系由恒等式给出：
        I(w;z) = log2 K − H(p_w) + [Cross(p_w,θ̄) − Cross(p_w,u)]
    θ̄ 均匀时第二、三项消失，**分散度与区分度是同一个量的一次变换**；
    θ̄ 不均匀时二者单调相关但不等价（方向性被 θ̄ 加权）。见 02 文档 §3。
    """
    p = profile / np.maximum(profile.sum(axis=0, keepdims=True), EPS)
    q = theta_bar / theta_bar.sum()
    q2 = np.maximum(q[:, None], EPS)
    mask = p > 0
    contrib = np.where(mask, p * (np.log2(np.maximum(p, EPS)) - np.log2(q2)), 0.0)
    return contrib.sum(axis=0)


def classify_roles(disp: dict, lever: np.ndarray,
                   tds_ballast: float = 0.70, lever_ballast: float = 1.0,
                   tds_anchor: float = 0.20, lever_anchor: float = 2.5) -> np.ndarray:
    """把词表划成三类角色：0=配重(ballast) 1=载体(carrier) 2=锚点(anchor)。

    杠杆是 KL(p_w‖π)，单位 bit，量级 0.5–4，所以阈值要按 bit 标定（不是 0–1）。
    实测参照：均匀词平均杠杆约 0.69 bit，集中词约 3.03 bit。
      配重：TDS 高 且 杠杆低 —— 改它几乎不动 θ，用来调节篇幅而不影响载荷；
      锚点：TDS 低 且 杠杆高 —— 主题信号强，改动语义代价大，不作常规载体；
      载体：中间层 —— 信道输入主要来自这一层。
    阈值随语料要重标（run_corpus_study 的 E2 会打印两类词的平均杠杆，据此调）。
    """
    tds = disp["tds"]
    role = np.ones(len(tds), dtype=int)
    role[(tds >= tds_ballast) & (lever <= lever_ballast)] = 0
    role[(tds <= tds_anchor) & (lever >= lever_anchor)] = 2
    return role


# -------------------------------------------------------------------- 文本级
def fit_reference(thetas, counts_mat, disp, roles, pi):
    """用语料自身标定信息质量指标的参照值（绝对阈值跨语料不可移植，这里取中位数）。"""
    bs, an, off = [], [], []
    for i in range(len(thetas)):
        n = np.asarray(counts_mat[i], float)
        tot = max(n.sum(), EPS)
        bs.append(n[roles == 0].sum() / tot)
        an.append(n[roles == 2].sum() / tot)
        th = thetas[i] / thetas[i].sum()
        off.append(js(th, pi))
    return dict(b_med=float(np.median(bs)), a_med=float(np.median(an)),
                off_med=float(np.median(off)))


def text_quality(theta_row: np.ndarray, counts: np.ndarray, disp: dict,
                 roles: np.ndarray, pi: np.ndarray, ref: dict | None = None) -> dict:
    """单个文本的信息质量画像。

    直觉：文本 = 骨架（配重/连接词，供可读性）+ 锚点（主题词，供信息），
    锚点应聚成有限几个主题。两个退化方向都要抓到：
        水话（骨架过载，θ→均匀）与 术语堆砌（锚点过载、θ 塌缩且不可读）。
    IQ 的各项以语料中位数为参照（ref），因此跨语料可比。
    """
    ref = ref or dict(b_med=0.2, a_med=0.7, off_med=0.4)
    n = np.asarray(counts, dtype=float)
    tot = max(n.sum(), EPS)
    ballast_share = float(n[roles == 0].sum() / tot)
    anchor_share = float(n[roles == 2].sum() / tot)
    mean_tds = float(n @ disp["tds"] / tot)
    th = theta_row / theta_row.sum()
    a_eff = float(np.exp(entropy(th, np.e)))
    off = js(th, pi)
    skeleton_fit = float(np.exp(-(((ballast_share - ref["b_med"]) / max(0.5 * ref["b_med"], 1e-3)) ** 2)))
    signal = min(off / max(ref["off_med"], 1e-3), 1.5) / 1.5
    density = min(anchor_share / max(ref["a_med"], 1e-3), 1.5) / 1.5
    iq = 0.40 * skeleton_fit + 0.30 * signal + 0.30 * density
    return dict(ballast_share=ballast_share, anchor_share=anchor_share,
                mean_tds=mean_tds, topic_eff=a_eff, off_uniform=off,
                skeleton_fit=skeleton_fit, iq=iq)


# ------------------------------------------------------------------- 语料级
def js_matrix(beta: np.ndarray) -> np.ndarray:
    K = beta.shape[0]
    m = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            m[i, j] = m[j, i] = js(beta[i], beta[j])
    return m


def corpus_diagnostics(beta: np.ndarray, theta: np.ndarray) -> dict:
    """主题模型退化诊断：回答"分布形态完全相同 / 完全不同"两个极端。

    topic_js_mean : 主题两两 JS 均值。→0 表示主题全部同形（模型退化，信道关闭）
                                         →1 表示支撑不相交（正交信道，最容易检测）
    theta_gini    : 文档 θ 的集中度均值。
    theta_atoms   : θ̂ 经验分布聚集成的"原子"数（四舍五入网格后的非空箱数 / 文档数）。
                    真实文本应接近连续（比值小）；朴素重复码本会让比值跳高 —— 见 06。
    nat_radius    : 文档 θ 围绕语料均值的自然变异半径（平均 JS）。
    """
    jm = js_matrix(beta)
    off = jm[np.triu_indices_from(jm, k=1)]
    g = []
    for row in theta:
        s = np.sort(row / row.sum())
        n = len(s)
        g.append(2.0 * np.sum(np.arange(1, n + 1) * s) / (n * s.sum()) - (n + 1.0) / n)
    mu = theta.mean(axis=0)
    nat = float(np.mean([js(row, mu) for row in theta]))
    grid = np.round(np.sort(theta, axis=1) * 20) / 20
    atoms = len({tuple(r) for r in grid})
    return dict(topic_js_mean=float(off.mean()), topic_js_max=float(off.max()),
                theta_gini=float(np.mean(g)), nat_radius=nat,
                atom_ratio=atoms / max(len(theta), 1), n_atoms=atoms)


def natural_variation_radius(groups: list[np.ndarray]) -> float:
    """同一语义组（同一"原意"的多种实现）内部 θ 的平均两两 JS。

    这是分布域信道的真实噪声功率：能压进这个半径的信号第三方看不见，
    超出就能看见。容量以它为噪声底，见论文第 4 节图 1。
    """
    vals = []
    for g in groups:
        if len(g) < 2:
            continue
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                vals.append(js(g[i], g[j]))
    return float(np.mean(vals)) if vals else 0.0
