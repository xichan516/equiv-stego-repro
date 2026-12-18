"""合成语料：带"概念层 / 表层"二重结构的受控语料，用来做可验证的分布域嵌入实验。

关键构造（对应论文第 3 节）：
    概念层 concept  = 语义，永远不变  → 保证"文本本身不承载秘密"且语义零损失
    表层  surface   = 同一概念的多个词面实现，不同词面被不同主题"染色"
    选择哪个词面 = 信道输入；主题分布 θ 的形态 = 信道输出

真实语料里这个结构处处存在：土豆/马铃薯/洋芋、服务器/主机/机器、
Plenum 会议论文的同一句话在不同期刊圈子里的不同写法……
本模块把它显式化，从而可以在已知真值下测量容量、误码与可检测性。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SynthCorpus:
    K: int
    vocab: list[str] = field(default_factory=list)
    id_of: dict[str, int] = field(default_factory=dict)
    phi: np.ndarray | None = None           # (K,V) p(w|z)
    profile: np.ndarray | None = None       # (K,V) p(z|w)
    concept_of: np.ndarray | None = None    # (V,) 词面 -> 概念
    variants: list[list[int]] = field(default_factory=list)      # 概念 -> 词面 id
    variant_topic: list[list[int]] = field(default_factory=list)  # 概念 -> 各词面的染色主题
    is_ballast: np.ndarray | None = None    # (V,) 是否配重词
    freq: np.ndarray | None = None          # (V,) 自然使用频率
    n_concepts: int = 0


def build_corpus(K: int = 8, n_anchor: int = 45, n_var: int = 90, S: int = 4,
                 n_ballast: int = 45, leak: float = 0.18, seed: int = 0) -> SynthCorpus:
    """构造语料骨架。

    leak: 主题纯度泄漏。0 = 词面被单一主题独占（理想正交，最易检测）；
          越大越接近真实语料的词面跨主题共存。
    """
    rng = np.random.default_rng(seed)
    c = SynthCorpus(K=K)
    c.variants, c.variant_topic = [], []
    topics_of_word, freqs = [], []

    # 1) 锚点概念：单一词面，强主题染色（术语型）
    for k in range(K):
        for _ in range(n_anchor):
            i = len(c.variants)
            c.variants.append([len(topics_of_word)])
            c.variant_topic.append([k])
            topics_of_word.append(k)
            freqs.append(1.0)
    # 2) 可变概念：S 个词面，分别染到 S 个不同主题（同义异色型）—— 信道的主体
    for _ in range(n_var):
        i = len(c.variants)
        choice = rng.choice(K, size=min(S, K), replace=False).tolist()
        ws = [len(topics_of_word) + j for j in range(len(choice))]
        c.variants.append(ws)
        c.variant_topic.append(choice)
        for j in choice:
            topics_of_word.append(j)
            freqs.append(1.5)
    # 3) 配重概念：均匀散布到所有主题（虚词 / 关系词 / 元词）
    n_variants_total = len(topics_of_word)
    c.n_concepts = len(c.variants)
    ballast_rows = []
    for _ in range(n_ballast):
        i = len(c.variants)
        c.variants.append([n_variants_total + len(ballast_rows)])
        c.variant_topic.append([-1])
        ballast_rows.append(-1)
        freqs.append(9.0)          # 少类型、高频率 —— 典型虚词特征
        topics_of_word.append(-1)

    V = len(topics_of_word)
    c.vocab = [f"w{w:04d}" for w in range(V)]
    c.id_of = {w: i for i, w in enumerate(c.vocab)}
    c.freq = np.array(freqs, dtype=float)
    c.is_ballast = np.array([t < 0 for t in topics_of_word])
    c.concept_of = np.zeros(V, dtype=int)
    for ci, ws in enumerate(c.variants):
        for w in ws:
            c.concept_of[w] = ci

    # p(z|w)：非配重词主主题占 (1-leak)，其余主题平分 leak；配重词完全均匀
    prof = np.full((K, V), leak / max(K - 1, 1))
    for w, t in enumerate(topics_of_word):
        if t >= 0:
            prof[:, w] = leak / max(K - 1, 1)
            prof[t, w] = 1.0 - leak
        else:
            prof[:, w] = 1.0 / K
    c.profile = prof / prof.sum(axis=0, keepdims=True)

    # p(w|z) ∝ p(z|w) · 自然频率
    phi = c.profile * c.freq[None, :]
    c.phi = phi / phi.sum(axis=1, keepdims=True)
    return c


# ---------------------------------------------------------------- 文档生成
def make_document(c: SynthCorpus, rng, n_tokens: int = 240,
                  ballast_share: float = 0.55,
                  alpha_subject: float = 0.45,
                  alpha_author: float = 1.6):
    """生成一篇文档：返回 (概念序列, 作者亲和向量, 选题向量, cover 表层实现)。

    作者亲和向量 a_d 是"干扰项"——真实语料里不同作者的用词圈子天然不同，
    它造成 θ 的自然变异，也就是分布域信道的噪声底。
    """
    K = c.K
    rho = rng.dirichlet(np.full(K, alpha_subject))       # 本文真正讲的主题配比
    a = rng.dirichlet(np.full(K, alpha_author))          # 作者的用词圈子
    # 概念槽位
    concepts, dom = [], []
    n_ballast_concepts = sum(1 for vt in c.variant_topic if vt[0] == -1)
    n_ballast_idx = [ci for ci, vt in enumerate(c.variant_topic) if vt[0] == -1]
    dom_concepts = [[] for _ in range(K)]
    for ci, vt in enumerate(c.variant_topic):
        if vt[0] == -1:
            continue
        if len(c.variants[ci]) == 1:                      # 锚点概念按染色主题归类
            dom_concepts[vt[0]].append(ci)
        else:                                             # 可变概念均匀可用作所有主题的谈资
            for k in range(K):
                dom_concepts[k].append(ci)
    for _ in range(n_tokens):
        if rng.random() < ballast_share:
            concepts.append(int(rng.choice(n_ballast_idx)))
        else:
            k = int(rng.choice(K, p=rho))
            pool = dom_concepts[k]
            concepts.append(int(pool[rng.integers(len(pool))]))
    # cover 表层实现：词面选择 ∝ 作者亲和
    surfaces = [realize(c, rng, ci, a) for ci in concepts]
    return concepts, a, rho, surfaces


def realize(c: SynthCorpus, rng, concept: int, author: np.ndarray) -> int:
    """按作者亲和选词面（语义不变，只动表层）。"""
    ws = c.variants[concept]
    if len(ws) == 1:
        return ws[0]
    w = np.array([max(author[t], 1e-6) for t in c.variant_topic[concept]])
    return int(ws[rng.choice(len(ws), p=w / w.sum())])


def induced_theta(counts: np.ndarray, profile: np.ndarray, smooth: float = 1.0) -> np.ndarray:
    """由词面计数得到诱导主题分布（解析式，无需拟合）。profile 形状 (K,V)。"""
    th = np.asarray(profile) @ np.asarray(counts, dtype=float)
    return (th + smooth / profile.shape[0]) / (th + smooth / profile.shape[0]).sum()


def counts_of(surfaces: list[int], V: int) -> np.ndarray:
    x = np.zeros(V)
    for w in surfaces:
        x[w] += 1
    return x


# ------------------------------------------------------------------- 真实语料
def load_20newsgroups(n_docs: int = 900, min_df: int = 5, max_df: float = 0.7,
                      seed: int = 0, return_labels: bool = False):
    """真实语料实验：20 Newsgroups（本机 sklearn 缓存，离线可用）。"""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer
    data = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data.data), size=min(4000, len(data.data)), replace=False)
    docs = [data.data[i] for i in idx]
    vec = CountVectorizer(stop_words='english', min_df=min_df, max_df=max_df,
                          max_features=4000, token_pattern=r"[a-zA-Z][a-zA-Z\-']+")
    bow = vec.fit_transform(docs).toarray()
    keep = bow.sum(axis=1) >= 60
    bow = bow[keep][:n_docs]
    if return_labels:
        return bow, vec, data.target[idx][keep][:n_docs]
    return bow, vec


def load_txt_dir(path: str, n_docs: int = 800, min_df: int = 3, lang: str = "zh"):
    """用户自备语料目录（.txt/.md）。中文用 jieba 分词。"""
    import glob
    import os
    from sklearn.feature_extraction.text import CountVectorizer
    files = []
    for ext in ("*.txt", "*.md"):
        files += glob.glob(os.path.join(path, "**", ext), recursive=True)
    texts = []
    for f in files[:4000]:
        try:
            t = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(t) > 400:
            texts.append(t)
    if lang.startswith("zh"):
        import jieba
        seg = [" ".join(jieba.cut(t)) for t in texts]
        vec = CountVectorizer(min_df=min_df, max_df=0.85, max_features=3000,
                              token_pattern=r"\S+")
        bow = vec.fit_transform(seg).toarray()
    else:
        vec = CountVectorizer(min_df=min_df, max_df=0.85, max_features=3000,
                              stop_words="english")
        bow = vec.fit_transform(texts).toarray()
    bow = bow[bow.sum(axis=1) >= 80][:n_docs]
    return bow, vec
