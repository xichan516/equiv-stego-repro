"""主题模型封装：拟合 φ / π，给出词-主题后验 P(k|w)、规范序、以及 θ 推断。

设计文档见 ../02_词汇分散度与区分度.md 与 ../04_分布域嵌入体制.md。
信道只依赖两样东西：
    beta_[k, w] = φ_k(w)   主题的词分布
    pi_[k]      = π_k      主题在语料中的流行度
由此得到"词的主题画像"  p_w(k) = P(z=k | w) ∝ π_k φ_k(w)。
任何能输出 (φ, θ) 的模型都可以替换这里（LDA / CTM / Top2Vec / BERTopic）。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import LatentDirichletAllocation

EPS = 1e-12


def _rows_normalize(x: np.ndarray) -> np.ndarray:
    s = x.sum(axis=1, keepdims=True)
    return x / np.where(s > 0, s, 1.0)


def js(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon 散度（log2 底，取值 [0,1]）。"""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def entropy(p: np.ndarray, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    mask = p > 0
    return float(np.sum(p[mask] * (-np.log(p[mask])) / np.log(base)))


class TopicModel:
    """轻量封装：fit / transform / 词主题画像 / 主题规范序。"""

    def __init__(self, n_topics: int = 10, alpha: float = 0.1, eta: float = 0.05,
                 n_iter: int = 20, seed: int = 0, max_iter_docs: int = 4000):
        self.K = n_topics
        self.alpha = alpha
        self.eta = eta
        self.n_iter = n_iter
        self.seed = seed
        self.max_iter_docs = max_iter_docs
        self.model = None
        self.beta_ = None
        self.pi_ = None

    # ------------------------------------------------------------------ fit
    def fit(self, bow: np.ndarray) -> "TopicModel":
        """bow: (D, V) 词数矩阵。"""
        bow = np.asarray(bow, dtype=float)
        if bow.shape[0] > self.max_iter_docs:
            rng = np.random.default_rng(self.seed)
            bow = bow[rng.choice(bow.shape[0], self.max_iter_docs, replace=False)]
        self.model = LatentDirichletAllocation(
            n_components=self.K,
            learning_method="batch",
            doc_topic_prior=self.alpha,
            topic_word_prior=self.eta,
            max_iter=self.n_iter,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.model.fit(bow)
        comp = self.model.components_                      # (K, V) 已按主题归一
        self.beta_ = _rows_normalize(comp + 1e-9)
        theta = self.model.transform(bow)
        self.pi_ = theta.sum(axis=0)
        self.pi_ = self.pi_ / self.pi_.sum()
        self.n_features_ = self.beta_.shape[1]
        return self

    # ------------------------------------------------------------ transform
    def transform(self, bow: np.ndarray) -> np.ndarray:
        """返回 θ (D,K)，行归一。折叠推断（fold-in），不更新 φ。"""
        th = self.model.transform(np.asarray(bow, dtype=float))
        return th / np.maximum(th.sum(axis=1, keepdims=True), EPS)

    def theta_hat_from_counts(self, counts: np.ndarray, smooth: float = 1.0) -> np.ndarray:
        """解析式 θ̂：θ_k ∝ Σ_w n_w P(k|w)，多重集计数直接映射到主题单纯形。

        这是"接收端最廉价解法"：不需要跑变分推断，只要一张词->主题画像表。
        用作性能下界参照与码率估算。
        """
        prof = self.word_profile()                        # (K, V)
        th = np.asarray(counts, dtype=float) @ prof.T     # (D, K)
        th = th + smooth / self.K
        return th / th.sum(axis=1, keepdims=True)

    # ----------------------------------------------------------- 词主题画像
    def word_profile(self) -> np.ndarray:
        """p_w(k) = P(z=k|w) ∝ π_k φ_k(w)，列归一。"""
        prof = self.beta_ * self.pi_[:, None]
        return prof / np.maximum(prof.sum(axis=0, keepdims=True), EPS)

    # ------------------------------------------------------ 主题的规范置换序
    @staticmethod
    def canonical_order(beta: np.ndarray) -> np.ndarray:
        """把主题按"专精→泛化"排序，得到一个近似置换不变的索引序。

        排序键（依次）：φ_k 的有效词数（降序=越泛化越靠前）、主题流行度、字典序。
        真正的密码学用法应使用 match_to_reference()（模板匈牙利匹配），
        这里只提供无需密钥模板的退化方案，见论文第 2 节。
        """
        h = np.array([entropy(row) for row in beta])
        pi = beta.sum(axis=1)
        tie = np.array([hash(tuple(np.argsort(-row)[:8].tolist())) % 10_000 for row in beta])
        order = np.lexsort((tie, -pi, -np.round(h, 3)))
        return order

    @staticmethod
    def match_to_reference(beta: np.ndarray, ref_beta: np.ndarray) -> np.ndarray:
        """密钥方持有参考模板 ref_beta，接收端把新拟合的主题一一配对。

        返回 perm：new 主题 j 对应 ref 主题 perm[j]。抗"主题重编号攻击"。
        """
        K = min(beta.shape[0], ref_beta.shape[0])
        cost = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                cost[i, j] = js(beta[i], ref_beta[j])
        _, col = linear_sum_assignment(cost[:K, :K])
        return col

    # ----------------------------------------------------------- 形态学指标
    def shape(self) -> list[dict]:
        """每个主题的形态指纹：有效词数、Zipf 斜率、Gini、支撑度。"""
        out = []
        for k in range(self.beta_.shape[0]):
            row = np.sort(self.beta_[k])[::-1]
            row = row / row.sum()
            cdf = np.cumsum(row)
            v_eff = float(np.exp(entropy(row, np.e)))
            # Zipf 斜率：log(rank) ~ log(freq) 的斜率绝对值，用前 80% 概率质量拟合
            top = max(2, int(np.searchsorted(cdf, 0.8)))
            r = np.arange(1, top + 1, dtype=float)
            f = row[:top]
            slope = float(-np.polyfit(np.log(r), np.log(np.maximum(f, 1e-12)), 1)[0])
            g = sorted(row)
            n = len(g)
            gini = (2.0 * np.sum(np.arange(1, n + 1) * np.array(g)) / (n * np.sum(g)) - (n + 1.0) / n)
            out.append(dict(topic=k, h=entropy(row), v_eff=v_eff, zipf=slope,
                            gini=float(gini), share_top10=float(row[:10].sum())))
        return out
