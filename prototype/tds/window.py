"""窗口化分组体制：可变窗口 + 词级动态标记 + 头部顺序子信道 + 窗口聚合子信道。

相对旧体制（一篇文档一个码字槽，1–2 bit/篇）的三处改动：

1. **单位从"文档"变成"窗口"**。文本流按 200/500 词切窗，每窗独立承载一个分组；
   一篇 2000 词文档因此有 4 个分组，容量按窗口数线性增长。
2. **同步不用数字串，用几个词**。标记词取自配重词池（主题中性），
   按 `PRF(key, 窗口序号 mod Q)` 动态选取，不同窗口的标记不同；
   第三方没有密钥就不知道"该找哪几个词"，也就无从按固定串搜索。
   窗口长度由标记变体决定（200 或 500），所以找到标记即知窗口有多长。
3. **头部几个词另开一条正交子信道**。窗口头部（标记之后）放 k 个词，
   它们是本窗口高频词的一个**有序 k 元组**；只改顺序、不改词频，
   因此对 θ̂ 与所有直方图类检测器完全隐形，却能稳定携带 log2(P(top,k)) 比特。
   这是"把信息附加在开头那几个词上"的实现。
"""

from __future__ import annotations

import hashlib
import hmac
import itertools
import math

import numpy as np


# ------------------------------------------------------------------ 密钥流
def _key_bytes(key) -> bytes:
    return key.encode("utf-8") if isinstance(key, str) else bytes(key)


def prf_int(key, label: str, idx: int, mod: int) -> int:
    """密钥流：PRF(key, label:idx) mod mod。零依赖、可复现。"""
    d = hmac.new(_key_bytes(key), f"{label}:{idx}".encode(), hashlib.sha256).digest()
    return int.from_bytes(d[:8], "big") % int(mod)


# ------------------------------------------------------------------ 标记词
class MarkerBook:
    """标记词本：Q 个变体，每个变体是一个 k 词有序元组 + 一个窗口长度。

    发送端按 (密钥, 窗口序号 mod Q) 取变体；接收端在码流里搜索这些词序列。
    Q 的作用是"稀释周期性"：同一份密钥下相邻窗口的标记不同，
    第三方即使注意到"每隔一段有几个词有点怪"，也无法把它们归并成同一个指纹；
    Q 同时给接收端一个可枚举的重同步空间（丢了几个窗口，试 Q 个候选即可）。
    """

    def __init__(self, c, key="marker-key", k: int = 2, n_variants: int = 16,
                 lengths=(200, 500), label: str = "tds-marker"):
        self.c, self.key, self.k = c, key, int(k)
        self.Q, self.lengths = int(n_variants), tuple(int(x) for x in lengths)
        self.label = label
        self.pool = self._pool()
        self.variants = [self._variant(q) for q in range(self.Q)]

    def _pool(self, size: int = 200):
        """标记词池：优先取主题画像最"中性"的词（熵最高），
        它们插到窗口头部对 θ̂ 的扰动最小，同时在自然文本里也不显眼。"""
        prof = np.asarray(self.c.profile, float)
        prof = prof / prof.sum(axis=1, keepdims=True)
        H = -(prof * np.log(prof + 1e-12)).sum(axis=1) / np.log(prof.shape[1])
        order = np.argsort(-H)
        idx = [int(w) for w in order[:max(size, self.k * self.Q)]]
        if len(idx) < self.k * self.Q:
            idx = list(range(len(prof)))
        return idx

    def _variant(self, q: int):
        pool = list(self.pool)
        words = []
        for j in range(self.k):
            pos = prf_int(self.key, f"{self.label}-v{q}", j, len(pool))
            words.append(pool.pop(pos))
        L = self.lengths[prf_int(self.key, f"{self.label}-len{q}", 0, len(self.lengths))]
        return tuple(words), int(L)

    def at(self, idx: int):
        return self.variants[int(idx) % self.Q]

    def search(self, surfaces, start: int = 0):
        """在词面序列里搜索所有标记出现位置，返回 [(位置, 变体号)]。"""
        hits = []
        for q, (words, _) in enumerate(self.variants):
            for p in range(start, len(surfaces) - self.k + 1):
                if tuple(int(x) for x in surfaces[p:p + self.k]) == words:
                    hits.append((p, q))
        hits.sort()
        return hits


# ------------------------------------------------------------------ 头部顺序子信道
class OrderChannel:
    """把 k 个词的排列当作符号：符号集 = P(top, k) 个有序 k 元组。

    编码器把窗口里高频的 k 个词搬到头部指定位置并排成目标顺序；
    这只是**置换**，词频不变，故 θ̂ 与一切直方图统计量完全不变。
    解码器先按 (词频降序, 词号升序) 重算 top 集合，再读头部这 k 个词在该集合里的下标。
    """

    def __init__(self, k: int = 3, top: int = 6, mode: str = "select"):
        """mode="select"：从区内 top-m 词里选 k 个按目标顺序摆到区首（比特多，位置痕迹大）；
        mode="perm"  ：只把区首已有的 k 个词重新排列（比特少，位置痕迹为零）。"""
        self.k, self.top, self.mode = int(k), int(top), mode
        if mode == "perm":
            self.tuples = list(itertools.permutations(range(self.k), self.k))
        else:
            self.tuples = list(itertools.permutations(range(self.top), self.k))
        self.n_symbols = len(self.tuples)
        self.bits = math.log2(self.n_symbols)

    def top_words(self, surfaces, exclude=()):
        """按 (频次降序, 词号升序) 取 top 个词；返回 (词列表, 第 top 与 top+1 是否同频)。"""
        arr = np.asarray(surfaces, dtype=int)
        ex = set(int(x) for x in exclude)
        if ex:
            arr = np.array([w for w in arr if int(w) not in ex], dtype=int)
        if len(arr) == 0:
            return [], False
        ids, cnts = np.unique(arr, return_counts=True)
        order = np.lexsort((ids, -cnts))
        top = [int(ids[i]) for i in order[:self.top]]
        tie = False
        if len(ids) > self.top:
            tie = bool(cnts[order[self.top - 1]] == cnts[order[self.top]])
        return top, tie

    def encode_zone(self, surfaces, start: int, zone_len: int, sym: int, exclude=()):
        """在窗口的头部区内写入符号。"""
        if self.mode == "perm":
            out = list(surfaces)
            head = out[start:start + self.k]
            if len(set(head)) < self.k:          # 头部有重复词：用区内的异词换掉，保证可编
                zone = out[start:start + zone_len]
                spare = [w for w in zone[self.k:] if w not in head]
                for j in range(self.k):
                    if head.count(head[j]) > 1 and spare:
                        w = spare.pop(0)
                        out[start + j] = w
                        head = out[start:start + self.k]
            if len(set(head)) < self.k:
                return out
            srt = sorted(head)
            perm = self.tuples[int(sym) % self.n_symbols]
            out[start:start + self.k] = [srt[p] for p in perm]
            return out
        out = list(surfaces)
        zone = out[start:start + zone_len]
        top, _ = self.top_words(zone, exclude=exclude)
        if len(top) < self.top:
            return out
        want = [top[i] for i in self.tuples[int(sym) % self.n_symbols]]
        for j, w in enumerate(want):
            cur = start + zone.index(w)
            dst = start + j
            out[cur], out[dst] = out[dst], out[cur]
            zone = out[start:start + zone_len]
        return out

    def decode_zone(self, surfaces, start: int, zone_len: int, exclude=()):
        """读回头部区符号；无法判定时返回 -1。"""
        if self.mode == "perm":
            head = list(surfaces[start:start + self.k])
            if len(set(head)) < self.k:
                return -1
            srt = sorted(head)
            try:
                return self.tuples.index(tuple(srt.index(w) for w in head))
            except ValueError:
                return -1
        zone = list(surfaces[start:start + zone_len])
        top, _ = self.top_words(zone, exclude=exclude)
        if len(top) < self.top:
            return -1
        idx = {w: i for i, w in enumerate(top)}
        try:
            got = tuple(idx[int(w)] for w in zone[:self.k])
        except KeyError:
            return -1
        try:
            return self.tuples.index(got)
        except ValueError:
            return -1


# ------------------------------------------------------------------ 分组铺设
def window_layout(mb: "MarkerBook", n_tokens: int, first_idx: int = 0):
    """按标记变体给出的长度铺分组，返回 [(起点, 长度, 分组序号)]。"""
    pos, idx, out = 0, int(first_idx), []
    while pos + mb.k < n_tokens:
        _, L = mb.at(idx)
        if pos + L > n_tokens:
            break
        out.append((pos, L, idx))
        pos += L
        idx += 1
    return out
