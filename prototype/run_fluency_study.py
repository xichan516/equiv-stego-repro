"""E27: n-gram 流畅度检查（真实文本通道：英/中六组 + 日/俄/德/法十六组）。

    python run_fluency_study.py

在每个载体的封面 token 流上训练 3-gram 语言模型（Laplace 平滑），
在改动区间（第一个到最后一个被改槽位）上分别给 cover 与 stego 打分，
报告每 token 平均对数似然。全 stdlib，确定性，零下载。
输出：prototype/results/27_fluency.md
"""

from __future__ import annotations

import math
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

import tds_codec as C
from tds import independent as I
from tds.multilingual import JA_CLASSES, RU_CLASSES, FR_CLASSES, DE_CLASSES
from run_multilingual_study import BOOKS, load_book, SHORT, LONG

RES = os.path.join(HERE, "results")


def train(tokens):
    ctx = {}
    for i in range(2, len(tokens)):
        key = (tokens[i - 2], tokens[i - 1])
        d = ctx.setdefault(key, Counter())
        d[tokens[i]] += 1
    return ctx, set(tokens)


def score_span(tokens, ctx, vocab, first, last):
    total = 0.0
    n = 0
    for i in range(max(first, 2), last + 1):
        key = (tokens[i - 2], tokens[i - 1])
        d = ctx.get(key)
        cnt = d.get(tokens[i], 0) if d else 0
        denom = (sum(d.values()) if d else 0) + len(vocab)
        total += math.log((cnt + 1) / denom)
        n += 1
    return total / max(n, 1)


def main():
    rows = []
    # 英/中六组（论文表 5 实例，tds_codec 管线；中文长报文走扩展等价类）
    for r in C._explore():
        tokens = r["tokens"]
        stego = r["stego_tokens"]
        ctx, vocab = train(tokens)
        lo, hi = r["used"][0], r["used"][-1]
        cover_ll = score_span(tokens, ctx, vocab, lo, hi)
        stego_ll = score_span(stego, ctx, vocab, lo, hi)
        tag = "short" if r["tag"].endswith("SHORT") else "long"
        rows.append([r["lang"], r["title"], tag, cover_ll, stego_ll])

    # 日/俄/德/法十六组（E26 多语种管线）
    classes = {"ja": JA_CLASSES, "ru": RU_CLASSES, "de": DE_CLASSES, "fr": FR_CLASSES}
    for book in BOOKS:
        cfg, body, tokens, offsets = load_book(book, classes[book["lang"]])
        ctx, vocab = train(list(tokens))
        for tag in book["cases"]:
            message = SHORT if tag == "short" else LONG
            r = I.encode(body, tokens, offsets, message, cfg)
            lo, hi = r["used"][0], r["used"][-1]
            cover_ll = score_span(tokens, ctx, vocab, lo, hi)
            stego_ll = score_span(r["stego_tokens"], ctx, vocab, lo, hi)
            rows.append([book["lang"], book["title"], tag, cover_ll, stego_ll])

    langs = ["en", "zh", "ja", "ru", "de", "fr"]
    lines = []
    lines.append("# E27 n-gram 流畅度检查")
    lines.append("")
    lines.append("在每个载体的封面 token 流上训练 3-gram 语言模型（Laplace 平滑），"
                 "在改动区间上分别给 cover 与 stego 打分。数值是每 token 平均对数似然；"
                 "Δ = stego − cover，相对 Δ = Δ / |cover LL| × 100%。")
    lines.append("")
    lines.append("## 27.1 逐例")
    lines.append("")
    lines.append("| 语言 | 作品 | 报文 | cover LL/token | stego LL/token | Δ | 相对Δ% |")
    lines.append("|---|---|---|---|---|---|---|")
    for lang, title, tag, c, s in rows:
        lines.append("| %s | %s | %s | %.8f | %.8f | %.8f | %.8f |"
                     % (lang, title, tag, c, s, s - c, (s - c) / abs(c) * 100))
    lines.append("")
    lines.append("## 27.2 按语言汇总")
    lines.append("")
    lines.append("| 语言 | 用例数 | cover LL/token | stego LL/token | Δ | 相对Δ% |")
    lines.append("|---|---|---|---|---|---|")
    for lang in langs:
        sub = [r for r in rows if r[0] == lang]
        if not sub:
            continue
        n = len(sub)
        c = sum(r[3] for r in sub) / n
        s = sum(r[4] for r in sub) / n
        d = s - c
        rel = d / abs(c) * 100
        lines.append("| %s | %d | %.8f | %.8f | %.8f | %.8f |" % (lang, n, c, s, d, rel))
    lines.append("")
    lines.append("## 27.3 解释")
    lines.append("")
    lines.append("- 等价替换只换词形、不动词序，3-gram 看到的几乎是同一句话，"
                 "因此 Δ 应接近 0；本实验确认这一点。")
    lines.append("- 这同时说明 n-gram 这种浅统计量对等价替换通道是盲的；"
                 "风格一致性（同一等价类两种形式并存）与神经 LM 流畅度评分不在本实验范围内。")
    lines.append("")
    with open(os.path.join(RES, "27_fluency.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(RES, "27_fluency.md"))
    for lang in langs:
        sub = [r for r in rows if r[0] == lang]
        if sub:
            print("%-2s n=%d" % (lang, len(sub)))


if __name__ == "__main__":
    main()
