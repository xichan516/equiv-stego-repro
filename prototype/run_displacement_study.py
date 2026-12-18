"""E30: 真实文本上的分布位移 vs 自然半径（弥合"合成 vs 真实"的逻辑裂缝）。

    python run_displacement_study.py

每语种：用**参考语料**（与载体不同的书/外部语料）训练一次冻结主题模型 Φ，
在**载体**的 500-token 窗口上测：
  - 自然半径 r_nat：窗口 θ̂ 到质心 μ 的平均 JS；
  - 编辑位移：改动区间窗口内 cover/stego 的 θ̂ 平均 JS。
θ̂ 用解析式（theta_hat_from_counts，即论文式 (1)），θ̂ 行归一。

输出：prototype/results/30_displacement.md
"""

from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

import tds_codec as C
from tds import independent as I
from tds.model import TopicModel, js
from tds.multilingual import JA_CLASSES, RU_CLASSES, FR_CLASSES, DE_CLASSES
from run_multilingual_study import BOOKS, load_book, SHORT, LONG

RES = os.path.join(HERE, "results")
WINDOW = 500
VOCAB_SIZE = 3000
N_TOPICS = 10


def windows(tokens, size=WINDOW):
    return [tokens[i:i + size] for i in range(0, len(tokens) - size + 1, size)]


def train_phi(ref_windows, vocab):
    w2i = {w: i for i, w in enumerate(vocab)}
    bow = np.zeros((len(ref_windows), len(vocab)))
    for d, win in enumerate(ref_windows):
        for t in win:
            i = w2i.get(t)
            if i is not None:
                bow[d, i] += 1
    tm = TopicModel(n_topics=N_TOPICS, seed=0).fit(bow)
    return tm, w2i


def count_win(win, w2i):
    counts = np.zeros(len(w2i))
    for t in win:
        i = w2i.get(t)
        if i is not None:
            counts[i] += 1
    return counts


def theta_of(counts, tm):
    return tm.theta_hat_from_counts(counts.reshape(1, -1))[0]


def natural_radius(tm, carrier_tokens, w2i):
    thetas = [theta_of(count_win(w, w2i), tm)
              for w in windows(carrier_tokens)]
    thetas = np.array(thetas)
    mu = thetas.mean(axis=0)
    return float(np.mean([js(th, mu) for th in thetas]))


def displacement(tm, tokens, stego, used, w2i):
    lo, hi = used[0], used[-1] + 1
    vals = []
    for i in range(lo, hi - WINDOW + 1, WINDOW):
        a = theta_of(count_win(tokens[i:i + WINDOW], w2i), tm)
        b = theta_of(count_win(stego[i:i + WINDOW], w2i), tm)
        vals.append(js(a, b))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    # ---------- 英文/中文参考语料：ZIM ----------
    from tds.zim import ZimArchive
    ZIM = os.path.join(ROOT, "公有领域世界文学名著集.zim")
    za = ZimArchive(ZIM)
    meta = za.scan(verbose=False)
    en_urls = [m["url"] for m in meta
               if m["lang"] == "en" and m["words"] >= 40000][:8]
    zh_urls = [m["url"] for m in meta
               if m["lang"] == "zh" and "剧情详解" in m["title"]]
    ztexts = za.read_texts(en_urls + zh_urls, verbose=False)
    en_ref = [I.tokenize(ztexts[u], "en")[0] for u in en_urls]
    zh_ref = [I.tokenize(ztexts[u], "zh")[0] for u in zh_urls]
    print("ZIM 参考语料: en %d 篇, zh %d 篇" % (len(en_ref), len(zh_ref)))

    # ---------- 各语种（参考窗口, 载体 tokens, 用例编码） ----------
    # en/zh 走 tds_codec（表 5 六组，含扩展等价类回退）
    cfg_en = C.Config(lang="en", key="realtext-equiv-key")
    body_en, toks_en, offs_en = C.load_corpus(C.TEXTS["en"], cfg_en)
    cfg_zh = C.Config(lang="zh", key="realtext-equiv-key")
    body_zh, toks_zh, offs_zh = C.load_corpus(C.TEXTS["zh"], cfg_zh)

    en_cases = []
    zh_cases = []
    for r in C._explore():
        (en_cases if r["lang"] == "en" else zh_cases).append(
            (r["tokens"], r["stego_tokens"], r["used"]))

    # ja/ru/de/fr 走 independent 编解码器
    classes = {"ja": JA_CLASSES, "ru": RU_CLASSES, "de": DE_CLASSES, "fr": FR_CLASSES}
    ml = {}
    for book in BOOKS:
        cfg, body, tokens, offsets = load_book(book, classes[book["lang"]])
        cases = []
        for tag in book["cases"]:
            r = I.encode(body, tokens, offsets, SHORT if tag == "short" else LONG, cfg)
            cases.append((list(r["tokens"]), r["stego_tokens"], r["used"]))
        ml[book["slug"]] = (tokens, cases)

    langs = []
    # en: 参考 8 篇 ZIM；载体 Principia
    langs.append(("en", [w for s in en_ref for w in windows(s)],
                  toks_en, en_cases))
    # zh: 参考 ZIM 剧情详解；载体 古文觀止
    langs.append(("zh", [w for s in zh_ref for w in windows(s)],
                  toks_zh, zh_cases))
    # ja: 参考 吾輩は猫である；载体 銀河鉄道の夜
    langs.append(("ja", windows(list(ml["natsume_wagahai_wa_neko"][0])),
                  ml["miyazawa_ginga_tetsudo"][0],
                  ml["miyazawa_ginga_tetsudo"][1]))
    # ru: 参考 战争与和平；载体 罪与罚
    langs.append(("ru", windows(list(ml["tolstoy_war_and_peace_1-2"][0])),
                  ml["dostoevsky_crime_and_punishment"][0],
                  ml["dostoevsky_crime_and_punishment"][1]))
    # de: 参考 查拉图斯特拉；载体 亲和力
    langs.append(("de", windows(list(ml["nietzsche_also_sprach_zarathustra"][0])),
                  ml["goethe_die_wahlverwandtschaften"][0],
                  ml["goethe_die_wahlverwandtschaften"][1]))
    # fr: 参考 红与黑；载体 一生
    langs.append(("fr", windows(list(ml["stendhal_le_rouge_et_le_noir"][0])),
                  ml["maupassant_une_vie"][0],
                  ml["maupassant_une_vie"][1]))

    rows = []
    for lang, ref_windows, carrier_tokens, cases in langs:
        counter = Counter()
        for w in ref_windows:
            counter.update(w)
        vocab = [x for x, _ in counter.most_common(VOCAB_SIZE)]
        tm, w2i = train_phi(ref_windows, vocab)
        rnat = natural_radius(tm, list(carrier_tokens), w2i)
        disp = float(np.mean([displacement(tm, a, b, u, w2i) for a, b, u in cases]))
        rows.append([lang, rnat, disp, disp / rnat])
        print("%s 自然半径=%.5f 位移=%.5f 比值=%.3f" % (lang, rnat, disp, disp / rnat))

    lines = []
    lines.append("# E30 真实文本上的分布位移 vs 自然半径")
    lines.append("")
    lines.append("每语种用参考语料（与载体不同的书/外部语料）训练一次冻结主题模型 "
                 "（LDA，%d 主题，词表前 %d 词），在载体 500-token 窗口上测自然半径与编辑位移。"
                 % (N_TOPICS, VOCAB_SIZE))
    lines.append("θ̂ 为解析式（theta_hat_from_counts，论文式 (1)），JS 以 log2 计。")
    lines.append("")
    lines.append("| 语言 | 自然半径 | 编辑位移 | 位移/自然半径 |")
    lines.append("|---|---|---|---|")
    for lang, rnat, disp, ratio in rows:
        lines.append("| %s | %.8f | %.8f | %.8f |" % (lang, rnat, disp, ratio))
    lines.append("")
    lines.append("## 解释")
    lines.append("")
    lines.append("- 比值 < 1 表示编辑引起的分布位移小于自然文本自身的窗口间波动——"
                 "真实文本上的分布级信号埋在自然噪声之下。")
    lines.append("- 参考语料与载体是不同文本，Φ 对载体是冻结的外生模型。")
    lines.append("")
    with open(os.path.join(RES, "30_displacement.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(RES, "30_displacement.md"))


if __name__ == "__main__":
    main()
