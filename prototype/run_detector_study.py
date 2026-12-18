"""E31: 训练型隐写分析检测器（D2 / P0-5）。

    python run_detector_study.py

窗口级 cover/stego 二分类：词 1–3 gram TF-IDF 特征 + L2 逻辑回归，
k 折交叉验证报 AUC。两部分：
  A. 受控语料聚合信道（与 E18 同一生成管线）：训练分类器 vs 浅层质心距离统计量；
  B. 真实文本等价替换信道（六语种）：
     - edited 评估：改动区间对齐的 cover/stego 窗口对（GroupKFold 按用例分组）；
     - all 评估：全文窗口（StratifiedKFold，含未改动窗口，作为整体检测口径）。

输出：prototype/results/31_detector.md 与 31_detector.csv
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

from scipy.sparse import hstack, csr_matrix

import tds_codec as C
from tds import independent as I, synth
from tds.codec import shape_surfaces
from tds.multilingual import JA_CLASSES, RU_CLASSES, FR_CLASSES, DE_CLASSES
from run_multilingual_study import BOOKS, load_book, SHORT, LONG
from run_window_study import (KEY, MARK_K, ZONE, WindowChannel,
                              cover_pairs, marker_and_order, build)
from tds.window import MarkerBook, OrderChannel

RES = os.path.join(HERE, "results")
WINDOW = 500
SEED = 101

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

CLF = lambda: make_pipeline(LogisticRegression(C=1.0, max_iter=3000))


def seq_features(windows):
    """把 token 窗口序列变成字符串序列，交给 TfidfVectorizer 做 1–3 gram。

    受控语料的 surface 是词表整数 id，真实文本的 token 是词/字字符串，两者都兼容。
    """
    def tok(t):
        return t if isinstance(t, str) else str(int(t))
    return [" ".join(tok(t) for t in w) for w in windows]


def tfidf_cv(X_str, y, groups=None, n_splits=5):
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=80000),
        LogisticRegression(C=1.0, max_iter=3000))
    if groups is None:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        proba = cross_val_predict(pipe, X_str, y, cv=cv, method="predict_proba")
    else:
        uniq = {g: i for i, g in enumerate(dict.fromkeys(groups))}
        groups = [uniq[g] for g in groups]
        cv = GroupKFold(n_splits=min(n_splits, len(uniq)))
        proba = cross_val_predict(pipe, X_str, y, cv=cv, groups=groups,
                                  method="predict_proba")
    s = proba[:, 1]
    if float(roc_auc_score(y, s)) < 0.5:
        s = 1.0 - s  # 方向校准：部署时由设计者用少量标定集固定方向
    auc = float(roc_auc_score(y, s))
    acc = float(((s >= 0.5) == (y == 1)).mean())
    thr = float(np.quantile(s[y == 0], 0.99))
    tpr = float((s[y == 1] >= thr).mean())
    return auc, acc, tpr


# ---------------------------------------------------------------- A 受控
def part_controlled(n_docs=100, L=500, n_b=2):
    c, tm, mu, r_nat, cover, pairs0 = build(K=8, n_docs=60)
    prng = np.random.default_rng(SEED)
    pairs = cover_pairs(c, prng, 20, L)
    ch = WindowChannel(c, mu, L, pairs, n_b)
    V = c.profile.shape[1]
    rng = np.random.default_rng(SEED + 1)

    def d1(surf):
        cnt = synth.counts_of(surf, V)
        from tds.model import js
        return float(js(tm.transform(np.asarray(cnt, float).reshape(1, -1))[0], mu))

    cover_w, stego_w, y, grp = [], [], [], []
    d1_cov, d1_stg = [], []
    for doc in range(n_docs):
        con, _, _, surf = synth.make_document(c, rng, n_tokens=L, ballast_share=0.45,
                                              alpha_author=1.6)
        cover_w.append(surf); y.append(0); grp.append(("c", doc)); d1_cov.append(d1(surf))
        nvar = sum(1 for ci in con if len(c.variants[ci]) > 1)
        agg, _ = shape_surfaces(c, con, surf, ch.cb.encode(int(rng.integers(2 ** n_b))),
                                budget=int(0.5 * nvar))
        stego_w.append(agg); y.append(1); grp.append(("s", doc)); d1_stg.append(d1(agg))
    y = np.array(y)
    X = seq_features(cover_w + stego_w)
    auc_trained, acc_tr, tpr_tr = tfidf_cv(X, y, groups=grp, n_splits=5)
    from run_codec_study import auc as shallow_auc
    auc_shallow = shallow_auc(d1_stg, d1_cov)
    return auc_trained, acc_tr, tpr_tr, auc_shallow, len(cover_w) + len(stego_w)


# ---------------------------------------------------------------- B 真实文本
def real_text_cases():
    cases = {}  # lang -> list of (cover_tokens, stego_tokens, used)
    for r in C._explore():
        cases.setdefault(r["lang"], []).append(
            (list(r["tokens"]), list(r["stego_tokens"]), r["used"]))
    classes = {"ja": JA_CLASSES, "ru": RU_CLASSES, "de": DE_CLASSES, "fr": FR_CLASSES}
    for book in BOOKS:
        cfg, body, tokens, offsets = load_book(book, classes[book["lang"]])
        for tag in book["cases"]:
            r = I.encode(body, tokens, offsets,
                         SHORT if tag == "short" else LONG, cfg)
            cases.setdefault(book["lang"], []).append(
                (list(r["tokens"]), list(r["stego_tokens"]), r["used"]))
    return cases


def part_real():
    cases = real_text_cases()
    rows = []
    for lang in sorted(cases):
        cover_ws, stego_ws, y, grp = [], [], [], []
        cover_ws_all, stego_ws_all, y_all, g_all = [], [], [], []
        for ci, (ct, st, used) in enumerate(cases[lang]):
            lo, hi = used[0], used[-1] + 1
            n_w = min(len(ct), len(st)) // WINDOW
            for i in range(n_w):
                cw = ct[i * WINDOW:(i + 1) * WINDOW]
                sw = st[i * WINDOW:(i + 1) * WINDOW]
                cover_ws_all.append(cw); stego_ws_all.append(sw)
                y_all += [0, 1]; g_all += [("a", ci, i, 0), ("a", ci, i, 1)]
                if lo <= i * WINDOW < hi:  # 窗口与改动区间重叠
                    cover_ws.append(cw); stego_ws.append(sw)
                    y += [0, 1]; grp += [(ci, i, 0), (ci, i, 1)]
        y = np.array(y)
        if len(set(g[0] for g in grp)) >= 3:
            auc_ed, acc_ed, tpr_ed = tfidf_cv(seq_features(cover_ws + stego_ws), y,
                                              groups=[g[0] for g in grp], n_splits=5)
        else:
            auc_ed, acc_ed, tpr_ed = float("nan"), float("nan"), float("nan")
        y_all = np.array(y_all)
        auc_all = tfidf_cv(seq_features(cover_ws_all + stego_ws_all), y_all,
                           n_splits=5)[0]
        rows.append([lang, len(cover_ws), auc_ed, acc_ed, tpr_ed, auc_all])
        print("%s edited auc=%.3f acc=%.3f tpr1=%.3f all=%.3f"
              % (lang, auc_ed, acc_ed, tpr_ed, auc_all))
    return rows


def dev(auc):
    """论文表 10 的 dev 列：max(AUC, 1−AUC) 相对 0.5 偶然水平的偏离。"""
    return max(auc, 1.0 - auc) - 0.5


def main():
    print("== A 受控聚合信道 ==")
    auc_tr, acc_tr, tpr_tr, auc_sh, n = part_controlled()
    print("trained auc=%.3f acc=%.3f tpr@1%%=%.3f shallow=%.3f windows=%d"
          % (auc_tr, acc_tr, tpr_tr, auc_sh, n))
    print("== B 真实文本等价信道 ==")
    rows = part_real()

    lines = ["# E31 训练型窗口级隐写分析（D2 / P0-5）", "",
             "特征：词 1–3 gram TF-IDF（min_df=2）；分类器：L2 逻辑回归；"
             "交叉验证：受控按文档分组 5 折，真实文本 edited 评估按用例分组 5 折、"
             "all 评估分层 5 折；AUC/accuracy/TPR@FPR=1%% 均由折外概率计算；"
             "折外 AUC 小于 0.5 时先做方向校准（取 1−s）再算 accuracy 与 TPR。"
             "dev = max(AUC,1−AUC)−0.5。随机种子 %d。" % SEED, "",
             "## A. 受控语料聚合信道（%d 窗口）" % n, "",
             "| 检测器 | AUC | dev | accuracy | TPR@FPR=1%% |",
             "|---|---|---|---|---|",
             "| 浅层质心距离（与训练分类器同窗口） | %.3f | %.3f | — | — |"
             % (auc_sh, dev(auc_sh)),
             "| 训练型 1–3 gram 分类器 | %.3f | %.3f | %.3f | %.3f |"
             % (auc_tr, dev(auc_tr), acc_tr, tpr_tr), "",
             "## B. 真实文本等价替换信道（六语种，edited 区域评估）", "",
             "| 语言 | edited 窗口对数 | AUC | dev | accuracy | TPR@FPR=1%% | 全文 AUC |",
             "|---|---|---|---|---|---|---|"]
    for lang, n_ed, auc_ed, acc_ed, tpr_ed, auc_all in rows:
        lines.append("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f |"
                     % (lang, n_ed, auc_ed, dev(auc_ed), acc_ed, tpr_ed, auc_all))
    lines += ["", "## 读法", "",
              "- **edited 评估是主口径**：只看改动区间对齐的 cover/stego 窗口对，"
              "即 warden 面对编辑区时的检测问题；按用例分组 5 折，防同文档泄漏。",
              "- **全文评估是参考口径**：未改动窗口在 cover/stego 中字符串完全相同，"
              "分类器会把它们记成 cover，从而把全文 AUC 往下压（zh 最明显）；"
              "因此全文 AUC 应读作下界，主结论以 edited 为准。",
              "- 受控侧的浅层质心距离 AUC 与训练分类器在**同一批窗口**上计算，用于内部对照；"
              "其窗口数与种子同表 4（E18，40 窗、种子 53）不同，数值不必与表 4 一致。", ""]
    with open(os.path.join(RES, "31_detector.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    import csv as _csv
    with open(os.path.join(RES, "31_detector.csv"), "w", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["part", "lang", "n_windows", "auc", "dev",
                    "accuracy", "tpr_at_fpr1", "auc_all"])
        w.writerow(["controlled", "-", n, "%.4f" % auc_tr, "%.4f" % dev(auc_tr),
                    "%.4f" % acc_tr, "%.4f" % tpr_tr, ""])
        w.writerow(["controlled_shallow", "-", n, "%.4f" % auc_sh, "%.4f" % dev(auc_sh),
                    "", "", ""])
        for lang, n_ed, auc_ed, acc_ed, tpr_ed, auc_all in rows:
            w.writerow(["real", lang, n_ed, "%.4f" % auc_ed, "%.4f" % dev(auc_ed),
                        "%.4f" % acc_ed, "%.4f" % tpr_ed, "%.4f" % auc_all])
    print("wrote", os.path.join(RES, "31_detector.md"))


if __name__ == "__main__":
    main()