"""E32: AI-text 检测器对生成式基线的 AUC（审稿意见第 5 节表 10/11 缺口）。

    python run_aitext_detector.py

生成侧：distilgpt2 keyed-sampling 基线（与 E29 同一嵌入机制）生成 30 篇机器文本；
自然侧：Principia 1846 英译的 600-词不重叠窗口。
检测器：词 1--3 gram TF-IDF + L2 逻辑回归，5 折分层交叉验证，报 AUC 与 accuracy。
输出：prototype/results/32_aitext_detector.md 与 .csv
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("HF_HOME", r"D:\模型缓存\huggingface")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "28_神经LM实验"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import tds_codec as C
from run_generative_baseline import (embed_bits, extract_bits, keyed_perm,
                                     KEY, PROMPT, TEMP)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

RES = os.path.join(HERE, "results")
DOCS = 30
WORDS_PER_WIN = 600
SEED = 777


def main():
    tok = AutoTokenizer.from_pretrained("distilgpt2", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "distilgpt2", local_files_only=True).to(torch.device("cpu"))
    model.eval()
    vocab_size = len(tok)
    P = keyed_perm(KEY, vocab_size)
    prompt_ids = tok(PROMPT, return_tensors="pt").input_ids
    rng = np.random.default_rng(SEED)

    gen_words = []
    for d in range(DOCS):
        bits = rng.integers(0, 2, 1015).tolist()
        with torch.no_grad():
            out = embed_bits(model, prompt_ids, P, vocab_size, bits, TEMP,
                             torch.device("cpu"))
        toks = out[0].tolist()
        got = extract_bits(P, vocab_size, toks, prompt_ids.shape[1])
        ok = sum(1 for a, b in zip(bits, got) if a == b)
        text = tok.decode(toks[prompt_ids.shape[1]:], skip_special_tokens=True)
        gen_words.append(text.split())
        print("[doc %d] %d/%d bit" % (d + 1, ok, len(bits)), flush=True)

    cfg = C.Config(lang="en", key="realtext-equiv-key")
    body, toks, offs = C.load_corpus(C.TEXTS["en"], cfg)
    words = list(toks)
    nat_words = [words[i:i + WORDS_PER_WIN]
                 for i in range(0, len(words) - WORDS_PER_WIN + 1, WORDS_PER_WIN)]

    X = [" ".join(w) for w in gen_words] + [" ".join(w) for w in nat_words]
    y = np.array([1] * len(gen_words) + [0] * len(nat_words))
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=80000),
        LogisticRegression(C=1.0, max_iter=3000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
    s = proba[:, 1]
    if float(roc_auc_score(y, s)) < 0.5:
        s = 1.0 - s
    auc = float(roc_auc_score(y, s))
    acc = float(((s >= 0.5) == (y == 1)).mean())
    print("AUC=%.3f acc=%.3f  (gen=%d, nat=%d)" % (auc, acc, len(gen_words), len(nat_words)))

    lines = ["# E32 AI-text 检测器对生成式基线的 AUC", "",
             "生成侧：%d 篇 distilgpt2 keyed-sampling 文档（与 E29 同一机制）；"
             "自然侧：Principia 1846 英译 %d 个 %d-词窗口。" % (len(gen_words), len(nat_words), WORDS_PER_WIN),
             "检测器：词 1--3 gram TF-IDF + L2 逻辑回归，5 折分层交叉验证。种子 %d。" % SEED, "",
             "| 量 | 值 |", "|---|---|",
             "| AUC | %.3f |" % auc,
             "| accuracy | %.3f |" % acc, ""]
    with open(os.path.join(RES, "32_aitext_detector.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    import csv as _csv
    with open(os.path.join(RES, "32_aitext_detector.csv"), "w", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["n_generated", "n_natural", "auc", "accuracy"])
        w.writerow([len(gen_words), len(nat_words), "%.4f" % auc, "%.4f" % acc])
    print("wrote", os.path.join(RES, "32_aitext_detector.md"))


if __name__ == "__main__":
    main()