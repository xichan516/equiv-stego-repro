"""E28b: 神经语言模型困惑度检查（本地 Spark-X2.6-4B GGUF + llama.cpp）。

    python run_neural_lm_llamacpp.py [--limit N]

与 transformers 版同口径：22 个真实文本用例（论文表 5 六组 + 多语种十六组），
cover/stego 同预算评分。实现走 llama.cpp 的 llama-perplexity（本机 GPU 可跑，
b12020 构建经 PTX JIT 支持 Blackwell）。

评分区间：改动区间前 16000 字符（cover/stego 同预算；ctx=1024）。
输出：results/28_neural_lm_Spark-X2.6-4B.md
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "prototype"))

import tds_codec as C
from tds import independent as I
from tds.multilingual import JA_CLASSES, RU_CLASSES, FR_CLASSES, DE_CLASSES
from run_multilingual_study import BOOKS, load_book, SHORT, LONG

RES = os.path.join(HERE, "results")
LLAMA_BIN = os.environ.get("LLAMA_BIN", "")   # llama.cpp 构建目录（含 llama-perplexity）
MODEL = os.environ.get("SPARK_GGUF", "")      # Spark-X2.6-4B Q4_K_M gguf 文件
if not (LLAMA_BIN and os.path.isdir(LLAMA_BIN) and os.path.isfile(MODEL)):
    sys.exit("set LLAMA_BIN and SPARK_GGUF (see README) before running the neural-LM study")
CTX = 1024
BUDGET = 16000   # 改动区间前 N 字符（cover/stego 同预算）

PPL_RE = re.compile(r"Final estimate: PPL = ([\d.eE+-]+)")


def run_ppl(text, ctx=1024):
    fd, path = tempfile.mkstemp(suffix=".txt", dir=RES)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        out = subprocess.run(
            [os.path.join(LLAMA_BIN, "llama-perplexity.exe"),
             "-m", MODEL, "-f", path, "-ngl", "99", "-c", str(ctx)],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        m = PPL_RE.search(out.stdout + out.stderr)
        if not m:
            raise RuntimeError("PPL 解析失败: " + (out.stderr or out.stdout)[-300:])
        return float(m.group(1))
    finally:
        os.remove(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    model_sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()

    cases = []
    for r in C._explore():
        tag = "short" if r["tag"].endswith("SHORT") else "long"
        cases.append((r["lang"], r["title"], tag, r["cover"][:BUDGET], r["span_text"][:BUDGET]))
    classes = {"ja": JA_CLASSES, "ru": RU_CLASSES, "de": DE_CLASSES, "fr": FR_CLASSES}
    for book in BOOKS:
        cfg, body, tokens, offsets = load_book(book, classes[book["lang"]])
        for tag in book["cases"]:
            message = SHORT if tag == "short" else LONG
            r = I.encode(body, tokens, offsets, message, cfg)
            cover_span = body[offsets[r["used"][0]][0]:offsets[r["used"][-1]][1]]
            cases.append((book["lang"], book["title"], tag,
                          cover_span[:BUDGET], r["span_text"][:BUDGET]))

    if args.limit:
        cases = cases[: args.limit]

    rows = []
    for k, (lang, title, tag, cover, stego) in enumerate(cases, 1):
        c = run_ppl(cover)
        s = run_ppl(stego)
        rows.append([lang, title, tag, c, s])
        print("[%d/%d] %s %s cover=%.2f stego=%.2f ratio=%.4f"
              % (k, len(cases), lang, tag, c, s, s / c))

    langs = ["en", "zh", "ja", "ru", "de", "fr"]
    lines = []
    lines.append("# E28b 神经语言模型困惑度检查（本地 Spark-X2.6-4B GGUF）")
    lines.append("")
    lines.append("## 28b.0 环境与复现")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 模型 | Spark-X2.6-4B（Q4_K_M，SHA-256 %s） |" % model_sha[:16])
    lines.append("| 推理 | llama.cpp b12020（llama-perplexity，-ngl 99，GPU 经 PTX JIT） |")
    lines.append("| 评分区间 | 改动区间前 %d 字符（cover/stego 同预算） |" % BUDGET)
    lines.append("| ctx | %d |" % CTX)
    lines.append("| 确定性 | 固定硬件固定权重下 GPU 浮点末位可能有 1e-4 级抖动，报告值取单次运行 |")
    lines.append("")
    lines.append("## 28b.1 逐例")
    lines.append("")
    lines.append("| 语言 | 作品 | 报文 | cover PPL | stego PPL | ratio |")
    lines.append("|---|---|---|---|---|---|")
    for lang, title, tag, c, s in rows:
        lines.append("| %s | %s | %s | %.6f | %.6f | %.6f |" % (lang, title, tag, c, s, s / c))
    lines.append("")
    lines.append("## 28b.2 按语言汇总")
    lines.append("")
    lines.append("| 语言 | 用例数 | cover PPL | stego PPL | ratio |")
    lines.append("|---|---|---|---|---|")
    for lang in langs:
        sub = [r for r in rows if r[0] == lang]
        if not sub:
            continue
        n = len(sub)
        c = sum(r[3] for r in sub) / n
        s = sum(r[4] for r in sub) / n
        lines.append("| %s | %d | %.6f | %.6f | %.6f |" % (lang, n, c, s, s / c))
    lines.append("")
    lines.append("## 28b.3 定位与边界")
    lines.append("")
    lines.append("- 与 transformers 版（distilgpt2）同口径的**流畅度核验**：不是检测器评估。")
    lines.append("- Spark-X2.6-4B 是本地 4B 量化模型；模型训练分布未公开，19 世纪文本与部分语种"
                 "可能域外（OOD），ratio 不受绝对水平影响。")
    lines.append("- 编辑密度稀释效应与 28.3 相同（长跨度用例前 %d 字符只含部分编辑）。" % BUDGET)
    lines.append("")
    out = os.path.join(RES, "28_neural_lm_Spark-X2.6-4B.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
